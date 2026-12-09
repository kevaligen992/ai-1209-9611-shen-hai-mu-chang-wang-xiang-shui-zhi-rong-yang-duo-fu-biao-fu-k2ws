"""End-to-end coordinator tying intake, masking, folding, gating, and WAL together."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import threading
from typing import Any, Iterable, Mapping

from mariculture_do_mask.algal_anomaly_gate.contracts import AlgalFenceState
from mariculture_do_mask.algal_anomaly_gate.service import AlgalAnomalyGateService
from mariculture_do_mask.aquaculture_wal.contracts import (
    OptimisticLockConflictError,
    PreparedTrainingStep,
    ShardLedgerError,
)
from mariculture_do_mask.aquaculture_wal.service import AquacultureWalStore
from mariculture_do_mask.buoy_probe_intake.contracts import (
    BuoyReadingInput,
    TidalSliceConfig,
)
from mariculture_do_mask.buoy_probe_intake.service import (
    BuoyProbeIntakeService,
    parse_utc_timestamp,
)
from mariculture_do_mask.oxygen_cage_fold.contracts import OxygenFoldResult
from mariculture_do_mask.oxygen_cage_fold.service import (
    OxygenCageFoldService,
    compute_step_fingerprint,
)
from mariculture_do_mask.salinity_parity_check.service import SalinityParityCheckService
from mariculture_do_mask.tide_grad_stepper.contracts import RespirationModelState
from mariculture_do_mask.tide_grad_stepper.service import TideGradStepperService
from mariculture_do_mask.zero_weight_filter.service import ZeroWeightFilterService


def load_default_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load runtime defaults from config/defaults.json if present."""
    candidate = (
        Path(config_path)
        if config_path
        else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    )
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {
        "tidal_window_seconds": 3600,
        "default_micro_batch_size": 4,
        "max_buoy_slots_per_cage": 16,
        "missing_sentinels": [-999.0, -9999.0],
        "calibration": {},
    }


class MariculturePipelineCoordinator:
    """Coordinates offshore DO buoy fusion, training steps, retractions, and rollbacks."""

    def __init__(
        self,
        db_path: str = ":memory:",
        config_path: str | Path | None = None,
    ) -> None:
        self._cfg = load_default_config(config_path)
        cal_params = self._cfg.get("calibration") or {}
        self.wal = AquacultureWalStore(db_path=db_path, initial_params=cal_params)
        self.intake = BuoyProbeIntakeService(
            TidalSliceConfig(
                window_seconds=int(self._cfg.get("tidal_window_seconds", 3600)),
                max_slots_per_cage=int(self._cfg.get("max_buoy_slots_per_cage", 16)),
                missing_sentinels=tuple(float(x) for x in self._cfg.get("missing_sentinels", (-999.0, -9999.0))),
            )
        )
        self.filter_svc = ZeroWeightFilterService()
        self.fold_svc = OxygenCageFoldService()
        self.stepper = TideGradStepperService()
        self.gate = AlgalAnomalyGateService()
        self.parity = SalinityParityCheckService()

        # Guards the in-memory training state and training/calibration sequences.
        # Only training and calibration take this lock; buoy ingestion never does,
        # so concurrent reporting proceeds while a step is being computed.
        self._train_lock = threading.RLock()
        # Guards WAL write transactions only (short critical sections). Ingestion
        # and training commit through this lock and retry a bounded number of
        # times on optimistic-lock conflicts.
        self._ledger_lock = threading.RLock()
        self._commit_retries = 8

        active_rule = self.wal.get_active_rule()
        self._model_state, self._fence_state = self._restore_training_state(active_rule)

    def _restore_training_state(self, rule) -> tuple[RespirationModelState, AlgalFenceState]:
        """Reload the last committed checkpoint so restarts resume, not reset."""
        ledger = self.wal.get_ledger_state()
        ckpt = ledger.latest_checkpoint
        if ckpt is None:
            return self.stepper.initial_state(rule), self.gate.initial_fence(rule)
        if (
            ckpt.rule_version != rule.version
            or ckpt.rule_digest != rule.rule_digest
            or ckpt.fence_epoch != rule.fence_epoch
        ):
            # A checkpoint bound to a superseded rule/epoch must never leak into
            # the active epoch; start clean instead of replaying stale momentum.
            return self.stepper.initial_state(rule), self.gate.initial_fence(rule)
        momentum = json.loads(ckpt.momentum_json) if ckpt.momentum_json else {}
        model_state = RespirationModelState(
            respiration_rate=float(ckpt.respiration_rate),
            salinity_coef=float(ckpt.salinity_coef),
            current_coef=float(ckpt.current_coef),
            mom_resp=float(momentum.get("mom_resp", 0.0)),
            mom_sal=float(momentum.get("mom_sal", 0.0)),
            mom_cur=float(momentum.get("mom_cur", 0.0)),
            step_count=int(ckpt.step_count),
            rule_version=ckpt.rule_version,
            rule_digest=ckpt.rule_digest,
            fence_epoch=ckpt.fence_epoch,
        )
        try:
            fence_payload = json.loads(ckpt.fence_json) if ckpt.fence_json else {}
        except json.JSONDecodeError:
            fence_payload = {}
        fence_state = AlgalFenceState(
            rule_version=rule.version,
            rule_digest=rule.rule_digest,
            fence_epoch=rule.fence_epoch,
            baseline_flux=float(fence_payload.get("baseline_flux", 0.0)),
            ewma_bloom_score=float(fence_payload.get("ewma_bloom_score", 0.0)),
            evaluated_cages=int(fence_payload.get("evaluated_cages", 0)),
        )
        return model_state, fence_state

    def close(self) -> None:
        """Release SQLite WAL resources."""
        self.wal.close()

    def _to_inputs(self, raw_readings: Iterable[BuoyReadingInput | Mapping[str, Any]]) -> list[BuoyReadingInput]:
        out: list[BuoyReadingInput] = []
        for item in raw_readings:
            if isinstance(item, BuoyReadingInput):
                out.append(item)
            else:
                out.append(self.intake.build_reading(item))
        return out

    def _commit_shard_with_retry(self, expected_lock_rev: int | None, **kwargs: Any):
        """Commit a shard under the ledger lock, retrying transient rev conflicts."""
        explicit = expected_lock_rev is not None
        kwargs["expected_lock_rev"] = (
            self.wal.get_ledger_state().lock_rev if not explicit else int(expected_lock_rev)
        )
        last_error: Exception | None = None
        for _ in range(self._commit_retries):
            with self._ledger_lock:
                try:
                    return self.wal.commit_shard(**kwargs)
                except OptimisticLockConflictError as exc:
                    last_error = exc
                    if explicit:
                        raise
                    kwargs["expected_lock_rev"] = self.wal.get_ledger_state().lock_rev
        raise last_error if last_error is not None else ShardLedgerError("shard commit retry exhausted")

    def ingest_shard(
        self,
        idempotency_key: str,
        cage_id: str,
        shard_id: str,
        raw_readings: Iterable[BuoyReadingInput | Mapping[str, Any]],
        window_end_utc: int | str,
        expected_lock_rev: int | None = None,
        micro_batch_size: int = 4,
    ) -> dict[str, Any]:
        """Normalize, mask, fold, and idempotently commit one buoy shard."""
        end_utc = window_end_utc if isinstance(window_end_utc, int) else parse_utc_timestamp(window_end_utc)[0]
        rule = self.wal.get_active_rule()

        cfg = TidalSliceConfig(
            window_seconds=int(self._cfg.get("tidal_window_seconds", 3600)),
            window_end_utc=end_utc,
            max_slots_per_cage=int(self._cfg.get("max_buoy_slots_per_cage", 16)),
            missing_sentinels=tuple(float(x) for x in self._cfg.get("missing_sentinels", (-999.0, -9999.0))),
        )
        readings = self._to_inputs(raw_readings)
        batch = self.intake.ingest_batch(readings, config=cfg, micro_batch_size=micro_batch_size)

        sub_folds: list[OxygenFoldResult] = []
        for mb in batch.micro_batches:
            filtered = self.filter_svc.filter_and_scale(mb, rule)
            sub_folds.append(self.fold_svc.fold_summary(filtered))

        merged_fold = self.fold_svc.merge_folds(
            sub_folds,
            expected_version=rule.version,
            expected_digest=rule.rule_digest,
            expected_epoch=rule.fence_epoch,
        )
        window_epoch = end_utc // cfg.window_seconds
        outcome = self._commit_shard_with_retry(
            expected_lock_rev,
            idempotency_key=idempotency_key,
            cage_id=cage_id,
            shard_id=shard_id,
            window_epoch=window_epoch,
            rule_version=rule.version,
            payload=merged_fold.to_payload(),
            fold_digest=merged_fold.fold_digest,
        )
        return {
            "commit_id": outcome.record.commit_id,
            "deduplicated": outcome.deduplicated,
            "lock_rev": outcome.lock_rev,
            "rule_version": rule.version,
            "fence_epoch": rule.fence_epoch,
            "fold_digest": merged_fold.fold_digest,
            "active_count": merged_fold.active_count,
            "masked_count": merged_fold.masked_count,
            "future_rejected_count": batch.future_rejected_count,
            "padding_slot_count": batch.padding_slot_count,
            "global_do_mean": merged_fold.global_do_mean,
            "global_oxygen_flux": merged_fold.global_oxygen_flux,
        }

    def _fold_active_shards(
        self,
        rule,
        after_rowid: int = 0,
        max_rowid: int | None = None,
    ) -> OxygenFoldResult:
        """Fold active shard rows matching the rule, streaming from the ledger."""

        def _matching_folds():
            for shard in self.wal.iter_active_shard_rows(after_rowid, max_rowid):
                payload = json.loads(shard["payload_json"])
                if (
                    int(payload.get("rule_version", -1)) == rule.version
                    and str(payload.get("rule_digest", "")) == rule.rule_digest
                    and int(payload.get("fence_epoch", -1)) == rule.fence_epoch
                ):
                    yield self.fold_svc.fold_from_payload(payload)

        return self.fold_svc.merge_folds(
            _matching_folds(),
            expected_version=rule.version,
            expected_digest=rule.rule_digest,
            expected_epoch=rule.fence_epoch,
        )

    def _rebuild_active_fold(self, ledger=None) -> OxygenFoldResult:
        rule = ledger.active_rule if ledger is not None else self.wal.get_active_rule()
        if ledger is not None:
            def _from_snapshot():
                for shard in ledger.active_shards:
                    payload = json.loads(shard.payload_json)
                    if (
                        int(payload.get("rule_version", -1)) == rule.version
                        and str(payload.get("rule_digest", "")) == rule.rule_digest
                        and int(payload.get("fence_epoch", -1)) == rule.fence_epoch
                    ):
                        yield self.fold_svc.fold_from_payload(payload)

            return self.fold_svc.merge_folds(
                _from_snapshot(),
                expected_version=rule.version,
                expected_digest=rule.rule_digest,
                expected_epoch=rule.fence_epoch,
            )
        return self._fold_active_shards(rule)

    def _compute_step(
        self,
        rule,
        target_do_flux: float | None,
    ) -> tuple[OxygenFoldResult, Any, Any, RespirationModelState, Any, int]:
        """Fold the active ledger and apply the gate + stepper purely in memory.

        Returns the merged fold, decision, outcome, next model/fence, and the
        newest active-shard rowid included in the fold.
        """
        snapshot_rowid = self.wal.get_active_shard_max_rowid()
        merged_fold = self._fold_active_shards(rule, max_rowid=snapshot_rowid)
        return self._apply_step_on_fold(rule, merged_fold, target_do_flux, snapshot_rowid)

    def _apply_step_on_fold(
        self,
        rule,
        merged_fold: OxygenFoldResult,
        target_do_flux: float | None,
        snapshot_rowid: int,
    ) -> tuple[OxygenFoldResult, Any, Any, RespirationModelState, Any, int]:
        gate_decision = self.gate.evaluate_fold(
            merged_fold,
            self._model_state,
            self._fence_state,
            rule,
            auto_reset_stale=True,
        )
        step_outcome = self.stepper.step_from_fold(
            self._model_state,
            merged_fold,
            rule,
            target_do_flux=target_do_flux,
            auto_reset_stale=True,
            anomaly_attenuation=gate_decision.effective_attenuation,
        )
        return (
            merged_fold,
            gate_decision,
            step_outcome,
            step_outcome.updated_state,
            gate_decision.updated_fence,
            snapshot_rowid,
        )

    def train_step(
        self,
        target_do_flux: float | None = None,
        expected_lock_rev: int | None = None,
        idempotency_key: str | None = None,
        commit: bool = True,
    ) -> dict[str, Any]:
        """Evaluate algal gate and run one clipped respiration-rate step over active shards.

        The step is computed purely in memory, then persisted together with its
        idempotency receipt in one ``BEGIN IMMEDIATE`` transaction. A failed
        commit therefore leaves both the respiration value and the ledger at the
        last successful checkpoint. Replaying the same ``idempotency_key`` over
        identical inputs returns the stored receipt instead of stepping twice.

        Training computes outside the ledger lock, so concurrent buoys keep
        committing. At commit time the ledger revision is re-checked under the
        lock; if late shards landed meanwhile the step is recomputed and folded
        in, guaranteeing training includes every reading committed before it and
        avoiding an unbounded optimistic-lock race.
        """
        with self._train_lock:
            explicit = expected_lock_rev is not None
            rule, snap_rev, _ = self.wal.get_active_rule_and_lock()
            (
                merged_fold,
                gate_decision,
                step_outcome,
                next_model,
                next_fence,
                snap_rowid,
            ) = self._compute_step(rule, target_do_flux)
            fold_digest = merged_fold.fold_digest

            result = self._step_result(
                merged_fold, gate_decision, step_outcome, next_model, snap_rev, fold_digest
            )

            if not commit:
                self._model_state = next_model
                self._fence_state = next_fence
                result["checkpoint_id"] = None
                return result

            with self._ledger_lock:
                rule, commit_rev, _ = self.wal.get_active_rule_and_lock()
                if commit_rev != snap_rev:
                    # Late shards arrived during the out-of-lock computation.
                    # Fold only the delta (not the whole ledger) under the ledger
                    # lock so ingestion pauses for a single incremental merge.
                    delta = self._fold_active_shards(rule, after_rowid=snap_rowid)
                    merged_fold, gate_decision, step_outcome, next_model, next_fence, snap_rowid = (
                        self._apply_step_on_fold(
                            rule,
                            self.fold_svc.merge_folds(
                                [merged_fold, delta],
                                expected_version=rule.version,
                                expected_digest=rule.rule_digest,
                                expected_epoch=rule.fence_epoch,
                            ),
                            target_do_flux,
                            self.wal.get_active_shard_max_rowid(),
                        )
                    )
                    fold_digest = merged_fold.fold_digest
                    result = self._step_result(
                        merged_fold, gate_decision, step_outcome, next_model, commit_rev, fold_digest
                    )
                use_rev = commit_rev if not explicit else int(expected_lock_rev)

                key = (
                    idempotency_key
                    if idempotency_key is not None
                    else f"step-{rule.version}-{next_model.step_count}-{merged_fold.fold_digest[:12]}"
                )
                if commit and idempotency_key is not None:
                    fold_digest = compute_step_fingerprint(fold_digest, target_do_flux)
                prep = PreparedTrainingStep(
                    rule_version=rule.version,
                    rule_digest=rule.rule_digest,
                    fence_epoch=rule.fence_epoch,
                    respiration_rate=next_model.respiration_rate,
                    salinity_coef=next_model.salinity_coef,
                    current_coef=next_model.current_coef,
                    momentum={
                        "mom_resp": next_model.mom_resp,
                        "mom_sal": next_model.mom_sal,
                        "mom_cur": next_model.mom_cur,
                    },
                    step_count=next_model.step_count,
                    fence_state=asdict(next_fence),
                    fold_digest=fold_digest,
                    result={k: v for k, v in result.items()},
                )
                outcome = self.wal.commit_training_step(
                    idempotency_key=key,
                    prep=prep,
                    expected_lock_rev=use_rev,
                    expected_version=rule.version,
                    expected_epoch=rule.fence_epoch,
                    dedup_fold_digest=fold_digest,
                )

            if outcome.deduplicated:
                replay = json.loads(outcome.receipt.result_json)
                replay["checkpoint_id"] = outcome.receipt.checkpoint_id
                replay["lock_rev"] = outcome.receipt.lock_rev
                replay["deduplicated"] = True
                self._model_state = self._state_from_checkpoint(outcome.checkpoint, rule)
                self._fence_state = self._fence_from_checkpoint(outcome.checkpoint, rule)
                return replay

            # Only adopt the new training state after the ledger commit succeeded.
            self._model_state = next_model
            self._fence_state = next_fence
            result["checkpoint_id"] = outcome.checkpoint.checkpoint_id
            result["lock_rev"] = outcome.checkpoint.lock_rev
            result["receipt_lock_rev"] = outcome.receipt.lock_rev
            return result

    @staticmethod
    def _step_result(
        merged_fold: OxygenFoldResult,
        gate_decision,
        step_outcome,
        next_model: RespirationModelState,
        lock_rev: int,
        fold_digest: str,
    ) -> dict[str, Any]:
        return {
            "lock_rev": lock_rev,
            "rule_version": next_model.rule_version,
            "fence_epoch": next_model.fence_epoch,
            "active_count": merged_fold.active_count,
            "fold_digest": merged_fold.fold_digest,
            "effective_attenuation": gate_decision.effective_attenuation,
            "anomalous_cage_count": gate_decision.anomalous_cage_count,
            "raw_grad_norm": step_outcome.raw_grad_norm,
            "clipped_grad_norm": step_outcome.clipped_grad_norm,
            "skipped_empty": step_outcome.skipped_empty,
            "respiration_rate": next_model.respiration_rate,
            "salinity_coef": next_model.salinity_coef,
            "current_coef": next_model.current_coef,
            "step_count": next_model.step_count,
            "step_fingerprint": fold_digest,
            "deduplicated": False,
        }

    @staticmethod
    def _state_from_checkpoint(ckpt, rule) -> RespirationModelState:
        momentum = json.loads(ckpt.momentum_json) if ckpt.momentum_json else {}
        return RespirationModelState(
            respiration_rate=float(ckpt.respiration_rate),
            salinity_coef=float(ckpt.salinity_coef),
            current_coef=float(ckpt.current_coef),
            mom_resp=float(momentum.get("mom_resp", 0.0)),
            mom_sal=float(momentum.get("mom_sal", 0.0)),
            mom_cur=float(momentum.get("mom_cur", 0.0)),
            step_count=int(ckpt.step_count),
            rule_version=ckpt.rule_version,
            rule_digest=ckpt.rule_digest,
            fence_epoch=ckpt.fence_epoch,
        )

    @staticmethod
    def _fence_from_checkpoint(ckpt, rule) -> AlgalFenceState:
        try:
            payload = json.loads(ckpt.fence_json) if ckpt.fence_json else {}
        except json.JSONDecodeError:
            payload = {}
        return AlgalFenceState(
            rule_version=rule.version,
            rule_digest=rule.rule_digest,
            fence_epoch=rule.fence_epoch,
            baseline_flux=float(payload.get("baseline_flux", 0.0)),
            ewma_bloom_score=float(payload.get("ewma_bloom_score", 0.0)),
            evaluated_cages=int(payload.get("evaluated_cages", 0)),
        )

    def update_calibration(
        self,
        param_overrides: Mapping[str, float],
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Register a new calibration rule version and isolate stale accumulators."""
        with self._train_lock:
            lock_rev = self.wal.get_ledger_state().lock_rev if expected_lock_rev is None else int(expected_lock_rev)
            new_rule, new_rev = self.wal.register_rule_version(param_overrides, expected_lock_rev=lock_rev)
            self._model_state = self.stepper.reset_for_rule(self._model_state, new_rule)
            self._fence_state = self.gate.reset_fence(new_rule)
        return {
            "rule_version": new_rule.version,
            "rule_digest": new_rule.rule_digest,
            "fence_epoch": new_rule.fence_epoch,
            "lock_rev": new_rev,
            "momentum_isolated": True,
        }

    def rollback_calibration(
        self,
        target_version: int,
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Roll back calibration rules and isolate all stale momentum and fence caches."""
        with self._train_lock:
            lock_rev = self.wal.get_ledger_state().lock_rev if expected_lock_rev is None else int(expected_lock_rev)
            rolled_rule, new_rev = self.wal.rollback_to_version(target_version, expected_lock_rev=lock_rev)
            self._model_state = self.stepper.reset_for_rule(self._model_state, rolled_rule)
            self._fence_state = self.gate.reset_fence(rolled_rule)
        return {
            "rolled_back_to_version": rolled_rule.version,
            "rule_digest": rolled_rule.rule_digest,
            "fence_epoch": rolled_rule.fence_epoch,
            "lock_rev": new_rev,
            "stale_state_isolated": True,
        }

    def retract_shard(
        self,
        shard_id: str,
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Retract a late/corrupted shard and recompute active cage fold summary."""
        with self._train_lock:
            lock_rev = self.wal.get_ledger_state().lock_rev if expected_lock_rev is None else int(expected_lock_rev)
            count, new_rev = self.wal.retract_shard(shard_id, expected_lock_rev=lock_rev)
            rebuilt = self._rebuild_active_fold()
        return {
            "shard_id": shard_id,
            "retracted_count": count,
            "lock_rev": new_rev,
            "remaining_active_count": rebuilt.active_count,
            "rebuilt_fold_digest": rebuilt.fold_digest,
        }

    def get_state(self) -> dict[str, Any]:
        """Return read-consistent ledger and model diagnostics."""
        with self._train_lock:
            ledger = self.wal.get_ledger_state()
            model_state = self._model_state
            fence_state = self._fence_state
        return {
            "journal_mode": ledger.journal_mode,
            "lock_rev": ledger.lock_rev,
            "fence_epoch": ledger.fence_epoch,
            "active_rule": asdict(ledger.active_rule),
            "active_shard_count": len(ledger.active_shards),
            "retracted_shard_count": len(ledger.retracted_shards),
            "model_state": asdict(model_state),
            "fence_state": asdict(fence_state),
        }

    def run_demo(self) -> dict[str, Any]:
        """Execute a complete offshore cage pipeline walkthrough with replay and rollback."""
        readings, end_utc = self.parity.generate_synthetic_readings(24)
        parity_report = self.parity.verify_five_topology_parity(
            readings,
            self.wal.get_active_rule(),
            end_utc,
        )
        first_ingest = self.ingest_shard("demo-key-1", "CAGE-01", "SHARD-A", readings[:12], end_utc)
        replay_ingest = self.ingest_shard("demo-key-1", "CAGE-01", "SHARD-A", readings[:12], end_utc)
        second_ingest = self.ingest_shard("demo-key-2", "CAGE-02", "SHARD-B", readings[12:], end_utc)
        step_res = self.train_step(target_do_flux=6.1)
        retract_res = self.retract_shard("SHARD-B")
        upgrade_res = self.update_calibration({"learning_rate": 0.14})
        rollback_res = self.rollback_calibration(1)
        return {
            "parity_matched": parity_report.all_matched,
            "first_ingest": first_ingest,
            "idempotent_replay_deduplicated": replay_ingest["deduplicated"],
            "second_ingest": second_ingest,
            "train_step": step_res,
            "retract": retract_res,
            "upgrade": upgrade_res,
            "rollback": rollback_res,
            "final_state": self.get_state(),
        }
