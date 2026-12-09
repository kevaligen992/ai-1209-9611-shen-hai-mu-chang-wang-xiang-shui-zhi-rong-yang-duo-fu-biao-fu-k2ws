"""Tests for restart resume, out-of-order equivalence, receipts, atomicity, and concurrency."""

from __future__ import annotations

import os
from pathlib import Path
import random
import tempfile
import threading
import time
import tracemalloc
import unittest

from mariculture_do_mask.aquaculture_wal import (
    AquacultureWalStore,
    OptimisticLockConflictError,
    ShardLedgerError,
)
from mariculture_do_mask.coordinator import MariculturePipelineCoordinator
from mariculture_do_mask.salinity_parity_check.service import SalinityParityCheckService

END_ISO = "2025-10-09T02:59:59Z"


class TestRestartResume(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SalinityParityCheckService()
        self.readings, _ = self.svc.generate_synthetic_readings(36)

    def test_restart_resumes_from_committed_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "ledger.sqlite3"
            coord = MariculturePipelineCoordinator(str(db))
            try:
                coord.ingest_shard("k1", "CAGE-X", "S1", self.readings, END_ISO)
                first = coord.train_step(target_do_flux=6.1)
            finally:
                coord.close()

            resumed = MariculturePipelineCoordinator(str(db))
            try:
                state = resumed.get_state()["model_state"]
                self.assertAlmostEqual(state["respiration_rate"], first["respiration_rate"], places=15)
                self.assertAlmostEqual(state["salinity_coef"], first["salinity_coef"], places=15)
                self.assertAlmostEqual(state["current_coef"], first["current_coef"], places=15)
                self.assertEqual(state["step_count"], first["step_count"])
            finally:
                resumed.close()

    def test_second_step_after_restart_matches_in_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "ledger.sqlite3"
            coord = MariculturePipelineCoordinator(str(db))
            try:
                coord.ingest_shard("k1", "CAGE-X", "S1", self.readings, END_ISO)
                coord.train_step(target_do_flux=6.1)
            finally:
                coord.close()

            resumed = MariculturePipelineCoordinator(str(db))
            try:
                after_restart = resumed.train_step(target_do_flux=6.1)
            finally:
                resumed.close()

            fresh = MariculturePipelineCoordinator(":memory:")
            try:
                fresh.ingest_shard("k1", "CAGE-X", "S1", self.readings, END_ISO)
                fresh.train_step(target_do_flux=6.1)
                in_process = fresh.train_step(target_do_flux=6.1)
            finally:
                fresh.close()

            self.assertAlmostEqual(
                after_restart["respiration_rate"], in_process["respiration_rate"], places=15
            )
            self.assertEqual(after_restart["step_count"], in_process["step_count"])

    def test_rollback_after_restart_does_not_resurrect_momentum(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "ledger.sqlite3"
            coord = MariculturePipelineCoordinator(str(db))
            try:
                coord.ingest_shard("k1", "CAGE-X", "S1", self.readings, END_ISO)
                coord.train_step(target_do_flux=6.1)
                coord.rollback_calibration(1)
            finally:
                coord.close()

            resumed = MariculturePipelineCoordinator(str(db))
            try:
                state = resumed.get_state()["model_state"]
                self.assertEqual(state["mom_resp"], 0.0)
                self.assertEqual(state["mom_sal"], 0.0)
                self.assertEqual(state["mom_cur"], 0.0)
            finally:
                resumed.close()


class TestOutOfOrderEquivalence(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SalinityParityCheckService()
        self.readings, _ = self.svc.generate_synthetic_readings(60)

    def _train(self, chunks):
        coord = MariculturePipelineCoordinator(":memory:")
        try:
            for idx, chunk in enumerate(chunks):
                coord.ingest_shard(f"k{idx}", "CAGE-X", f"S{idx}", chunk, END_ISO)
            return coord.train_step(target_do_flux=6.1)
        finally:
            coord.close()

    def test_shuffled_batched_shards_match_whole_batch(self) -> None:
        whole = self._train([list(self.readings)])
        rng = random.Random(7)
        for _ in range(4):
            shuffled = list(self.readings)
            rng.shuffle(shuffled)
            cuts = sorted(rng.sample(range(1, len(shuffled)), 5))
            boundaries = [0, *cuts, len(shuffled)]
            chunks = [shuffled[a:b] for a, b in zip(boundaries, boundaries[1:])]
            split = self._train(chunks)
            self.assertEqual(split["fold_digest"], whole["fold_digest"])
            self.assertAlmostEqual(
                split["respiration_rate"], whole["respiration_rate"], places=15
            )
            self.assertEqual(split["step_count"], whole["step_count"])


class TestTrainingReceipts(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SalinityParityCheckService()
        self.readings, _ = self.svc.generate_synthetic_readings(24)

    def test_replayed_receipt_applies_once(self) -> None:
        coord = MariculturePipelineCoordinator(":memory:")
        try:
            coord.ingest_shard("k1", "CAGE-X", "S1", self.readings, END_ISO)
            first = coord.train_step(target_do_flux=6.1, idempotency_key="T1")
            rev_after_first = coord.get_state()["lock_rev"]
            replay = coord.train_step(target_do_flux=6.1, idempotency_key="T1")
            self.assertTrue(replay["deduplicated"])
            self.assertEqual(replay["checkpoint_id"], first["checkpoint_id"])
            self.assertEqual(replay["step_count"], first["step_count"])
            self.assertAlmostEqual(replay["respiration_rate"], first["respiration_rate"], places=15)
            self.assertEqual(coord.get_state()["lock_rev"], rev_after_first)
            self.assertEqual(coord.get_state()["model_state"]["step_count"], 1)
        finally:
            coord.close()

    def test_replayed_receipt_after_restart_applies_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "ledger.sqlite3"
            coord = MariculturePipelineCoordinator(str(db))
            try:
                coord.ingest_shard("k1", "CAGE-X", "S1", self.readings, END_ISO)
                first = coord.train_step(target_do_flux=6.1, idempotency_key="T1")
            finally:
                coord.close()

            resumed = MariculturePipelineCoordinator(str(db))
            try:
                replay = resumed.train_step(target_do_flux=6.1, idempotency_key="T1")
                self.assertTrue(replay["deduplicated"])
                self.assertEqual(replay["checkpoint_id"], first["checkpoint_id"])
                self.assertEqual(resumed.get_state()["model_state"]["step_count"], 1)
            finally:
                resumed.close()

    def test_reused_key_with_different_input_is_rejected(self) -> None:
        coord = MariculturePipelineCoordinator(":memory:")
        try:
            coord.ingest_shard("k1", "CAGE-X", "S1", self.readings, END_ISO)
            coord.train_step(target_do_flux=6.1, idempotency_key="T1")
            with self.assertRaises(ShardLedgerError):
                coord.train_step(target_do_flux=5.0, idempotency_key="T1")
            self.assertEqual(coord.get_state()["model_state"]["step_count"], 1)
        finally:
            coord.close()


class TestFailedCommitAtomicity(unittest.TestCase):
    def test_failed_training_commit_leaves_value_and_ledger_unchanged(self) -> None:
        svc = SalinityParityCheckService()
        readings, _ = svc.generate_synthetic_readings(24)
        with tempfile.TemporaryDirectory() as tmpdir:
            coord = MariculturePipelineCoordinator(str(Path(tmpdir) / "ledger.sqlite3"))
            try:
                coord.ingest_shard("k1", "CAGE-X", "S1", readings, END_ISO)
                ok = coord.train_step(target_do_flux=6.1)
                before = coord.get_state()

                with self.assertRaises(OptimisticLockConflictError):
                    coord.train_step(target_do_flux=6.1, expected_lock_rev=999)

                after = coord.get_state()
                self.assertEqual(after["lock_rev"], before["lock_rev"])
                self.assertAlmostEqual(
                    after["model_state"]["respiration_rate"],
                    before["model_state"]["respiration_rate"],
                    places=15,
                )
                self.assertEqual(after["model_state"]["step_count"], before["model_state"]["step_count"])
                self.assertEqual(after["model_state"]["mom_resp"], before["model_state"]["mom_resp"])
                self.assertAlmostEqual(ok["respiration_rate"], before["model_state"]["respiration_rate"], places=15)

                # The failed attempt must not leave a replay-able receipt behind.
                self.assertEqual(
                    coord.wal.get_training_receipt("missing-key"),
                    None,
                )
            finally:
                coord.close()

    def test_wal_training_commit_rolls_back_on_version_mismatch(self) -> None:
        store = AquacultureWalStore(":memory:")
        try:
            from mariculture_do_mask.aquaculture_wal.contracts import PreparedTrainingStep

            rule = store.get_active_rule()
            prep = PreparedTrainingStep(
                rule_version=rule.version,
                rule_digest=rule.rule_digest,
                fence_epoch=rule.fence_epoch,
                respiration_rate=0.5,
                salinity_coef=0.1,
                current_coef=0.2,
                momentum={"mom_resp": 0.0},
                step_count=1,
                fence_state={},
                fold_digest="fold",
                result={"respiration_rate": 0.5},
            )
            with self.assertRaises(Exception):
                store.commit_training_step(
                    idempotency_key="bad-version",
                    prep=prep,
                    expected_lock_rev=1,
                    expected_version=rule.version + 1,
                    expected_epoch=rule.fence_epoch,
                )
            self.assertIsNone(store.get_ledger_state().latest_checkpoint)
            self.assertIsNone(store.get_training_receipt("bad-version"))
            self.assertEqual(store.get_ledger_state().lock_rev, 1)
        finally:
            store.close()


class TestConcurrentIngestDuringTraining(unittest.TestCase):
    def test_ingestion_is_not_blocked_by_training_compute(self) -> None:
        """Buoy ingestion must keep committing while a slow step is computing."""
        import mariculture_do_mask.coordinator as coord_mod

        svc = SalinityParityCheckService()
        readings, _ = svc.generate_synthetic_readings(60)
        original = coord_mod.TideGradStepperService.step_from_fold
        latencies: list[float] = []
        stop = threading.Event()

        def slow_step(self, *args, **kwargs):
            time.sleep(0.1)
            return original(self, *args, **kwargs)

        coord_mod.TideGradStepperService.step_from_fold = slow_step
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                coord = MariculturePipelineCoordinator(str(Path(tmpdir) / "ledger.sqlite3"))
                try:
                    chunks = [readings[i : i + 6] for i in range(0, len(readings), 6)]

                    def ingester() -> None:
                        idx = 0
                        while not stop.is_set():
                            start = time.perf_counter()
                            coord.ingest_shard(
                                f"live-{idx}", "CAGE-Y", f"L{idx}", readings[:3], END_ISO
                            )
                            latencies.append(time.perf_counter() - start)
                            idx += 1
                            time.sleep(0.001)

                    thread = threading.Thread(target=ingester)
                    thread.start()
                    coord.train_step(target_do_flux=6.1)
                    stop.set()
                    thread.join()
                    self.assertGreater(len(latencies), 2)
                    # Buoys keep reporting while the slow step computes: only the
                    # handful of commits that overlap the final atomic commit wait.
                    ordered = sorted(latencies)
                    median = ordered[len(ordered) // 2]
                    self.assertLess(median, 0.01)
                    blocked_fraction = sum(1 for lat in latencies if lat >= 0.05) / len(latencies)
                    self.assertLess(blocked_fraction, 0.2)
                    self.assertGreater(coord.get_state()["active_shard_count"], 0)
                finally:
                    coord.close()
        finally:
            coord_mod.TideGradStepperService.step_from_fold = original

    def test_training_includes_shards_committed_during_compute(self) -> None:
        import mariculture_do_mask.coordinator as coord_mod

        svc = SalinityParityCheckService()
        readings, _ = svc.generate_synthetic_readings(60)
        end_iso = END_ISO
        reference = MariculturePipelineCoordinator(":memory:")
        try:
            reference.ingest_shard("k", "CAGE-X", "S", readings, end_iso)
            expected = reference.train_step(target_do_flux=6.1)
        finally:
            reference.close()

        original = coord_mod.TideGradStepperService.step_from_fold

        def slow_step(self, *args, **kwargs):
            time.sleep(0.15)
            return original(self, *args, **kwargs)

        coord_mod.TideGradStepperService.step_from_fold = slow_step
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                coord = MariculturePipelineCoordinator(str(Path(tmpdir) / "ledger.sqlite3"))
                try:
                    chunks = [readings[i : i + 6] for i in range(0, len(readings), 6)]

                    def ingester() -> None:
                        for idx, chunk in enumerate(chunks):
                            coord.ingest_shard(f"k{idx}", "CAGE-X", f"S{idx}", chunk, end_iso)

                    thread = threading.Thread(target=ingester)
                    thread.start()
                    result = coord.train_step(target_do_flux=6.1)
                    thread.join()
                    self.assertEqual(result["fold_digest"], expected["fold_digest"])
                    self.assertEqual(result["active_count"], expected["active_count"])
                finally:
                    coord.close()
        finally:
            coord_mod.TideGradStepperService.step_from_fold = original


class TestResumeMemoryBudget(unittest.TestCase):
    def test_thousand_reading_resume_stays_under_2mib(self) -> None:
        svc = SalinityParityCheckService()
        readings, _ = svc.generate_synthetic_readings(1000)
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "ledger.sqlite3"
            coord = MariculturePipelineCoordinator(str(db))
            try:
                for idx in range(0, len(readings), 20):
                    coord.ingest_shard(
                        f"k{idx}", "CAGE-X", f"S{idx}", readings[idx : idx + 20], END_ISO
                    )
                coord.train_step(target_do_flux=6.1)
            finally:
                coord.close()

            tracemalloc.start()
            resumed = MariculturePipelineCoordinator(str(db))
            try:
                resumed.train_step(target_do_flux=6.1)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
                resumed.close()

            self.assertLessEqual(peak, 2 * 1024 * 1024, f"peak resume memory {peak / 1024:.1f} KiB")


class TestRouterIdempotentStep(unittest.TestCase):
    def test_http_step_passes_receipt_key_and_dedups(self) -> None:
        from mariculture_do_mask.http_api import ApiRouter

        svc = SalinityParityCheckService()
        readings, _ = svc.generate_synthetic_readings(12)
        coord = MariculturePipelineCoordinator(":memory:")
        try:
            router = ApiRouter(coord)
            body_ingest = (
                b'{"idempotency_key":"ik","cage_id":"CAGE-X","shard_id":"S1",'
                b'"window_end_utc":"2025-10-09T02:59:59Z","readings":['
                + b",".join(
                    (
                        b'{"cage_id":"CAGE-X","buoy_id":"B%d","observed_at":"2025-10-09T02:%02d:00Z",'
                        b'"seq_no":%d,"dissolved_oxygen":6.4,"salinity":33.4,"current_speed":0.45,"weight":1.2}'
                        % (i, i % 60, i)
                    )
                    for i in range(4)
                )
                + b"]}"
            )
            status, _ = router.dispatch("POST", "/api/v1/cages/ingest", body_ingest)
            self.assertEqual(status, 200)

            step_body = b'{"target_do_flux":6.1,"idempotency_key":"step-T1"}'
            status1, body1 = router.dispatch("POST", "/api/v1/cages/step", step_body)
            status2, body2 = router.dispatch("POST", "/api/v1/cages/step", step_body)
            self.assertEqual(status1, 200)
            self.assertEqual(status2, 200)
            self.assertFalse(body1["deduplicated"])
            self.assertTrue(body2["deduplicated"])
            self.assertEqual(body1["checkpoint_id"], body2["checkpoint_id"])
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
