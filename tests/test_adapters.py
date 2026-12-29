"""Adapters against the real on-disk datasets (skipped where absent).

These tests assert the published run-1 facts: per-cycle completions
14/16/16/15 of 24, decisions [promote, reject, promote, promote], a
[14,14] calibration band over 4 memory-empty observations, and the
learning-layer demo arc 7 -> 8 -> 10 with two rejects.
"""

from __future__ import annotations

import os
import unittest
from fractions import Fraction
from pathlib import Path

from fsp.legality import check_legality
from fsp.metrics import compute_metrics
from fsp.records import validate_record

# Point these at a cl-agent checkout and a learning-layer store to run the tests.
CL_AGENT_ROOT = Path(os.environ.get("FSP_CL_AGENT_ROOT", "../cl-agent"))
LL_STORE = Path(os.environ.get("FSP_LL_STORE", "../learning-layer/layer-store"))


@unittest.skipUnless((CL_AGENT_ROOT / "data" / "experiments" / "v1").exists(),
                     "cl-agent run-1 data not on this machine")
class TestClAgentRun1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fsp.adapters.cl_agent_v1 import ingest
        cls.record = ingest(CL_AGENT_ROOT)
        validate_record(cls.record)
        cls.m = compute_metrics(cls.record)

    def test_calibration_pools_four_memory_empty_observations(self):
        m0 = self.m.rows[0].evaluation
        self.assertEqual(m0.k, 4)                    # 3 quarantined reps + cycle-1
        self.assertEqual(m0.band(), (14, 14))        # width 0
        self.assertEqual(len(m0.flicker()), 0)       # zero task flips

    def test_lineage_and_bands(self):
        labels = [r.label for r in self.m.rows]
        self.assertEqual(labels, ["M0", "M1 (v1)", "M2 (v1)", "M3 (v3)"])
        bands = [r.evaluation.band() for r in self.m.rows]
        self.assertEqual(bands, [(14, 14), (16, 16), (16, 16), (15, 15)])

    def test_gate_decisions(self):
        self.assertEqual([g.decision for g in self.m.gates],
                         ["promote", "reject", "promote", "promote"])
        g2 = self.m.gates[1]
        self.assertIn("regression", g2.reason.lower())
        self.assertEqual(g2.regressions_avoided, 1)
        self.assertEqual(g2.lift_forgone, 0)

    def test_plasticity_sequence(self):
        rates = [t.fix_rate for t in self.m.transitions]
        self.assertEqual(rates, [Fraction(3, 10), Fraction(1, 8), Fraction(1, 4)])

    def test_interference_exhibit(self):
        t3 = self.m.transitions[2]
        self.assertEqual(t3.regressed,
                         frozenset({"feat-orders-note-field",
                                    "feat-users-email-validation",
                                    "repair-orders-total-noround"}))
        by_family = {fb.family: fb for fb in self.m.family_bwt}
        self.assertEqual(by_family["fastapi-validation"].interval, (-2, -2))

    def test_saturation_fires_on_the_tail(self):
        # phases 2 (reject), 3 (promote, no band-exceeding lift), 4 (never
        # evaluated) -> streak 3 -> saturated at K=3
        self.assertEqual(self.m.streak, 3)
        self.assertTrue(self.m.saturated)

    def test_run1_is_not_legal_under_fsp1(self):
        legal, results = check_legality(self.record)
        self.assertFalse(legal)
        by = {r.rule: r.status for r in results}
        self.assertEqual(by["L6"], "PARTIAL")   # 6-task gate window
        self.assertEqual(by["L5"], "PASS")
        self.assertEqual(by["L2"], "PASS")

    def test_transfer_capped_at_t1(self):
        self.assertEqual(self.m.transfer.rung_cap, "T1")
        self.assertIn("feat-items-bulk-create", self.m.transfer.rei_gained)


@unittest.skipUnless((LL_STORE / "receipts").exists(),
                     "learning-layer demo store not present")
class TestLearningLayerStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fsp.adapters.learning_layer import ingest
        cls.record = ingest(LL_STORE)
        validate_record(cls.record)
        cls.m = compute_metrics(cls.record)

    def test_demo_arc(self):
        bands = [r.evaluation.band() for r in self.m.rows]
        self.assertEqual(bands, [(7, 7), (8, 8), (10, 10)])
        self.assertEqual([g.decision for g in self.m.gates],
                         ["promote", "promote", "reject", "reject"])

    def test_rejects_count_toward_streak(self):
        self.assertEqual(self.m.streak, 2)
        self.assertFalse(self.m.saturated)

    def test_full_suite_gate_is_legal(self):
        legal, results = check_legality(self.record)
        failing = {r.rule: (r.status, r.evidence) for r in results if r.status != "PASS"}
        self.assertEqual(failing, {}, failing)
        self.assertTrue(legal)

    def test_transfer_rung_t2(self):
        # single gated shared channel, distilled from a disjoint train suite
        self.assertEqual(self.m.transfer.rung_cap, "T2")


if __name__ == "__main__":
    unittest.main()
