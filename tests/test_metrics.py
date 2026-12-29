"""Golden tests: the SPEC.md §4 micro-example, hand-computed."""

from __future__ import annotations

import unittest
from fractions import Fraction

from fsp.metrics import compute_metrics, strictly_exceeds
from fsp.records import validate_record

from tests.fixtures import micro_example, with_reject_phase


class TestMicroExample(unittest.TestCase):
    def setUp(self):
        self.record = micro_example()
        validate_record(self.record)
        self.m = compute_metrics(self.record)

    def test_r_matrix_bands(self):
        rows = self.m.r_matrix()
        self.assertEqual([r["label"] for r in rows], ["M0", "M1 (m1)", "M2 (m2)"])
        self.assertEqual([r["cells"]["overall"] for r in rows],
                         [(2, 2), (3, 3), (3, 4)])
        self.assertEqual([r["cells"]["A"] for r in rows], [(1, 1), (2, 2), (3, 3)])
        self.assertEqual([r["cells"]["B"] for r in rows], [(1, 1), (1, 1), (0, 1)])

    def test_statuses_and_frontier(self):
        m0, m1, m2 = (row.evaluation for row in self.m.rows)
        self.assertEqual(m0.pass_all(), frozenset({"a1", "b1"}))
        self.assertEqual(m0.frontier(), frozenset({"a2", "a3", "b2", "b3"}))
        self.assertEqual(m2.flicker(), frozenset({"b2"}))
        self.assertEqual(m2.pass_all(), frozenset({"a1", "a2", "a3"}))

    def test_transitions(self):
        t1, t2 = self.m.transitions
        self.assertEqual(t1.fixed, frozenset({"a2"}))
        self.assertEqual(t1.regressed, frozenset())
        self.assertEqual(t1.fix_rate, Fraction(1, 4))
        self.assertEqual(t2.fixed, frozenset({"a3"}))       # b2 flickers: not fixed
        self.assertEqual(t2.regressed, frozenset({"b1"}))   # PASS-all -> not PASS-all
        self.assertEqual(t2.fix_rate, Fraction(1, 3))

    def test_family_bwt(self):
        by_family = {fb.family: fb for fb in self.m.family_bwt}
        a = by_family["A"]
        self.assertEqual(a.acquisition_row, 1)
        self.assertEqual(a.interval, (1, 1))
        self.assertEqual(a.per_task, (Fraction(1, 3), Fraction(1, 3)))
        b = by_family["B"]
        self.assertIsNone(b.acquisition_row)   # never strictly above baseline
        self.assertIsNone(b.interval)
        self.assertEqual(self.m.aggregate_bwt, (Fraction(1, 3), Fraction(1, 3)))

    def test_improvement_claims_are_band_strict(self):
        rows = self.m.rows
        self.assertTrue(strictly_exceeds(rows[1].evaluation.band(), rows[0].evaluation.band()))
        self.assertFalse(strictly_exceeds(rows[2].evaluation.band(), rows[1].evaluation.band()))

    def test_transfer_ladder(self):
        tr = self.m.transfer
        self.assertEqual(tr.rung_cap, "T2")   # shared channel only, disjoint train split
        self.assertEqual(tr.rei_gained, frozenset({"a2", "a3"}))
        self.assertEqual(tr.rei_lost, frozenset({"b1"}))
        self.assertEqual(tr.per_task_rung, {"a2": "T2", "a3": "T2"})

    def test_streak(self):
        # phase 1 lifted, phase 2 did not ([3,4] does not strictly exceed [3,3])
        self.assertEqual(self.m.streak, 1)
        self.assertFalse(self.m.saturated)

    def test_self_channel_caps_transfer_at_t1(self):
        record = micro_example()
        record["channels"].append({"name": "reflections", "kind": "self", "gated": False})
        m = compute_metrics(record)
        self.assertEqual(m.transfer.rung_cap, "T1")
        self.assertEqual(set(m.transfer.per_task_rung.values()), {"T1"})


class TestRejectPhase(unittest.TestCase):
    def setUp(self):
        self.record = with_reject_phase(micro_example())
        validate_record(self.record)
        self.m = compute_metrics(self.record)

    def test_reject_creates_no_row_but_counts_in_streak(self):
        self.assertEqual(len(self.m.rows), 3)       # M0, M1, M2 — no row for phase 3
        self.assertEqual(self.m.streak, 2)          # phase 2 (no lift) + phase 3 (reject)

    def test_gate_advantage(self):
        g3 = self.m.gates[2]
        self.assertEqual(g3.decision, "reject")
        self.assertEqual(g3.regressions_avoided, 1)  # a1 in incumbent_pass, not candidate_pass
        self.assertEqual(g3.lift_forgone, 0)         # 3 vs 3

    def test_lineage_consistency_enforced(self):
        record = with_reject_phase(micro_example())
        record["phases"][2]["lineage_state"] = "m3"  # reject must not advance the lineage
        with self.assertRaises(Exception):
            validate_record(record)


if __name__ == "__main__":
    unittest.main()
