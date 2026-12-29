"""L1–L12 checker behavior on legal and deliberately-broken records."""

from __future__ import annotations

import unittest

from fsp.legality import FAIL, PARTIAL, PASS, check_legality

from tests.fixtures import micro_example, with_reject_phase


def _by_rule(results):
    return {r.rule: r for r in results}


class TestLegality(unittest.TestCase):
    def test_micro_example_is_legal(self):
        legal, results = check_legality(with_reject_phase(micro_example()))
        by = _by_rule(results)
        failing = {k: v.status for k, v in by.items() if v.status != PASS}
        self.assertEqual(failing, {}, failing)
        self.assertTrue(legal)

    def test_l2_requires_pre_run_freeze(self):
        record = micro_example()
        record["frozen"]["suite"]["frozen_before_run"] = False
        legal, results = check_legality(record)
        self.assertFalse(legal)
        self.assertEqual(_by_rule(results)["L2"].status, FAIL)
        self.assertEqual(_by_rule(results)["L12"].status, FAIL)

    def test_l4_requires_sized_memory(self):
        record = micro_example()
        del record["phases"][0]["candidate"]["memory_bytes"]
        legal, results = check_legality(record)
        self.assertFalse(legal)
        self.assertEqual(_by_rule(results)["L4"].status, FAIL)

    def test_l5_requires_three_calibration_replicates(self):
        record = micro_example()
        record["calibration"]["replicates"] = record["calibration"]["replicates"][:2]
        legal, results = check_legality(record)
        self.assertFalse(legal)
        self.assertEqual(_by_rule(results)["L5"].status, FAIL)

    def test_l6_subset_gate_window_is_partial(self):
        record = micro_example()
        record["phases"][0]["gate"]["eval_scope"] = "valid-split(6/24)"
        legal, results = check_legality(record)
        self.assertFalse(legal)
        self.assertEqual(_by_rule(results)["L6"].status, PARTIAL)

    def test_l7_requires_quarantine(self):
        record = micro_example()
        record["phases"][1]["gate"]["quarantined"] = False
        legal, results = check_legality(record)
        self.assertFalse(legal)
        self.assertEqual(_by_rule(results)["L7"].status, FAIL)

    def test_l8_requires_hygiene_declarations(self):
        record = micro_example()
        record["hygiene"]["distiller_blind_to_labels"] = False
        legal, results = check_legality(record)
        self.assertFalse(legal)
        self.assertEqual(_by_rule(results)["L8"].status, FAIL)

    def test_l9_requires_declared_distill_splits(self):
        record = micro_example()
        record["phases"][0]["candidate"]["distilled_from_splits"] = None
        legal, results = check_legality(record)
        self.assertFalse(legal)
        self.assertEqual(_by_rule(results)["L9"].status, FAIL)

    def test_l10_flags_missing_rejects_as_survivorship_risk(self):
        record = micro_example()
        record["phases"].append({**record["phases"][1], "phase": 3})
        # 3 phases, all promotes, no reject anywhere -> survivorship check trips
        legal, results = check_legality(record)
        self.assertEqual(_by_rule(results)["L10"].status, PARTIAL)
        self.assertIn("survivorship", _by_rule(results)["L10"].evidence)

    def test_l11_requires_checksums(self):
        record = micro_example()
        record["integrity"] = {}
        legal, results = check_legality(record)
        self.assertFalse(legal)
        self.assertEqual(_by_rule(results)["L11"].status, FAIL)


if __name__ == "__main__":
    unittest.main()
