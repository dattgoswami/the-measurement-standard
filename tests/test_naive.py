"""Reproduce SPEC.md Appendix A's exhibits to the digit.

The pre-FSP instrument stored per-cycle pass rates rounded to 4 decimals
(0.5833, 0.6667, 0.6667, 0.625) in a sparse diagonal-only matrix. Its
published run-1 numbers — BWT −0.479175, FWT +0.4896, plasticity
1.0714897994171095, reward slope +0.02576 — all follow mechanically.
"""

from __future__ import annotations

import unittest

from fsp.naive import (MissingCell, bwt_ferrum, bwt_gem, fwt_ferrum, fwt_gem,
                       plasticity_ratio, reward_curve_slope)

RUN1_RATES_4DP = {(1, 1): 0.5833, (2, 2): 0.6667, (3, 3): 0.6667, (4, 4): 0.625}
RUN1_REWARDS = [{"episode_number": 1, "avg_reward": 0.555},
                {"episode_number": 2, "avg_reward": 0.5936},
                {"episode_number": 3, "avg_reward": 0.6472},
                {"episode_number": 4, "avg_reward": 0.623}]


class TestExhibits(unittest.TestCase):
    def test_exhibit_1_bwt(self):
        """Missing off-diagonal cells default to 0.0 -> fake catastrophic forgetting."""
        self.assertAlmostEqual(bwt_ferrum(RUN1_RATES_4DP, 4), -0.479175, places=9)

    def test_exhibit_2_fwt(self):
        """Unpopulated zero-shot dict -> pretraining credited as transfer."""
        self.assertAlmostEqual(fwt_ferrum(RUN1_RATES_4DP, {}, 4), 0.4896, places=9)

    def test_exhibit_3_plasticity_ratio(self):
        """A level ratio, not an ability-to-learn measure."""
        self.assertAlmostEqual(plasticity_ratio(0.625, 0.5833),
                               1.0714897994171095, places=12)

    def test_reward_slope_matches_report(self):
        self.assertAlmostEqual(reward_curve_slope(RUN1_REWARDS), 0.02576, places=9)

    def test_gem_refuses_sparse_matrices(self):
        """The honest failure mode: unmeasured is not zero."""
        with self.assertRaises(MissingCell):
            bwt_gem(RUN1_RATES_4DP, 4)
        with self.assertRaises(MissingCell):
            fwt_gem(RUN1_RATES_4DP, {}, 4)

    def test_gem_on_dense_matrix(self):
        # 3 tasks; learner acquires each in turn, keeps 1, forgets some of 2
        R = {(1, 1): 0.9, (1, 2): 0.1, (1, 3): 0.0,
             (2, 1): 0.9, (2, 2): 0.8, (2, 3): 0.1,
             (3, 1): 0.9, (3, 2): 0.6, (3, 3): 0.7}
        b = {2: 0.05, 3: 0.05}
        # BWT = ((R[3,1]-R[1,1]) + (R[3,2]-R[2,2])) / 2 = (0.0 + -0.2) / 2
        self.assertAlmostEqual(bwt_gem(R, 3), -0.1, places=12)
        # FWT = ((R[1,2]-b2) + (R[2,3]-b3)) / 2 = (0.05 + 0.05) / 2
        self.assertAlmostEqual(fwt_gem(R, b, 3), 0.05, places=12)

    def test_normalizer_difference_documented(self):
        """ferrum divides by n, the literature by n-1 — the third, minor error.

        Same scenario, each implementation's own orientation: task 1 scores
        0.5 when learned, 0.4 after task 2. GEM (row = training step) gives
        -0.1/(n-1); ferrum (task-first indexing) gives -0.1/n.
        """
        gem_matrix = {(1, 1): 0.5, (2, 2): 0.5, (2, 1): 0.4, (1, 2): 0.5}
        ferrum_matrix = {(1, 1): 0.5, (2, 2): 0.5, (1, 2): 0.4}
        self.assertAlmostEqual(bwt_gem(gem_matrix, 2), -0.1, places=12)
        self.assertAlmostEqual(bwt_ferrum(ferrum_matrix, 2), -0.05, places=12)


if __name__ == "__main__":
    unittest.main()
