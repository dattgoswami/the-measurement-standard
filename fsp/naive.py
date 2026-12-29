"""Naive continual-learning metrics — kept on purpose, clearly labeled.

Two families of functions live here:

1. `*_ferrum` — verbatim re-implementations of the pre-FSP instrument
   (`ferrum-evals/ferrum_evals/metrics/cl_metrics.py`), including its silent
   sparse-matrix defaults. These exist so SPEC.md Appendix A's exhibits
   reproduce to the digit (`tests/test_naive.py`) and so the spec's
   "category error" section is checkable, not rhetorical.

2. `*_gem` — the textbook definitions (Lopez-Paz & Ranzato, 2017) computed
   correctly on a *dense* matrix, which refuse to run on missing data.

Neither family is an FSP-1 metric. Use `fsp.metrics`.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# 1. The pre-FSP instrument, verbatim (bugs preserved deliberately)
# ---------------------------------------------------------------------------

def bwt_ferrum(r: dict[tuple[int, int], float], n: int) -> float:
    """BWT as computed by ferrum-evals: missing cells default to 0.0 and the
    normalizer is n (literature uses n-1). On a diagonal-only matrix this
    reads 'performance on every earlier task fell to zero'."""
    total = 0.0
    for i in range(1, n):
        r_after = r.get((i, n), 0.0)
        r_original = r.get((i, i), 0.0)
        total += r_after - r_original
    return total / n


def fwt_ferrum(r: dict[tuple[int, int], float], r_zero_shot: dict[int, float], n: int) -> float:
    """FWT as computed by ferrum-evals: an unpopulated zero-shot dict defaults
    to 0.0, crediting the model's entire pretrained competence as transfer."""
    total = 0.0
    for i in range(2, n + 1):
        r_after = r.get((i, i), 0.0)
        r_zs = r_zero_shot.get(i, 0.0)
        total += r_after - r_zs
    return total / n


def plasticity_ratio(r_current: float, r_baseline: float) -> float:
    """'Plasticity' as a level ratio (final/first). Measures level, not the
    remaining ability to learn — see SPEC.md §4.2 for the FSP-1 replacement."""
    if r_baseline == 0:
        return 0.0
    return r_current / r_baseline


def reward_curve_slope(episodes: list[dict[str, float]]) -> float:
    """OLS slope of avg_reward over episode_number (verbatim)."""
    n = len(episodes)
    if n < 2:
        return 0.0
    x = [e["episode_number"] for e in episodes]
    y = [e["avg_reward"] for e in episodes]
    x_mean = sum(x) / n
    y_mean = sum(y) / n
    cov_xy = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y))
    var_x = sum((xi - x_mean) ** 2 for xi in x)
    if var_x == 0:
        return 0.0
    return cov_xy / var_x


# ---------------------------------------------------------------------------
# 2. The textbook definitions, computed honestly (dense matrix required)
# ---------------------------------------------------------------------------

class MissingCell(ValueError):
    """The honest failure mode: refuse to treat unmeasured as zero."""


def _cell(R: dict[tuple[int, int], float], i: int, j: int) -> float:
    try:
        return R[(i, j)]
    except KeyError:
        raise MissingCell(f"R[{i},{j}] was never measured — GEM metrics need a "
                          f"dense matrix; measure it or use fsp.metrics") from None


def bwt_gem(R: dict[tuple[int, int], float], n: int) -> float:
    """BWT = (1/(N-1)) * sum_{i=1}^{N-1} (R[N,i] - R[i,i]).

    Convention: R[j, i] = performance on task i after training through task j
    (row = training progress, column = task), 1-indexed.
    """
    if n < 2:
        raise ValueError("BWT needs at least 2 tasks")
    total = 0.0
    for i in range(1, n):
        total += _cell(R, n, i) - _cell(R, i, i)
    return total / (n - 1)


def fwt_gem(R: dict[tuple[int, int], float], b: dict[int, float], n: int) -> float:
    """FWT = (1/(N-1)) * sum_{i=2}^{N} (R[i-1,i] - b[i]), b = zero-shot floor."""
    if n < 2:
        raise ValueError("FWT needs at least 2 tasks")
    total = 0.0
    for i in range(2, n + 1):
        if i not in b:
            raise MissingCell(f"zero-shot floor b[{i}] was never measured")
        total += _cell(R, i - 1, i) - b[i]
    return total / (n - 1)
