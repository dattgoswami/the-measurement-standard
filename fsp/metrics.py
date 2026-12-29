"""FSP-1 metrics (SPEC.md §4), as pure functions of a run record.

Everything here is exact: counts are integers, rates are `fractions.Fraction`,
and bands are (lo, hi) integer tuples. Floats appear only when a caller
formats output. Missing data degrades to explicit "not measurable" results,
never to silent defaults — that failure mode is what Appendix A of the spec
is about.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from .records import task_families, task_splits

Band = tuple[int, int]

PASS_ALL = "pass_all"
FAIL_ALL = "fail_all"
FLICKER = "flicker"


# ---------------------------------------------------------------------------
# Evaluations: k replicates of one memory state on the frozen suite
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Evaluation:
    """k replicate verdict vectors over a fixed task universe."""

    tasks: tuple[str, ...]
    replicates: tuple[dict[str, bool], ...]
    tampered: int = 0
    mean_latency_ms: float | None = None
    injected_bytes: int | None = None
    memory_items: int | None = None

    @property
    def k(self) -> int:
        return len(self.replicates)

    def counts(self) -> list[int]:
        return [sum(1 for t in self.tasks if rep[t]) for rep in self.replicates]

    def band(self) -> Band:
        counts = self.counts()
        return (min(counts), max(counts))

    def band_over(self, subset: tuple[str, ...]) -> Band:
        counts = [sum(1 for t in subset if rep[t]) for rep in self.replicates]
        return (min(counts), max(counts))

    def status(self, task: str) -> str:
        verdicts = [rep[task] for rep in self.replicates]
        if all(verdicts):
            return PASS_ALL
        if not any(verdicts):
            return FAIL_ALL
        return FLICKER

    def pass_all(self) -> frozenset[str]:
        return frozenset(t for t in self.tasks if self.status(t) == PASS_ALL)

    def fail_all(self) -> frozenset[str]:
        return frozenset(t for t in self.tasks if self.status(t) == FAIL_ALL)

    def flicker(self) -> frozenset[str]:
        return frozenset(t for t in self.tasks if self.status(t) == FLICKER)

    def frontier(self) -> frozenset[str]:
        """Tasks not reliably solved: everything that is not PASS-all."""
        return frozenset(self.tasks) - self.pass_all()


def strictly_exceeds(a: Band, b: Band) -> bool:
    """A's worst replicate beats B's best replicate (SPEC §2)."""
    return a[0] > b[1]


def _eval_from_dict(d: dict, tasks: tuple[str, ...]) -> Evaluation:
    reps = tuple(dict(rep["verdicts"]) for rep in d["replicates"])
    tampered = sum(int(rep.get("tampered", 0)) for rep in d["replicates"])
    latencies = [rep.get("cost", {}).get("mean_latency_ms") for rep in d["replicates"]]
    latencies = [x for x in latencies if x is not None]
    injected = [rep.get("cost", {}).get("injected_bytes") for rep in d["replicates"]]
    injected = [x for x in injected if x is not None]
    items = [rep.get("cost", {}).get("memory_items") for rep in d["replicates"]]
    items = [x for x in items if x is not None]
    return Evaluation(
        tasks=tasks,
        replicates=reps,
        tampered=tampered,
        mean_latency_ms=(sum(latencies) / len(latencies)) if latencies else None,
        injected_bytes=injected[0] if injected else None,
        memory_items=items[0] if items else None,
    )


# ---------------------------------------------------------------------------
# Transitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Transition:
    """Conservative fixed/regressed sets for M_prev -> M_next (SPEC §2)."""

    fixed: frozenset[str]        # FAIL-all -> PASS-all
    regressed: frozenset[str]    # PASS-all -> not PASS-all
    churn: frozenset[str]        # any status change at all
    frontier_before: frozenset[str]

    @property
    def fix_rate(self) -> Fraction | None:
        """π_p — the plasticity signal (SPEC §4.2)."""
        if not self.frontier_before:
            return None
        return Fraction(len(self.fixed), len(self.frontier_before))

    @property
    def recurrence(self) -> Fraction | None:
        """ρ_p = 1 − π_p (mistake recurrence)."""
        rate = self.fix_rate
        return None if rate is None else 1 - rate


def transition(prev: Evaluation, nxt: Evaluation) -> Transition:
    fixed = prev.fail_all() & nxt.pass_all()
    regressed = frozenset(t for t in prev.pass_all() if nxt.status(t) != PASS_ALL)
    churn = frozenset(t for t in prev.tasks if prev.status(t) != nxt.status(t))
    return Transition(fixed=fixed, regressed=regressed, churn=churn,
                      frontier_before=prev.frontier())


# ---------------------------------------------------------------------------
# Run-level metrics
# ---------------------------------------------------------------------------

@dataclass
class Row:
    """One row of the R-matrix: a lineage state with its evaluation."""

    label: str                       # "M0" or "M<p> (<artifact>)"
    phase: int | None                # None for M0
    state_id: str
    evaluation: Evaluation
    channels_frozen_since_prev: bool | None = None


@dataclass
class FamilyBWT:
    family: str
    n_tasks: int
    acquisition_row: int | None      # index into rows; None = never acquired
    interval: tuple[int, int] | None  # (lo_P - hi_A, hi_P - lo_A), raw counts

    @property
    def per_task(self) -> tuple[Fraction, Fraction] | None:
        if self.interval is None:
            return None
        return (Fraction(self.interval[0], self.n_tasks),
                Fraction(self.interval[1], self.n_tasks))


@dataclass
class GateRow:
    phase: int
    decision: str
    rule: str
    reason: str
    eval_scope: str
    artifact_id: str
    memory_bytes: int | None
    memory_items: int | None
    regressions_avoided: int | None = None   # rejects only
    lift_forgone: int | None = None          # rejects only


@dataclass
class TransferReport:
    rung_cap: str                    # "T1" | "T2" | "T3"
    cap_reason: str
    rei_gained: frozenset[str]       # FAIL-all(M0) -> PASS-all(final)
    rei_lost: frozenset[str]         # PASS-all(M0) -> not PASS-all(final)
    per_task_rung: dict[str, str]


@dataclass
class RunMetrics:
    rows: list[Row]
    families: list[str]
    family_tasks: dict[str, tuple[str, ...]]
    transitions: list[Transition]           # rows[i] -> rows[i+1]
    family_bwt: list[FamilyBWT]
    aggregate_bwt: tuple[Fraction, Fraction] | None
    gates: list[GateRow]
    transfer: TransferReport
    streak: int
    saturated: bool
    streak_k: int
    warnings: list[str] = field(default_factory=list)

    # -- convenience -------------------------------------------------------
    def r_matrix(self) -> list[dict]:
        out = []
        for row in self.rows:
            cells = {"overall": row.evaluation.band()}
            for fam in self.families:
                cells[fam] = row.evaluation.band_over(self.family_tasks[fam])
            out.append({"label": row.label, "k": row.evaluation.k, "cells": cells,
                        "tampered": row.evaluation.tampered,
                        "mean_latency_ms": row.evaluation.mean_latency_ms,
                        "injected_bytes": row.evaluation.injected_bytes,
                        "memory_items": row.evaluation.memory_items})
        return out


def _calibration_eval(record: dict, tasks: tuple[str, ...]) -> tuple[Evaluation, int]:
    cal = record["calibration"]
    reps = list(cal["replicates"])
    quarantined = len(reps)
    reps += list(cal.get("extra_replicates", []) or [])
    return _eval_from_dict({"replicates": reps}, tasks), quarantined


def compute_metrics(record: dict, streak_k: int = 3) -> RunMetrics:
    families_by_task = task_families(record)
    splits = task_splits(record)
    tasks = tuple(sorted(families_by_task))
    families = sorted(set(families_by_task.values()))
    family_tasks = {f: tuple(t for t in tasks if families_by_task[t] == f)
                    for f in families}
    warnings: list[str] = []

    # ---- rows: M0 (pooled calibration) + every phase with a lineage eval --
    cal_eval, _ = _calibration_eval(record, tasks)
    rows: list[Row] = [Row(label="M0", phase=None, state_id="M0", evaluation=cal_eval)]
    if cal_eval.k == 1:
        warnings.append("calibration has k=1: the noise band is unmeasured")

    gates: list[GateRow] = []
    distilled_splits: set[str] = set()
    for ph in record["phases"]:
        gate = ph["gate"]
        cand = ph["candidate"]
        decision = str(gate["decision"]).lower()

        g = GateRow(
            phase=ph["phase"], decision=decision,
            rule=str(gate.get("rule", "?")), reason=str(gate.get("reason", "")),
            eval_scope=str(gate.get("eval_scope", "undeclared")),
            artifact_id=cand["artifact_id"],
            memory_bytes=cand.get("memory_bytes"), memory_items=cand.get("memory_items"),
        )
        if decision == "reject":
            inc = gate.get("incumbent_pass")
            cnd = gate.get("candidate_pass")
            if inc is not None and cnd is not None:
                g.regressions_avoided = len(set(inc) - set(cnd))
                g.lift_forgone = max(0, len(set(cnd)) - len(set(inc)))
        gates.append(g)

        distilled_splits |= set(cand.get("distilled_from_splits", []) or [])

        ev = ph.get("lineage_eval")
        if ev is not None:
            evaluation = _eval_from_dict(ev, tasks)
            state_is_candidate = ph["lineage_state"] == cand["artifact_id"]
            injected = evaluation.injected_bytes
            if injected is None and state_is_candidate:
                injected = cand.get("memory_bytes")
            items = evaluation.memory_items
            if items is None and state_is_candidate:
                items = cand.get("memory_items")
            if (injected, items) != (evaluation.injected_bytes, evaluation.memory_items):
                evaluation = Evaluation(
                    tasks=evaluation.tasks, replicates=evaluation.replicates,
                    tampered=evaluation.tampered,
                    mean_latency_ms=evaluation.mean_latency_ms,
                    injected_bytes=injected, memory_items=items,
                )
            if evaluation.k == 1:
                warnings.append(f"phase {ph['phase']}: lineage eval has k=1 (degenerate band)")
            rows.append(Row(
                label=f"M{ph['phase']} ({ph['lineage_state']})",
                phase=ph["phase"], state_id=ph["lineage_state"], evaluation=evaluation,
                channels_frozen_since_prev=ph.get("channels_frozen_since_prev"),
            ))
        else:
            warnings.append(f"phase {ph['phase']}: no lineage eval "
                            f"(state {ph['lineage_state']} promoted but never measured)")

    # ---- transitions & plasticity ----------------------------------------
    transitions = [transition(rows[i].evaluation, rows[i + 1].evaluation)
                   for i in range(len(rows) - 1)]

    # ---- family BWT -------------------------------------------------------
    fam_bwt: list[FamilyBWT] = []
    total_interval = [Fraction(0), Fraction(0)]
    total_tasks = 0
    for fam in families:
        subset = family_tasks[fam]
        base = rows[0].evaluation.band_over(subset)
        acq = None
        for i in range(1, len(rows)):
            if strictly_exceeds(rows[i].evaluation.band_over(subset), base):
                acq = i
                break
        if acq is None:
            fam_bwt.append(FamilyBWT(fam, len(subset), None, None))
            continue
        a = rows[acq].evaluation.band_over(subset)
        p = rows[-1].evaluation.band_over(subset)
        interval = (p[0] - a[1], p[1] - a[0])
        fam_bwt.append(FamilyBWT(fam, len(subset), acq, interval))
        total_interval[0] += interval[0]
        total_interval[1] += interval[1]
        total_tasks += len(subset)
    aggregate = ((total_interval[0] / total_tasks, total_interval[1] / total_tasks)
                 if total_tasks else None)

    # ---- transfer ladder ---------------------------------------------------
    has_self = any(ch.get("kind") == "self" for ch in record["channels"])
    eval_splits = set(splits.values())
    if has_self:
        cap, why = "T1", "a self-memory channel is active (per-task artifacts injected)"
    elif distilled_splits >= eval_splits:
        cap, why = "T1", "distillation consumed episodes from every eval split"
    else:
        cap, why = "T2", ("distillation restricted to splits "
                          f"{sorted(distilled_splits)}; tasks outside them are transfer-eligible")
    final = rows[-1].evaluation
    gained = cal_eval.fail_all() & final.pass_all()
    lost = frozenset(t for t in cal_eval.pass_all() if final.status(t) != PASS_ALL)
    per_task = {}
    for t in gained:
        if cap == "T1":
            per_task[t] = "T1"
        else:
            per_task[t] = "T2" if splits[t] not in distilled_splits else "T1"
    transfer = TransferReport(rung_cap=cap, cap_reason=why,
                              rei_gained=gained, rei_lost=lost, per_task_rung=per_task)

    # ---- saturation streak -------------------------------------------------
    # A phase produced lift iff it yielded a lineage evaluation whose band
    # strictly exceeds the previous state's band. REJECT phases and promoted-
    # but-never-evaluated phases produce no lift by definition — they count
    # toward the streak (that is the point of the detector).
    row_by_phase = {row.phase: i for i, row in enumerate(rows) if row.phase is not None}
    lifts: list[bool] = []
    for ph in record["phases"]:
        i = row_by_phase.get(ph["phase"])
        lifts.append(
            i is not None and i > 0 and
            strictly_exceeds(rows[i].evaluation.band(), rows[i - 1].evaluation.band())
        )
    streak = 0
    for lifted in reversed(lifts):
        if lifted:
            break
        streak += 1
    saturated = streak >= streak_k

    return RunMetrics(rows=rows, families=families, family_tasks=family_tasks,
                      transitions=transitions, family_bwt=fam_bwt,
                      aggregate_bwt=aggregate, gates=gates, transfer=transfer,
                      streak=streak, saturated=saturated, streak_k=streak_k,
                      warnings=warnings)
