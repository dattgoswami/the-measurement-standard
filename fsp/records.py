"""The fsp/run/v1 record: loading and validation.

A run record is the minimal data a run must retain to be measurable
(SPEC.md §3). Validation here is structural — it guarantees the metrics in
`fsp.metrics` are computable and unambiguous. Legality (SPEC.md §5) is a
separate, stricter judgment made by `fsp.legality`.
"""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "fsp/run/v1"

DECISIONS = {"promote", "reject"}
CHANNEL_KINDS = {"self", "shared"}


class RecordError(ValueError):
    """A run record that cannot be measured."""


def load_record(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        record = json.load(fh)
    validate_record(record)
    return record


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RecordError(msg)


def _check_replicates(replicates: list, task_ids: set[str], where: str) -> None:
    _require(isinstance(replicates, list) and replicates, f"{where}: no replicates")
    for i, rep in enumerate(replicates):
        verdicts = rep.get("verdicts")
        _require(isinstance(verdicts, dict) and verdicts, f"{where} replicate {i}: no verdicts")
        missing = task_ids - set(verdicts)
        extra = set(verdicts) - task_ids
        _require(not missing, f"{where} replicate {i}: missing verdicts for {sorted(missing)[:3]}…"
                 if len(missing) > 3 else f"{where} replicate {i}: missing verdicts for {sorted(missing)}")
        _require(not extra, f"{where} replicate {i}: verdicts for unknown tasks {sorted(extra)[:3]}")
        _require(all(isinstance(v, bool) for v in verdicts.values()),
                 f"{where} replicate {i}: verdicts must be booleans")


def validate_record(record: dict) -> None:
    _require(record.get("schema") == SCHEMA, f"schema must be {SCHEMA!r}")
    _require(bool(record.get("run_id")), "run_id required")

    frozen = record.get("frozen") or {}
    _require(isinstance(frozen.get("model"), dict), "frozen.model required")
    _require(isinstance(frozen.get("suite"), dict), "frozen.suite required")

    tasks = record.get("tasks")
    _require(isinstance(tasks, list) and tasks, "tasks: non-empty list required")
    task_ids = set()
    for t in tasks:
        _require(bool(t.get("task_id")), "every task needs task_id")
        _require(bool(t.get("family")), f"task {t.get('task_id')}: family required")
        _require(t["task_id"] not in task_ids, f"duplicate task_id {t['task_id']}")
        task_ids.add(t["task_id"])

    channels = record.get("channels")
    _require(isinstance(channels, list), "channels: list required (may be empty for memoryless baselines)")
    for ch in channels:
        _require(ch.get("kind") in CHANNEL_KINDS,
                 f"channel {ch.get('name')}: kind must be one of {sorted(CHANNEL_KINDS)}")

    calibration = record.get("calibration") or {}
    _check_replicates(calibration.get("replicates", []), task_ids, "calibration")
    for rep in calibration.get("extra_replicates", []) or []:
        _check_replicates([rep], task_ids, "calibration.extra")

    phases = record.get("phases")
    _require(isinstance(phases, list) and phases, "phases: non-empty list required")
    prev_index = 0
    for ph in phases:
        idx = ph.get("phase")
        _require(isinstance(idx, int) and idx == prev_index + 1,
                 f"phases must be numbered 1..P contiguously (got {idx} after {prev_index})")
        prev_index = idx
        where = f"phase {idx}"

        gate = ph.get("gate") or {}
        _require(str(gate.get("decision", "")).lower() in DECISIONS,
                 f"{where}: gate.decision must be promote|reject")

        candidate = ph.get("candidate") or {}
        _require(bool(candidate.get("artifact_id")), f"{where}: candidate.artifact_id required")

        _require("lineage_state" in ph, f"{where}: lineage_state required")

        lineage_eval = ph.get("lineage_eval")
        if lineage_eval is not None:
            _check_replicates(lineage_eval.get("replicates", []), task_ids, f"{where}.lineage_eval")

    # the lineage must be consistent with gate decisions
    state = "M0"
    for ph in phases:
        if str(ph["gate"]["decision"]).lower() == "promote":
            state = ph["candidate"]["artifact_id"]
        _require(ph["lineage_state"] == state,
                 f"phase {ph['phase']}: lineage_state {ph['lineage_state']!r} inconsistent "
                 f"with gate decisions (expected {state!r})")


def task_families(record: dict) -> dict[str, str]:
    return {t["task_id"]: t["family"] for t in record["tasks"]}


def task_splits(record: dict) -> dict[str, str]:
    return {t["task_id"]: t.get("split", "all") for t in record["tasks"]}
