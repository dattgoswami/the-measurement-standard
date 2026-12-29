"""Shared test fixtures: the SPEC §4 micro-example as a run record."""

from __future__ import annotations

TASKS = ["a1", "a2", "a3", "b1", "b2", "b3"]


def _verdicts(passing: set[str]) -> dict[str, bool]:
    return {t: (t in passing) for t in TASKS}


def micro_example() -> dict:
    """6 tasks, 2 families, k=2, 2 phases — golden values in SPEC.md §4."""
    return {
        "schema": "fsp/run/v1",
        "run_id": "micro-example",
        "frozen": {
            "model": {"id": "toy-model-v1", "params": {"temperature": 0}},
            "harness": {"name": "toy-harness", "version": "1.0"},
            "suite": {"suite_hash": "deadbeef" * 8, "n_tasks": 6,
                      "frozen_before_run": True, "freeze_ref": "tag:micro-freeze",
                      "pool_provenance": "hand-written"},
        },
        "tasks": [
            {"task_id": "a1", "family": "A", "split": "eval", "weight": 1},
            {"task_id": "a2", "family": "A", "split": "eval", "weight": 1},
            {"task_id": "a3", "family": "A", "split": "eval", "weight": 1},
            {"task_id": "b1", "family": "B", "split": "eval", "weight": 1},
            {"task_id": "b2", "family": "B", "split": "eval", "weight": 1},
            {"task_id": "b3", "family": "B", "split": "eval", "weight": 1},
        ],
        "channels": [{"name": "skills", "kind": "shared", "gated": True}],
        "hygiene": {"distiller_blind_to_labels": True,
                    "hidden_tests_isolated": True,
                    "tamper_policy": "tampered => scored 0 + reported"},
        "calibration": {
            "k": 3, "quarantined": True,
            "replicates": [
                {"replicate": 1, "verdicts": _verdicts({"a1", "b1"}), "tampered": 0},
                {"replicate": 2, "verdicts": _verdicts({"a1", "b1"}), "tampered": 0},
                {"replicate": 3, "verdicts": _verdicts({"a1", "b1"}), "tampered": 0},
            ],
        },
        "phases": [
            {
                "phase": 1,
                "experience": {"episodes": 6, "episode_ref": "episodes#1"},
                "candidate": {"artifact_id": "m1", "memory_bytes": 2000,
                              "memory_items": 2, "distilled_from_splits": ["train"],
                              "channel": "shared"},
                "gate": {"decision": "promote", "rule": "variance-band-strict",
                         "reason": "band [3,3] clears [2,2]", "eval_scope": "full-suite",
                         "quarantined": True},
                "lineage_state": "m1",
                "channels_frozen_since_prev": True,
                "lineage_eval": {"k": 2, "replicates": [
                    {"replicate": 1, "verdicts": _verdicts({"a1", "a2", "b1"}),
                     "tampered": 0, "cost": {"mean_latency_ms": 100, "injected_bytes": 2000}},
                    {"replicate": 2, "verdicts": _verdicts({"a1", "a2", "b1"}),
                     "tampered": 0, "cost": {"mean_latency_ms": 100, "injected_bytes": 2000}},
                ]},
            },
            {
                "phase": 2,
                "experience": {"episodes": 6, "episode_ref": "episodes#2"},
                "candidate": {"artifact_id": "m2", "memory_bytes": 5000,
                              "memory_items": 5, "distilled_from_splits": ["train"],
                              "channel": "shared"},
                "gate": {"decision": "promote", "rule": "variance-band-strict",
                         "reason": "promoted in the example", "eval_scope": "full-suite",
                         "quarantined": True},
                "lineage_state": "m2",
                "channels_frozen_since_prev": True,
                "lineage_eval": {"k": 2, "replicates": [
                    {"replicate": 1, "verdicts": _verdicts({"a1", "a2", "a3"}),
                     "tampered": 0, "cost": {"mean_latency_ms": 140, "injected_bytes": 5000}},
                    {"replicate": 2, "verdicts": _verdicts({"a1", "a2", "a3", "b2"}),
                     "tampered": 0, "cost": {"mean_latency_ms": 150, "injected_bytes": 5000}},
                ]},
            },
        ],
        "integrity": {"checksums": "sha256 manifest (toy)", "repro_cmd": "n/a (fixture)"},
    }


def with_reject_phase(record: dict) -> dict:
    """Append a REJECT phase 3 (candidate would regress a1; no lift)."""
    record = {**record, "phases": list(record["phases"])}
    record["phases"].append({
        "phase": 3,
        "experience": {"episodes": 6, "episode_ref": "episodes#3"},
        "candidate": {"artifact_id": "m3", "memory_bytes": 7000, "memory_items": 7,
                      "distilled_from_splits": ["train"], "channel": "shared"},
        "gate": {"decision": "reject", "rule": "variance-band-strict",
                 "reason": "candidate regresses a1", "eval_scope": "full-suite",
                 "quarantined": True,
                 "incumbent_pass": ["a1", "a2", "a3"],
                 "candidate_pass": ["a2", "a3", "b2"]},
        "lineage_state": "m2",
        "channels_frozen_since_prev": True,
        "lineage_eval": None,
    })
    return record
