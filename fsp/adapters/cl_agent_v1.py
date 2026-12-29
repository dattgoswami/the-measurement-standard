"""cl-agent run-1 → fsp/run/v1 (SPEC.md Appendix B).

Sources inside a cl-agent-github checkout:

- data/experiments/<exp>/reports/results.tsv     lineage verdicts, families,
                                                 splits, latency, tamper flags
- data/experiments/<exp>/promotions.jsonl        gate decisions (incl. REJECTs)
- data/experiments/v1-variance/rep-*/episodes.jsonl  calibration replicates
- data/experiments/<exp>/artifacts/candidates/cycle-N/  memory sizes
- experiments/v1/overnight/audit/checksums.txt   integrity

Lineage recovered from decisions: M0 → v1 → v1 (v2 REJECTed) → v3, with v4
promoted but never evaluated (no cycle 5). Cycle 1 is a memory-empty
observation and pools into calibration as an extra replicate (M0 has no
channels, so the free-replicate condition of SPEC §4.7 holds trivially).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

MODEL_ID = "ollama_chat/qwen2.5-coder:7b"
MODEL_PARAMS = {"edit_format": "whole", "num_ctx": 16384,
                "settings_file": "aider.model.settings.yml"}


def _read_results(path: Path) -> dict[int, dict[str, dict]]:
    """cycle -> task_id -> row (typed)."""
    cycles: dict[int, dict[str, dict]] = {}
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            c = int(row["cycle"])
            cycles.setdefault(c, {})[row["task_id"]] = {
                "family": row["domain"],
                "split": row["split"],
                "completed": row["completed"] == "1",
                "tampered": int(row["tampered"]),
                "latency_ms": float(row["latency_ms"]),
                "artifacts": row["artifacts"],
            }
    return cycles


def _verdicts(cycle_rows: dict[str, dict]) -> dict[str, bool]:
    return {t: r["completed"] for t, r in sorted(cycle_rows.items())}


def _replicate(cycle_rows: dict[str, dict], injected_bytes: int | None,
               memory_items: int | None = None) -> dict:
    lat = [r["latency_ms"] for r in cycle_rows.values()]
    rep = {
        "replicate": 1,
        "verdicts": _verdicts(cycle_rows),
        "tampered": sum(r["tampered"] for r in cycle_rows.values()),
        "cost": {"mean_latency_ms": round(sum(lat) / len(lat), 1)},
    }
    if injected_bytes is not None:
        rep["cost"]["injected_bytes"] = injected_bytes
    if memory_items is not None:
        rep["cost"]["memory_items"] = memory_items
    return rep


def _calibration_reps(variance_dir: Path, task_ids: set[str]) -> list[dict]:
    reps = []
    for i, rep_dir in enumerate(sorted(variance_dir.glob("rep-*")), start=1):
        verdicts: dict[str, bool] = {}
        with open(rep_dir / "episodes.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                ep = json.loads(line)
                verdicts[ep["task_id"]] = ep.get("outcome", {}).get("status") == "completed"
        missing = task_ids - set(verdicts)
        if missing:
            raise ValueError(f"{rep_dir.name}: no episodes for {sorted(missing)}")
        reps.append({"replicate": i, "verdicts": dict(sorted(verdicts.items())),
                     "tampered": 0})
    return reps


def _artifact_info(root: Path, exp: str, cycle: int) -> dict:
    d = root / "data" / "experiments" / exp / "artifacts" / "candidates" / f"cycle-{cycle}"
    info = {"artifact_id": f"v{cycle}", "distilled_from_splits": ["train", "valid"],
            "channel": "shared"}
    manifest = d / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        info["artifact_id"] = m.get("version", info["artifact_id"])
        info["memory_items"] = int(m.get("skills", 0)) + int(m.get("warnings", 0))
        injected = 0
        for name in ("PROGRAM.md", "SKILLS.md"):
            f = d / name
            if f.exists():
                injected += f.stat().st_size
        info["memory_bytes"] = injected or None
    return info


def ingest(root: str | Path, experiment: str = "v1") -> dict:
    root = Path(root)
    exp_dir = root / "data" / "experiments" / experiment
    results = _read_results(exp_dir / "reports" / "results.tsv")
    n_cycles = max(results)
    first = results[min(results)]
    task_ids = set(first)

    tasks = [{"task_id": t, "family": r["family"], "split": r["split"], "weight": 1}
             for t, r in sorted(first.items())]

    # gate decisions
    promotions = []
    with open(exp_dir / "promotions.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                promotions.append(json.loads(line))
    promotions.sort(key=lambda p: p["cycle"])

    # calibration: 3 quarantined replicates + cycle-1 (memory-empty) pooled
    variance_dir = root / "data" / "experiments" / "v1-variance"
    cal_reps = _calibration_reps(variance_dir, task_ids)
    extra = [_replicate(results[1], injected_bytes=0)]
    extra[0]["note"] = "cycle-1 main pass: memory-empty observation pooled per SPEC §4.7"

    # phases
    phases = []
    state = "M0"
    for p in promotions:
        cycle = p["cycle"]
        candidate = _artifact_info(root, experiment, cycle)
        decision = p["decision"].lower()
        if decision == "promote":
            state = candidate["artifact_id"]
        gate = {
            "decision": decision,
            "rule": "primary-lift+zero-legacy-regression+smoke",
            "reason": p.get("reason", ""),
            "eval_scope": f"valid-split({len(p.get('valid_tasks', []))}/{len(task_ids)})",
            "quarantined": True,
            "incumbent_pass": p.get("previously_passing"),
            "candidate_pass": p.get("candidate_passing"),
        }
        lineage_eval = None
        eval_cycle = cycle + 1
        if eval_cycle <= n_cycles:
            rows = results[eval_cycle]
            # guard: the artifacts column must match the recovered lineage
            seen = {r["artifacts"] for r in rows.values()}
            if seen != {state} and seen != {"none"}:
                raise ValueError(f"cycle {eval_cycle}: artifacts column {seen} != "
                                 f"recovered lineage state {state!r}")
            injected = items = None
            if state != "M0":
                acycle = int(state[1:])
                info = _artifact_info(root, experiment, acycle)
                injected = info.get("memory_bytes")
                items = info.get("memory_items")
            lineage_eval = {"k": 1, "replicates": [_replicate(rows, injected, items)]}
        phases.append({
            "phase": cycle,
            "experience": {"episodes": len(results[cycle]),
                           "episode_ref": f"episodes.jsonl#cycle-{cycle}"},
            "candidate": candidate,
            "gate": gate,
            "lineage_state": state,
            "channels_frozen_since_prev": False,  # per-task reflections accrete every cycle
            "lineage_eval": lineage_eval,
        })

    checksums_file = root / "experiments" / "v1" / "overnight" / "audit" / "checksums.txt"
    episodes_sha = None
    if checksums_file.exists():
        for line in checksums_file.read_text(encoding="utf-8").splitlines():
            if "episodes.jsonl" in line and "gate" not in line:
                episodes_sha = line.split()[0]
                break

    manifest = (root / "data" / "experiments" / experiment / "artifacts" /
                "candidates" / "cycle-1" / "manifest.json")
    if manifest.exists():
        suite_hash = json.loads(manifest.read_text(encoding="utf-8"))["suite_hash"]
    else:  # repro runs park no artifacts; the scoreboard carries the same hash
        suite_hash = None
        scoreboard = exp_dir / "reports" / "scoreboard.md"
        for line in scoreboard.read_text(encoding="utf-8").splitlines():
            if line.startswith("suite_hash:"):
                suite_hash = line.split("`")[1]
                break
        if suite_hash is None:
            raise ValueError(f"no suite_hash found for experiment {experiment}")

    return {
        "schema": "fsp/run/v1",
        "run_id": f"cl-agent-{experiment}-fastapi-cl-v1",
        "frozen": {
            "model": {"id": MODEL_ID, "params": MODEL_PARAMS},
            "harness": {"name": "aider (pinned)", "version": "experiments/v1/versions.lock"},
            "suite": {"suite_hash": suite_hash, "n_tasks": len(task_ids),
                      "frozen_before_run": True, "freeze_ref": "tag:suite-freeze-v1",
                      "pool_provenance": "suite/pool.json -> freeze_suite.py --write"},
        },
        "tasks": tasks,
        "channels": [
            {"name": "reflections", "kind": "self", "gated": False},
            {"name": "program+skills bundle", "kind": "shared", "gated": True},
        ],
        "hygiene": {
            "distiller_blind_to_labels": True,
            "hidden_tests_isolated": True,
            "tamper_policy": "protected-path edits => episode tampered, scored 0, reported",
        },
        "calibration": {"k": len(cal_reps), "quarantined": True,
                        "replicates": cal_reps, "extra_replicates": extra},
        "phases": phases,
        "integrity": {
            "episodes_sha256": episodes_sha,
            "checksums": "experiments/v1/overnight/audit/checksums.txt",
            "repro_cmd": "bash experiments/v1/scripts/run_experiment.sh --cycle N (clean slate)",
            "audit": "experiments/v1/overnight/AUDIT.md (28 checks, PASS)",
        },
    }
