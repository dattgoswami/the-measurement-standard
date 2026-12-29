"""learning-layer store → fsp/run/v1 (SPEC.md Appendix B).

Reads the signed receipt chain (`receipts/*.json`). Each receipt payload
carries the full gate evidence: baseline and candidate evaluations with
per-replicate per-task verdicts, the decision + reason, policy ids, suite id,
harness version, k. The store's suite/policy/skill documents supply families
(task categories) and memory sizes.

Mapping notes:

- Cycle 1's baseline evaluation is the calibration (genesis policy = empty
  memory; learning-layer evaluations are quarantined from distillation by
  construction).
- On PROMOTE, the candidate evaluation IS the new state's evaluation (k
  replicates, full suite). On REJECT the state is unchanged and no new
  lineage evaluation exists (the carried baseline is the same measurement,
  not a fresh one) — REJECT phases contribute gate rows, not R-matrix rows.
- learning-layer has a single gated shared channel (promoted skills) and no
  self channel, and it distills from a disjoint train suite — so transfer
  claims are rung T2 by construction (SPEC §4.5).
"""

from __future__ import annotations

import json
from pathlib import Path


def _read_doc(store: Path, kind_dir: str, doc_id: str) -> dict | None:
    hexid = doc_id.split(":", 1)[-1]
    path = store / kind_dir / f"{hexid}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _eval_to_replicates(ev: dict) -> list[dict]:
    return [{"replicate": i + 1, "verdicts": dict(sorted(rep["tasks"].items())),
             "tampered": 0}
            for i, rep in enumerate(ev["replicates"])]


def _policy_memory(store: Path, policy_id: str) -> tuple[int | None, int | None]:
    doc = _read_doc(store, "policies", policy_id)
    if doc is None:
        return None, None
    skill_ids = doc.get("skills") or doc.get("skill_ids") or []
    total = 0
    for sid in skill_ids:
        sdoc = _read_doc(store, "skills", sid)
        if sdoc and "text" in sdoc:
            total += len(sdoc["text"].encode("utf-8"))
    return total, len(skill_ids)


def ingest(store: str | Path, run_id: str | None = None) -> dict:
    store = Path(store)
    receipts = []
    for f in sorted((store / "receipts").glob("*.json")):
        env = json.loads(f.read_text(encoding="utf-8"))
        receipts.append((f.name, env))
    if not receipts:
        raise ValueError(f"no receipts in {store}")

    payloads = [env["payload"] for _, env in receipts]
    if run_id is None:
        run_id = payloads[-1]["run_id"]
    payloads = [p for p in payloads if p["run_id"] == run_id]
    if not payloads:
        raise ValueError(f"no receipts for run {run_id}")
    payloads.sort(key=lambda p: p["cycle"])

    first = payloads[0]
    suite_id = first["eval_suite_id"]
    suite_doc = _read_doc(store, "suites", suite_id)

    baseline_tasks = sorted(first["baseline"]["replicates"][0]["tasks"])
    families = {}
    if suite_doc:
        for t in suite_doc.get("tasks", []):
            name = t.get("fn_name") or t.get("name") or t.get("task_id")
            families[name] = t.get("category", "uncategorized")
    tasks = [{"task_id": t, "family": families.get(t, "uncategorized"),
              "split": "eval", "weight": 1} for t in baseline_tasks]

    calibration = {
        "k": len(first["baseline"]["replicates"]),
        "quarantined": True,
        "replicates": _eval_to_replicates(first["baseline"]),
    }

    phases = []
    state = "M0"
    for p in payloads:
        decision = p["decision"].lower()
        cand = p["candidate"]
        artifact = f"π:{cand['policy_id'].split(':', 1)[-1][:12]}"
        mem_bytes, mem_items = _policy_memory(store, cand["policy_id"])
        if decision == "promote":
            state = artifact

        inc_pass = None
        cand_pass = None
        base_reps = p["baseline"]["replicates"]
        cand_reps = cand["replicates"]
        if base_reps and cand_reps:
            inc_pass = sorted(t for t in base_reps[0]["tasks"]
                              if all(r["tasks"][t] for r in base_reps))
            cand_pass = sorted(t for t in cand_reps[0]["tasks"]
                               if all(r["tasks"][t] for r in cand_reps))

        lineage_eval = None
        if decision == "promote":
            reps = _eval_to_replicates(cand)
            if mem_bytes is not None:
                for rep in reps:
                    rep["cost"] = {"injected_bytes": mem_bytes}
            lineage_eval = {"k": len(reps), "replicates": reps}

        phases.append({
            "phase": p["cycle"],
            "experience": {"episodes": None,
                           "episode_ref": f"train suite {p.get('train_suite_id', '?')[:19]}"},
            "candidate": {
                "artifact_id": artifact,
                "memory_bytes": mem_bytes, "memory_items": mem_items,
                "distilled_from_splits": ["train"],
                "channel": "shared",
                "skill": cand.get("skill_name"),
            },
            "gate": {
                "decision": decision,
                "rule": p["rule"]["name"] if isinstance(p.get("rule"), dict) else str(p.get("rule")),
                "reason": p.get("reason", ""),
                "eval_scope": "full-suite",
                "quarantined": True,
                "incumbent_pass": inc_pass,
                "candidate_pass": cand_pass,
            },
            "lineage_state": state,
            "channels_frozen_since_prev": True,
            "lineage_eval": lineage_eval,
        })

    last_env = receipts[-1][1]
    return {
        "schema": "fsp/run/v1",
        "run_id": f"learning-layer-{run_id}",
        "frozen": {
            "model": {"id": first["model_id"], "params": {"deterministic": True}},
            "harness": {"name": first.get("harness", "learning-layer"),
                        "version": first.get("harness", "learning-layer/0.1.0")},
            "suite": {"suite_hash": suite_id, "n_tasks": len(tasks),
                      "frozen_before_run": True,
                      "freeze_ref": "content-addressed suite id (frozen at init)",
                      "pool_provenance": "demo_tasks.py -> layer init"},
        },
        "tasks": tasks,
        "channels": [
            {"name": "promoted skills (policy)", "kind": "shared", "gated": True},
        ],
        "hygiene": {
            "distiller_blind_to_labels": True,
            "hidden_tests_isolated": True,
            "tamper_policy": "isolated subprocess checker (-I); receipts signed + chained",
        },
        "calibration": calibration,
        "phases": phases,
        "integrity": {
            "checksums": "content-addressed store (doc id = sha256 of JCS body)",
            "receipt_head": last_env.get("payload_hash"),
            "receipts": f"{len(receipts)} signed receipts (Ed25519, hash-chained)",
            "repro_cmd": "layer repro --receipt N",
        },
    }
