"""Legality rules L1–L12 (SPEC.md §5).

Each rule returns PASS / PARTIAL / FAIL / NA with an evidence string. A run
is **legal** iff no rule is FAIL or PARTIAL (PARTIAL means a MUST holds only
on a subset — e.g. a gate veto computed over a 6-task window instead of the
full suite).

The checker judges only what the record contains; absence of required
evidence is itself a failure (disclosure is the point). Rules whose MUSTs
are procedural (label hygiene, quarantine) are checked via declared flags in
`record["hygiene"]` — self-grading, made explicit and publishable, which
independent re-graders can then audit against the raw artifacts (L10/L11).
"""

from __future__ import annotations

from dataclasses import dataclass

PASS, PARTIAL, FAIL, NA = "PASS", "PARTIAL", "FAIL", "NA"


@dataclass
class RuleResult:
    rule: str
    title: str
    status: str
    evidence: str


def _model(record) -> RuleResult:
    m = record.get("frozen", {}).get("model", {})
    if m.get("id") and isinstance(m.get("params"), dict):
        return RuleResult("L1", "Frozen model", PASS,
                          f"model {m['id']} with pinned params {sorted(m['params'])}")
    return RuleResult("L1", "Frozen model", FAIL, "model id and decoding params not pinned in record")


def _suite(record) -> RuleResult:
    s = record.get("frozen", {}).get("suite", {})
    if not s.get("suite_hash"):
        return RuleResult("L2", "Frozen suite", FAIL, "no suite_hash")
    if s.get("frozen_before_run") and s.get("freeze_ref"):
        return RuleResult("L2", "Frozen suite", PASS,
                          f"suite {str(s['suite_hash'])[:12]} frozen before run ({s['freeze_ref']})")
    return RuleResult("L2", "Frozen suite", FAIL,
                      "suite_hash present but pre-run freeze not evidenced (frozen_before_run/freeze_ref)")


def _harness(record) -> RuleResult:
    h = record.get("frozen", {}).get("harness", {})
    if h.get("name") and (h.get("versions_lock_sha256") or h.get("version")):
        return RuleResult("L3", "Frozen harness", PASS,
                          f"{h['name']} pinned ({h.get('versions_lock_sha256') or h.get('version')})")
    return RuleResult("L3", "Frozen harness", FAIL, "harness versions not pinned")


def _memory(record) -> RuleResult:
    bad = [ph["phase"] for ph in record["phases"]
           if ph["candidate"].get("memory_bytes") is None
           or ph["candidate"].get("memory_items") is None]
    if not bad:
        return RuleResult("L4", "Enumerable memory", PASS,
                          "every candidate has artifact_id + bytes + items")
    return RuleResult("L4", "Enumerable memory", FAIL,
                      f"phases {bad}: memory not sized (bytes/items missing)")


def _calibration(record) -> RuleResult:
    cal = record.get("calibration", {})
    k = len(cal.get("replicates", []))
    extra = len(cal.get("extra_replicates", []) or [])
    if k >= 3 and cal.get("quarantined", False):
        note = f"; +{extra} pooled memory-empty observation(s)" if extra else ""
        return RuleResult("L5", "Calibration first", PASS,
                          f"{k} quarantined memory-empty replicates{note}")
    if k >= 3:
        return RuleResult("L5", "Calibration first", PARTIAL,
                          f"{k} replicates but quarantine not declared")
    return RuleResult("L5", "Calibration first", FAIL,
                      f"only {k} quarantined calibration replicates (MUST >= 3)")


def _gate(record) -> RuleResult:
    scopes = {str(ph["gate"].get("eval_scope", "undeclared")) for ph in record["phases"]}
    rules = {str(ph["gate"].get("rule", "")) for ph in record["phases"]}
    if not all(rules):
        return RuleResult("L6", "Gated promotion, full-suite veto", FAIL, "gate rule undeclared")
    full = {"full-suite", "full-eval-split"}
    if scopes <= full:
        return RuleResult("L6", "Gated promotion, full-suite veto", PASS,
                          f"rule(s) {sorted(rules)}; regression veto scope: {sorted(scopes)}")
    return RuleResult("L6", "Gated promotion, full-suite veto", PARTIAL,
                      f"gate veto scope {sorted(scopes)} does not cover the full suite "
                      f"(regressions outside the window are invisible to the gate)")


def _quarantine(record) -> RuleResult:
    cal_q = record.get("calibration", {}).get("quarantined", False)
    gate_q = all(ph["gate"].get("quarantined", False) for ph in record["phases"])
    if cal_q and gate_q:
        return RuleResult("L7", "Quarantine", PASS,
                          "gate and calibration episodes never feed any channel")
    missing = [] if cal_q else ["calibration"]
    missing += [f"phase {ph['phase']} gate" for ph in record["phases"]
                if not ph["gate"].get("quarantined", False)]
    return RuleResult("L7", "Quarantine", FAIL, f"quarantine not evidenced for: {missing}")


def _hygiene(record) -> RuleResult:
    h = record.get("hygiene", {})
    needed = ("distiller_blind_to_labels", "hidden_tests_isolated", "tamper_policy")
    if all(h.get(k) for k in needed):
        return RuleResult("L8", "Label hygiene", PASS,
                          f"declared: blind distiller, isolated hidden tests, tamper policy = {h['tamper_policy']}")
    missing = [k for k in needed if not h.get(k)]
    return RuleResult("L8", "Label hygiene", FAIL, f"not declared/held: {missing}")


def _channels(record) -> RuleResult:
    chs = record.get("channels", [])
    if not chs:
        return RuleResult("L9", "Channel declaration", FAIL, "no channels declared")
    undeclared = [ph["phase"] for ph in record["phases"]
                  if ph["candidate"].get("distilled_from_splits") is None]
    if undeclared:
        return RuleResult("L9", "Channel declaration", FAIL,
                          f"phases {undeclared}: distill splits undeclared")
    kinds = sorted({ch["kind"] for ch in chs})
    ungated = [ch["name"] for ch in chs if not ch.get("gated", False)]
    note = f"; ungated channel(s) {ungated} accrete outside the gate — states not exactly replicable, transfer claims capped" if ungated else ""
    return RuleResult("L9", "Channel declaration", PASS,
                      f"channels declared ({', '.join(kinds)}); distill splits declared{note}")


def _disclosure(record) -> RuleResult:
    problems = []
    for ph in record["phases"]:
        if not ph["gate"].get("reason"):
            problems.append(f"phase {ph['phase']}: gate reason missing")
    decisions = [str(ph["gate"]["decision"]).lower() for ph in record["phases"]]
    if "reject" not in decisions and len(decisions) >= 3:
        problems.append("no REJECT decisions recorded across >=3 phases "
                        "(verify rejects were not omitted — survivorship check)")
    evals = [ph for ph in record["phases"] if ph.get("lineage_eval")]
    if not evals:
        problems.append("no lineage evaluations with per-task verdicts")
    if problems:
        return RuleResult("L10", "Full disclosure", PARTIAL, "; ".join(problems))
    return RuleResult("L10", "Full disclosure", PASS,
                      "all decisions (incl. rejects) with reasons; per-task verdicts present")


def _integrity(record) -> RuleResult:
    integ = record.get("integrity", {})
    if not integ.get("checksums") and not integ.get("episodes_sha256"):
        return RuleResult("L11", "Integrity evidence", FAIL, "no checksums for published artifacts")
    extras = [k for k in ("receipts", "repro_cmd") if integ.get(k)]
    return RuleResult("L11", "Integrity evidence", PASS,
                      f"checksums present; also: {extras or 'none of receipts/repro (SHOULDs)'}")


def _no_posthoc(record) -> RuleResult:
    s = record.get("frozen", {}).get("suite", {})
    if not s.get("frozen_before_run"):
        return RuleResult("L12", "No post-hoc suite selection", FAIL,
                          "suite not evidenced as frozen before results")
    prov = s.get("pool_provenance")
    if prov:
        return RuleResult("L12", "No post-hoc suite selection", PASS,
                          f"pool->freeze provenance: {prov}")
    return RuleResult("L12", "No post-hoc suite selection", PARTIAL,
                      "frozen before run, but candidate-pool provenance undeclared")


ALL_RULES = [_model, _suite, _harness, _memory, _calibration, _gate,
             _quarantine, _hygiene, _channels, _disclosure, _integrity, _no_posthoc]


def check_legality(record: dict) -> tuple[bool, list[RuleResult]]:
    results = [rule(record) for rule in ALL_RULES]
    legal = all(r.status == PASS for r in results)
    return legal, results
