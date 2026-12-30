# The Frozen-Suite Protocol — FSP-1 (draft 0.1, 2026-07-11)

**How to measure whether a deployed, frozen-weight agent improved.**

Status: draft. Normative language follows RFC 2119
(MUST / SHOULD / MAY). The reference implementation lives in `fsp/` in this
repository; conformance is checked by `fsp.legality`. Version string to cite:
`FSP-1-draft-0.1`.

A run that satisfies every MUST in §5 is a **legal run** and may claim
"measured with the frozen-suite protocol (FSP-1)."

---

## 0. Summary

Deployed LLM agents are frozen-weight learners: the model does not change, but
the system around it does — episode stores, distilled skills, reflections,
retrieval memory. Teams increasingly promote those memory updates only when an
evaluation gate approves them. Yet the metrics used to discuss whether such an
agent "improved" — accuracy deltas at best, backward/forward transfer (BWT/FWT)
and plasticity when borrowed from continual learning — were defined for
weight-updating learners on task sequences, and porting them unchanged produces
numbers that are wrong in identifiable, mechanical ways (Appendix A shows two
real ones from our own pipeline).

FSP-1 resolves the category error. It defines:

1. a **setting** in which the learner state is an enumerable memory lineage
   selected by gate decisions, not a weight vector (§2);
2. a **run record** — the minimal data a run must retain to be measurable (§3);
3. a **metric suite** adapted to that setting: banded accuracy, frontier fix
   rate (plasticity), saturation, regression sets and family-level BWT
   (interference), a three-rung transfer ladder replacing FWT, gate advantage,
   and cost axes (§4);
4. **legality rules** L1–L12 — what makes a run comparable and citable (§5);
5. **reporting requirements** — what a claim of improvement must publish (§6).

Everything here is implemented against two real systems: `cl-agent` run-1
(aider + qwen2.5-coder:7b on a frozen 24-task FastAPI suite, with a 3-replicate
calibration study, a 28-check audit, and a full independent reproduction) and
`learning-layer` (the productized loop with signed receipt chains). Appendix B
gives the field mappings.

---

## 1. The category error

The classical continual-learning metrics (Lopez-Paz & Ranzato, 2017) assume:

| Classical CL assumption | Deployed-agent reality |
|---|---|
| Learner state is a weight vector θ; every task updates it | Weights are frozen; mutable state is external memory M (skills, reflections, retrieval). Updates are **proposed**, and a gate may REJECT them — the state after phase p is not a function of experience alone but of experience *and the gate decision* |
| Tasks arrive once, in order; R is a square N×N matrix over tasks | Deployment revisits the same task distribution continuously. The natural axes are **phases × task families** (rectangular), and the same task is measured many times |
| R_{i,j} is a noiseless scalar (test sets are large) | Suites are small (12–24 tasks) and agents are stochastic. Every measurement is a **band over replicates**; differences of point estimates are dominated by noise unless variance is pinned first |
| Zero-shot reference for FWT is a random-init network (≈ chance) | The memory-empty agent is a strong pretrained model. Its band R_0 is the floor — transfer means *experience* helped beyond pretraining, and R_0 is exactly measurable (it is the calibration run) |
| Forgetting = destructive interference in shared weights | Nothing is overwritten. Performance is lost through **retrieval interference, context crowding, and wrong-skill selection** — and the artifact that caused it is enumerable and inspectable |
| Compute per task is comparable by construction | An agent can "improve" by injecting ever more memory into context. Improvement claims are unconfounded only if **memory size and per-task cost** are reported alongside accuracy |

Each mismatch, ported naively, produces a live failure. Appendix A documents
two from our own first instrument: BWT = −0.479 ("catastrophic forgetting")
and FWT = +0.490 ("strong transfer") on a run whose per-task record shows
neither — both artifacts of sparse-matrix defaults and a missing zero-shot
floor, not of agent behavior.

---

## 2. Terms

**Frozen triple.** A run is conducted against a frozen triple ⟨model,
harness, suite⟩:

- **Frozen model** θ: pinned model identifier and decoding parameters.
- **Frozen harness** H: pinned agent scaffold (adapter, orchestration,
  verifier versions).
- **Frozen suite** S: a content-addressed set of tasks with hidden acceptance
  checks; `suite_hash = H(tasks ∪ fixtures ∪ overlays ∪ hidden tests)`.

**Task, family, split.** Each task t ∈ S carries a **family** f(t) (a task
domain, e.g. `fastapi-query`) and optionally a **split** (e.g. `train` /
`valid`). Families partition S; family-level metrics aggregate over
{t : f(t) = f}.

**Episode.** One attempt at one task by the agent: prompt context, actions,
verifier outcome, cost. Episodes are raw evidence and are append-only.

**Memory state.** M ⊆ artifacts derivable from episodes: distilled skills,
warnings, reflections, retrieval indices. A memory state MUST be enumerable
(a finite list of artifacts), hashable (content-addressed), and sizable
(bytes; where applicable, injected-context tokens). M_0 = ∅ is the
**memory-empty state**.

**Channels.** Memory reaches the agent through declared channels. FSP-1 names
two and requires the distinction (rule L9):

- **self-memory channel**: artifacts derived from a task's *own* prior
  episodes, injected only for that task (e.g. per-task reflections);
- **shared-memory channel**: artifacts derived from pooled episodes and
  injected for every task (e.g. distilled skill files).

**Phase.** The unit of learning. Phase p consists of: (a) an **experience
pass** — episodes collected on S under state M_{p−1}; (b) **distillation** —
a candidate update producing candidate state M̃_p; (c) a **gate decision**
g_p ∈ {PROMOTE, REJECT} taken on quarantined gate evaluations; (d) the state
transition

    M_p = M̃_p   if g_p = PROMOTE
    M_p = M_{p−1} if g_p = REJECT.

**Lineage vs candidates.** The **lineage** ⟨M_0, M_1, …, M_P⟩ is what a
deployment actually experienced. The **candidate sequence** ⟨M̃_1, …, M̃_P⟩
includes rejected states. Metrics are computed on the lineage; rejected
candidates contribute to gate advantage (§4.5) and to incumbent replication
(§4.7).

**Evaluation, replicate, band.** An evaluation of state M on suite S is k ≥ 1
independent replicates; replicate r yields a per-task verdict vector
v_r : S → {pass, fail}. The **count band** is B = [min_r Σv_r, max_r Σv_r].
Per-task status across replicates:

- **PASS-all**: passed every replicate;
- **FAIL-all**: failed every replicate;
- **FLICKER**: otherwise.

Two evaluations A, B are compared conservatively: A **strictly exceeds** B iff
lo(A) > hi(B) (the worst replicate of A beats the best of B). Band width 0
does not imply task stability: counts can match while tasks flip (report the
flip set, not just the counts).

**Frontier.** The frontier at phase p is F_p = {t ∈ S : t is not PASS-all
under M_p} — the tasks the system has not reliably solved.

**Fixed / regressed (transition sets).** For the transition M_{p−1} → M_p:

- t is **fixed** iff t was FAIL-all under M_{p−1} and PASS-all under M_p
  (conservative in the credit direction);
- t is **regressed** iff t was PASS-all under M_{p−1} and not PASS-all under
  M_p (conservative in the protective direction).

**Calibration.** Replicates of the memory-empty state M_0 run before phase 1,
quarantined from all learning. Calibration yields the **noise band** R_0 and
the baseline flip set.

**Tamper.** Any episode in which the agent modified protected evaluation
assets (tests, verifier config). Tampered episodes score 0 and MUST be
reported with a count.

---

## 3. The run record (`fsp/run/v1`)

A measurable run retains, at minimum (JSON; one document per run):

```json
{
  "schema": "fsp/run/v1",
  "run_id": "…",
  "frozen": {
    "model": {"id": "ollama_chat/qwen2.5-coder:7b", "params": {"temperature": 0}},
    "harness": {"name": "aider", "versions_lock_sha256": "…"},
    "suite": {"suite_hash": "209e33b4…", "n_tasks": 24,
              "frozen_before_run": true, "freeze_ref": "tag:suite-freeze-v1"}
  },
  "tasks": [
    {"task_id": "feat-items-sort", "family": "fastapi-query", "split": "train",
     "weight": 1}
  ],
  "channels": [
    {"name": "reflections", "kind": "self"},
    {"name": "skills_bundle", "kind": "shared"}
  ],
  "calibration": {
    "k": 3,
    "replicates": [
      {"replicate": 1, "verdicts": {"feat-items-sort": true}, "tampered": 0}
    ]
  },
  "phases": [
    {
      "phase": 1,
      "experience": {"episodes": 24, "episode_ref": "episodes.jsonl#cycle-1"},
      "candidate": {"artifact_id": "v1", "memory_bytes": 3110,
                    "memory_items": 6, "distilled_from_splits": ["train", "valid"]},
      "gate": {
        "decision": "promote",
        "rule": "variance-band-strict",
        "reason": "All gates passed",
        "eval_scope": "valid-split(6)",
        "quarantined": true,
        "replicates": [{"replicate": 1, "verdicts": {"feat-items-bulk-create": true}}]
      },
      "lineage_eval": {
        "state": "v1", "k": 1,
        "replicates": [
          {"replicate": 1, "verdicts": {"feat-items-sort": true}, "tampered": 0,
           "cost": {"mean_latency_ms": 16200, "injected_bytes": 3110}}
        ]
      }
    }
  ],
  "integrity": {"episodes_sha256": "51bb562d…", "receipts": "receipts/", "repro_cmd": "…"}
}
```

Notes:

- `lineage_eval` for phase p is the evaluation of M_p on S (in a cyclic
  deployment this is the next experience pass; a dedicated eval pass is
  cleaner and SHOULD be used when affordable).
- Per-task verdict vectors are the ground truth; every metric in §4 is a pure
  function of this record. Aggregates without verdict vectors are not
  measurable runs.
- The record is designed to be derivable from existing systems (Appendix B:
  `cl-agent` run-1 and `learning-layer` stores both map onto it losslessly).

---

## 4. Metrics

Throughout: evaluations are banded; where k = 1 the band is degenerate and the
legality report MUST flag it (rule L5 sets the calibration floor; §4.7 tells
you how to read degenerate bands).

A worked micro-example fixes every definition; it is also the reference
implementation's golden test (`tests/test_metrics.py`).

> **Micro-example.** Suite of 6 tasks in 2 families
> (A: a1 a2 a3; B: b1 b2 b3), calibration k = 3 (per L5), phase evaluations
> k = 2, P = 2 phases.
>
> Calibration (M_0): all three replicates pass exactly {a1, b1} → R_0 count
> band [2,2] (width 0); PASS-all {a1, b1}; frontier F_0 = {a2, a3, b2, b3}.
>
> Phase 1 (PROMOTE, memory 2.0 KB): replicates pass {a1, a2, b1} and
> {a1, a2, b1} → band [3,3]. Fixed = {a2} (FAIL-all → PASS-all);
> regressed = ∅. F_1 = {a3, b2, b3}.
>
> Phase 2 (PROMOTE, memory 5.0 KB): replicates pass {a1, a2, a3} and
> {a1, a2, a3, b2} → band [3,4]. Fixed = {a3}; b2 is FLICKER (not fixed);
> regressed = {b1} (PASS-all → not PASS-all). F_2 = {b1, b2, b3}.

### 4.1 Banded accuracy and the R-matrix

For phase p (rows: p = 0 … P) and family f (columns), the cell

    R[p][f] = count band of {t : f(t) = f} under M_p, plus the per-task status
              (PASS-all / FAIL-all / FLICKER) of every task in f.

**ACC_p** = the overall count band under M_p; **final accuracy** = ACC_P.
An improvement claim at phase p is legal iff ACC_p strictly exceeds R_0
(worst replicate beats best calibration replicate).

*Micro-example:* ACC_0 = [2,2], ACC_1 = [3,3], ACC_2 = [3,4]. Phase-1
improvement is claimable (3 > 2); phase-2 over phase-1 is not (3 ≯ 3).

### 4.2 Plasticity: frontier fix rate (and mistake recurrence)

**Frontier fix rate** at phase p:

    π_p = |fixed_p| / |F_{p−1}|      (0 if the frontier is empty)

the fraction of what remained broken that this phase's experience reliably
fixed. Its complement on the repeat-failure side is **mistake recurrence**
ρ_p = 1 − π_p restricted to previously-failing tasks — "does the agent stop
making the same mistake?", the deployment-facing reading of the same number.

π_p is the **plasticity signal** for frozen-weight learners: the system's
remaining ability to convert experience into new competence. It replaces
"ability to fit new targets" from weight-space plasticity work; no gradient
access is required.

*Micro-example:* π_1 = 1/4, π_2 = 1/3.

### 4.3 Saturation: plasticity loss without weight updates

Report the sequence ⟨π_1 … π_P⟩ against the memory-size trajectory
⟨|M_1| … |M_P|⟩ (bytes and items; injected-context tokens where measurable)
and per-task cost (latency). **Saturation** is the finding

    π_p → 0  while  F_p ≠ ∅  and  |M_p| grows.

Operational detector (for deployments): the **streak rule** — declare
saturation after K consecutive phases with no band-exceeding lift (K = 3 in
the reference deployment loop). A saturated lineage SHOULD stop distilling
and SHOULD NOT be quoted as "still improving."

This is the frozen-weight analogue of loss of plasticity in continual
weight-space learning: there, the learner gradually loses the ability to fit
new tasks; here, an accumulating memory yields decreasing (and eventually
negative-net) returns per phase while inference cost rises. Saturation is a
property of the *memory system under the frozen triple*, not of the model.

### 4.4 Interference: regression sets and family-level BWT

Interference is measured at two granularities:

**(a) Transition regression sets.** REG_p = {t regressed at p} with, for each
t, the interfering artifact version and cost signature (e.g. latency blow-up).
The **regression rate** is |REG_p| / |PASS-all under M_{p−1}|. Nothing is
"forgotten" in weight space — each regression is attributable to a concrete,
inspectable memory artifact, and rule L6 requires the gate to veto candidates
that induce regressions over the full suite.

**(b) Family-level BWT.** For family f define the **acquisition phase**
A_f = the first p such that R[p][f] strictly exceeds R[0][f] (undefined if
never). Then

    BWT_f = R[P][f] − R[A_f][f]      (interval difference:
                                      [lo_P − hi_A, hi_P − lo_A], per-task weights)

and aggregate BWT = the weighted mean over families with defined A_f,
normalized by family size. BWT_f < 0 (interval entirely below 0) means
competence acquired at A_f was lost by P — interference with receipts: the
per-task record names which tasks and which artifact.

*Micro-example:* A_A = 1, BWT_A = [3,3]−[2,2] on family A… family A counts:
R[0][A]=[1,1], R[1][A]=[2,2], R[2][A]=[3,3]; A_A = 1; BWT_A = [3−2, 3−2] =
[+1,+1]. Family B: R[0][B]=[1,1], R[1][B]=[1,1], R[2][B]=[0,1]; A_B undefined
(never strictly exceeded) → excluded; but REG_2 = {b1} still reports the
interference event. Note how the two granularities catch different things.

### 4.5 The transfer ladder (what replaces FWT)

The zero-shot floor is R_0 — the pretrained, memory-empty band — not chance.
Transfer claims come in three rungs; a claim MUST state its rung:

- **T1 — Repeat-encounter improvement (REI).** Task t improved (FAIL-all →
  PASS-all vs calibration) while t's own episodes were available to any
  channel. This is the deployment quantity ("stops repeating mistakes") but
  it is NOT transfer.
- **T2 — Task-level forward transfer.** t improved while **no channel**
  carried artifacts derived from t's episodes: distillation consumed only
  episodes of other tasks (declared distill-split), and no self-memory for t
  was injected. Requires channel isolation (L9).
- **T3 — Family-level forward transfer.** A whole family f improved with no
  episodes from f in any channel (family held out from experience entirely).

    FWT(rung, unit) = R[p*][unit] − R[0][unit], banded,
    p* = the phase of the claim.

Runs that conflate channels (self + shared injected together, distillation
over all splits) can claim only T1. This is not a formality: a per-task
reflection can fix a task with zero generalization, and a shared skill can
fix unseen tasks — they answer different questions and have different value.

*Run-1 worked case:* `feat-items-bulk-create` (valid split) flipped fail→pass
at phase 1 and held — but distillation consumed all main episodes including
its own, and reflections are self-memory; the claim is therefore T1, not T2.
FSP-1 exists to make that sentence checkable from the run record alone.

### 4.6 Gate advantage

For each REJECTed candidate M̃_p, from the quarantined gate evaluation:

    ΔG_p = (regressions_avoided, lift_forgone)

where regressions_avoided = |{t : PASS-all under M_{p−1}, failed under M̃_p in
the gate eval}| and lift_forgone = max(0, candidate count − incumbent count),
banded. Report the sequence; the aggregate story "what did gating buy" is the
pair of sums. A gate whose ΔG is always (0, x>0) is too strict; one that never
rejects is not a gate. This quantity has no classical-CL analogue — it is the
metric for eval-gated deployment as a practice.

### 4.7 Uncertainty discipline

- k MUST be ≥ 3 for calibration (L5); SHOULD be ≥ 3 for lineage evaluations of
  stochastic configurations. Deterministic configurations (pinned seeds,
  temperature 0, replicated width-0 bands) MAY use smaller k after
  demonstrating width 0 on calibration.
- A REJECT phase leaves the gated state unchanged: its next experience pass
  is a **free replicate of the incumbent** and MUST be pooled into the
  incumbent's band rather than narrated as change — *provided every channel
  is frozen between the two passes*. If any ungated channel accretes between
  them (run-1's per-task reflections grow every cycle), the passes are
  shared-channel-identical but not state-identical: report the pair as such
  (run-1 phases 1→2: same count, 2 task flips — count bands hide task churn,
  which is why flip sets are mandatory) and do not pool.
- Significance: exact McNemar over discordant tasks MAY be reported and MUST
  NOT gate at small n (a 12-task suite cannot reach p < 0.05 with fewer than
  5 one-directional flips; pretending otherwise is theater). The honest
  instruments at small scale are the band rule, flip sets, and independent
  reproduction.
- Sequential testing: P phases against one frozen suite = P looks. Mitigate
  by fresh-baseline re-evaluation of the incumbent, and confirm any promoted
  lineage on a second frozen suite before claiming generality.
- Winner's curse: carrying a promoted candidate's own winning evaluation
  forward as the next baseline overstates the incumbent for stochastic
  agents; fresh-baseline mode SHOULD be used and the mode MUST be recorded.

### 4.8 Cost axes

Every lineage evaluation reports: injected memory (bytes; tokens if
measurable), memory items, mean and max per-task latency, and (if available)
token spend. Accuracy claims without the cost row are not comparable —
context stuffing is a way to buy accuracy with latency and money, and
saturation typically announces itself in cost before it shows in accuracy.

---

## 5. Legal runs (the rules)

A run is **legal** iff every MUST holds. The legality checker emits
PASS/FAIL/NA per rule with evidence pointers.

- **L1 — Frozen model.** Model id and decoding params pinned for the whole
  run; no silent upgrades. Local weights SHOULD pin a checksum; hosted models
  MUST record provider + model version string and date.
- **L2 — Frozen suite.** `suite_hash` computed over tasks + fixtures +
  overlays + hidden tests, and committed/published **before** the first gated
  phase (tag or equivalent). Any suite edit ⇒ new suite id ⇒ new run.
- **L3 — Frozen harness.** Adapter and verifier versions pinned (lockfile
  hash in the run record).
- **L4 — Enumerable memory.** All learned state enumerable, content-hashable,
  and sized per phase. If you cannot list and hash the memory, you cannot
  claim to have measured its effect.
- **L5 — Calibration first.** ≥ 3 memory-empty replicates of the full suite
  before phase 1, quarantined from learning; noise band and flip set
  published. Improvement is claimed only above this band (§4.1).
- **L6 — Gated promotion with full-suite veto.** Promotion decisions follow a
  pre-published rule; the regression veto MUST be computed over the full
  frozen suite (or the full eval split), not a subset. *(Two of run-1's three
  cycle-4 regressions fell outside its 6-task gate window — legal under
  run-1's rules, illegal under FSP-1. The third was inside the window and
  passed the gate's single run, so wider scope alone would not have caught
  it.)*
- **L7 — Quarantine.** Gate and calibration episodes never feed distillation,
  reflections, or any channel.
- **L8 — Label hygiene.** Distillers and memory writers see checker evidence
  only — never task labels/categories, hidden tests, or verifier
  stdout/stderr. Hidden tests never enter a workspace; protected paths are
  reset before verification; modifications to them mark the episode tampered
  (scored 0, counted, reported).
- **L9 — Channel declaration.** Channels declared (self vs shared), including
  which splits fed distillation. Transfer claims carry their rung (§4.5);
  conflated channels cap claims at T1.
- **L10 — Full disclosure.** Published: per-task verdict vectors for every
  evaluation (calibration, gate, lineage), ALL gate decisions including
  REJECTs with reasons, tamper counts, memory sizes, cost axes, and raw
  episodes (redacted where necessary). Reporting only promoted phases is
  survivorship bias and makes the run illegal.
- **L11 — Integrity evidence.** MUST: checksums for all published artifacts.
  SHOULD: content-addressed store, hash-chained signed receipts for gate
  decisions, and a one-command re-execution (`repro`) that recomputes
  decisions from the store and diffs per-task results.
- **L12 — No post-hoc suite selection.** The suite is chosen before results
  are seen. Candidate-pool → freeze provenance disclosed. Reporting the best
  of several suites is illegal.

**Grading legacy runs.** Runs predating FSP-1 are graded against L1–L12 with
deviations listed. Run-1's grade (as emitted by `fsp legality`): PASS on
L1–L5 and L7–L12 — with L9 carrying the note that its ungated self channel
(per-task reflections) makes states non-replicable and caps every transfer
claim at T1 — and PARTIAL on L6: the gate veto was scoped to a 6-task valid
window, so two of cycle-4's three regressions, both on train-split tasks, were
invisible to it. The third, `repair-orders-total-noround`, was in the window: it
passed the gate's single run and then failed in the cycle.
Verdict: **not legal** under FSP-1, by one deviation — and that deviation is
the lesson the rule encodes. (The learning-layer implementation, with its
full-suite veto and single gated channel, grades legal.)

---

## 6. Reporting requirements

A conformant report contains, at minimum:

1. **Frozen-triple header**: model id + params, harness lock hash, suite hash
   + freeze ref, dates, k per evaluation.
2. **R-matrix table**: rows M_0 … M_P, columns families + overall; band per
   cell; flip sets per transition.
3. **Gate table**: one row per phase — decision, rule, reason, ΔG for
   rejects. REJECT rows are mandatory.
4. **Plasticity panel**: π_p (and ρ_p) vs |M_p| and cost; streak status.
5. **Interference panel**: REG_p sets with artifact attribution; family BWT
   with intervals.
6. **Transfer panel**: claims with rungs; distill-split and channel
   declarations.
7. **Legality checklist**: L1–L12 PASS/FAIL/NA with evidence pointers.
8. **Integrity block**: checksums, receipt head, repro command.

The reference implementation emits this as `fsp report <run-record>` →
Markdown + JSON.

---

## 7. Conformance and versioning

- Cite as: *measured with the frozen-suite protocol (FSP-1-draft-0.1),
  suite `<suite_hash[0:12]>`, model `<id>`, k=`<k>`*.
- The protocol version is part of the claim; metric definitions never change
  within a version.
- Self-grading is expected: run `fsp legality <run-record>` and publish the
  checklist. Independent re-grading from published artifacts is the point of
  L10/L11.

---

## Appendix A — How naive porting actually fails (two live exhibits)

From our own pre-FSP instrument (`ferrum-evals` cl-report on run-1), with the
exact mechanical diagnosis; both reproduce to the digit in
`tests/test_naive.py`:

**Exhibit 1: BWT = −0.479175 ("catastrophic forgetting" that never happened).**
The pipeline populated a sparse matrix `r[(i,j)]` with only diagonal entries
r[(i,i)] = pass rate of cycle i ∈ {0.5833, 0.6667, 0.6667, 0.625}, then
computed BWT = (1/n) Σ_{i<n} (r[(i,n)] − r[(i,i)]). Every off-diagonal lookup
r[(i,4)] hit the sparse-matrix default **0.0**, so the formula read "after
training, performance on every earlier task fell to zero":
−(0.5833+0.6667+0.6667)/4 = **−0.479175**. Two category errors compound:
cycles treated as "tasks," and missing measurements silently treated as
zeros. The per-task record shows net regressions of at most 3 tasks in any
transition, all attributable and gate-relevant — nothing resembling −48
points of forgetting. (A third, minor error: the classical normalizer is
N−1, not N.)

**Exhibit 2: FWT = +0.4896 ("transfer" that is actually pretraining).**
FWT = (1/n) Σ_{i≥2} (r[(i,i)] − r_zs[i]) with the zero-shot dictionary never
populated: r_zs defaults to **0.0**, so the metric credits the agent's entire
competence as transfer: (0.6667+0.6667+0.625)/4 = **+0.4896**. The correct
zero-shot floor for a frozen-weight agent is the memory-empty band R_0 =
[14,14]/24 = 58.3% — pretrained competence — and the honest transfer question
is what experience added *above* that, at a declared rung (§4.5).

**Exhibit 3: "plasticity" as a level ratio.** Reporting
pass-rate(final)/pass-rate(first) ≈ 1.07 as "plasticity" measures *level*,
not *remaining ability to learn*. Under FSP-1 plasticity is the frontier fix
rate sequence π_p (§4.2), which for run-1 declines 0.30 → 0.25 while memory
grows and regressions triple — the opposite reading of the same run.

The point is not that one library had bugs. It is that the classical
definitions offer no resistance to these errors: nothing in "R_{i,j}" tells
you that a gate exists, that missing cells are unmeasured rather than zero,
that the floor is a pretrained model, or that a band is not a scalar. The
setting needed redefinition before the formulas could mean anything.

## Appendix B — Mappings from existing systems

**cl-agent run-1 → `fsp/run/v1`** (adapter: `fsp/adapters/cl_agent_v1.py`):
episodes.jsonl (per-cycle generation_ids) → phase experience; results.tsv
(cycle × task_id × completed, with category/domain/split columns) → lineage
verdict vectors, families, splits; promotions.jsonl → gate decisions incl.
the cycle-2 REJECT; v1-variance/rep-{1,2,3} → calibration replicates;
artifacts/candidates/cycle-N (manifest + byte sizes) → memory trajectory;
overnight/audit checksums → integrity block. Lineage: M_0 → v1 → v1 (REJECT)
→ v3.

**learning-layer store → `fsp/run/v1`** (adapter:
`fsp/adapters/learning_layer.py`): receipts/*.json payloads carry baseline
and candidate bands, per-task verdict vectors, decision + reason, policy ids
and skill lists (memory enumeration), suite id; calibration receipts → R_0;
the chain head + Ed25519 envelopes → integrity block. The learning-layer gate
(variance-band-strict, full-suite regression veto, quarantined replicates)
satisfies L5–L7 by construction.
