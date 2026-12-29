# the-measurement-standard

**The frozen-suite protocol (FSP-1): how to measure whether a deployed,
frozen-weight agent improved.**

Deployed agents don't update weights — they accumulate memory: skills,
reflections, episode stores. Teams promote those memory updates through eval
gates. This repository defines the measurement standard for that setting:

- **[SPEC.md](SPEC.md)** — the frozen-suite protocol, FSP-1 (draft 0.1):
  setting, run record, adapted metrics (banded accuracy, frontier fix rate,
  saturation, regression sets / family BWT, the transfer ladder, gate
  advantage), legality rules L1–L12, reporting requirements.
- **`fsp/`** — the reference implementation. Stdlib-only Python. Computes
  every metric in the spec from a run record; grades runs against L1–L12;
  ships adapters for real systems (`cl-agent` run-1, `learning-layer`
  stores).
- **`analysis/`** — the protocol executed on real data: run-1
  (aider + qwen2.5-coder:7b, frozen 24-task FastAPI suite, 3-replicate
  calibration, full independent reproduction) and its generated report.

## 60 seconds

```bash
# grade a run and emit the conformant report (Markdown + JSON)
python3 -m fsp report analysis/run1.fsp.json

# just the legality checklist
python3 -m fsp legality analysis/run1.fsp.json

# rebuild the run record from raw run-1 artifacts
python3 -m fsp ingest cl-agent-v1 /path/to/cl-agent-github --out analysis/run1.fsp.json

# tests (goldens hand-computed in the spec's micro-example)
python3 -m unittest discover -s tests -t .
```

## The claim this standard exists to license

> *measured with the frozen-suite protocol (FSP-1-draft-0.1), suite
> `209e33b487e3`, model `ollama_chat/qwen2.5-coder:7b`, k=3*

If a run can print that line and pass `fsp legality`, its improvement numbers
are comparable to anyone else's. If it can't, they aren't. That's the whole
product.

## Why these metrics (the category error, in one breath)

Classical BWT/FWT/plasticity assume a weight-updating learner on a task
sequence, noiseless test sets, and a random-init zero-shot floor. Deployed
agents violate all of it: state is a gate-selected memory lineage, suites are
small and stochastic (bands, not scalars), and the memory-empty agent is a
strong pretrained model. Ported naively, the classical formulas mint numbers
like BWT −0.479 / FWT +0.490 on runs whose per-task records show neither —
see SPEC.md Appendix A for the mechanical diagnosis (both reproduce, to the
digit, in `tests/test_naive.py`). FSP-1 redefines the setting first, then the
metrics.

## Status

- Spec: FSP-1 draft 0.1 (2026-07-11) — stable enough to implement against;
  breaking changes bump the draft number.
- Reference implementation: working; run-1 ingested end-to-end.
- How this could fail: if no outside team uses the protocol within 6 months of
  publication, it isn't becoming a standard, and I'll stop presenting it as one.

Related repositories: [learning-layer](https://github.com/dattgoswami/learning-layer)
(an improvement loop this can measure) and
[cl-agent](https://github.com/dattgoswami/cl-agent) (run-1, the first dataset).
`ferrum-evals`, named in the spec, is the earlier private tool whose metrics
this replaces.

## License

[MIT](LICENSE)
