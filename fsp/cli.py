"""fsp CLI: ingest | report | legality."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import PROTOCOL, __version__
from .legality import check_legality
from .metrics import compute_metrics
from .records import load_record, validate_record
from .report import render_json, render_markdown


def cmd_ingest(args) -> int:
    from .adapters import INGESTERS
    ingest = INGESTERS[args.system]
    kwargs = {}
    if args.system == "cl-agent-v1" and args.experiment:
        kwargs["experiment"] = args.experiment
    if args.system == "learning-layer" and args.run:
        kwargs["run_id"] = args.run
    record = ingest(args.path, **kwargs)
    validate_record(record)
    out = Path(args.out) if args.out else Path(f"{record['run_id']}.fsp.json")
    out.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out} (run {record['run_id']}, {len(record['tasks'])} tasks, "
          f"{len(record['phases'])} phases)")
    return 0


def cmd_report(args) -> int:
    record = load_record(args.record)
    m = compute_metrics(record, streak_k=args.streak_k)
    md = render_markdown(record, m)
    if args.out:
        Path(args.out).write_text(md + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(md)
    if args.json:
        Path(args.json).write_text(
            json.dumps(render_json(record, m), indent=1, sort_keys=True) + "\n",
            encoding="utf-8")
        print(f"wrote {args.json}", file=sys.stderr)
    return 0


def cmd_legality(args) -> int:
    record = load_record(args.record)
    legal, results = check_legality(record)
    width = max(len(r.title) for r in results)
    for r in results:
        print(f"{r.rule:<4} {r.title:<{width}}  {r.status:<8} {r.evidence}")
    print(f"\n{'LEGAL' if legal else 'NOT LEGAL'} under {PROTOCOL}")
    return 0 if legal else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fsp",
                                 description=f"frozen-suite protocol tools ({PROTOCOL})")
    ap.add_argument("--version", action="version", version=f"fsp {__version__} ({PROTOCOL})")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="build a run record from a real system")
    p.add_argument("system", choices=["cl-agent-v1", "learning-layer"])
    p.add_argument("path", help="repo root (cl-agent) or store dir (learning-layer)")
    p.add_argument("--experiment", default="v1", help="cl-agent experiment dir name")
    p.add_argument("--run", default=None, help="learning-layer run id (default: latest)")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("report", help="emit the conformant report (SPEC §6)")
    p.add_argument("record")
    p.add_argument("--out", default=None, help="write markdown here instead of stdout")
    p.add_argument("--json", default=None, help="also write the JSON report here")
    p.add_argument("--streak-k", type=int, default=3)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("legality", help="grade a run against L1-L12")
    p.add_argument("record")
    p.set_defaults(func=cmd_legality)

    args = ap.parse_args(argv)
    return args.func(args)
