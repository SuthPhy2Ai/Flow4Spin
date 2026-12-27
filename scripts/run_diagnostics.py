#!/usr/bin/env python3
"""Run Flow4Spin diagnostic verification suite.

Default `--test false` skips all diagnostic checks cleanly.
Pass `--test on` (or set `FLOW4SPIN_TEST=on`) to execute all physics,
numerical, provenance, and read-only enforcement verification checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from flow4spin.diagnostics import is_test_mode, run_all_diagnostics, set_test_mode  # noqa: E402
from flow4spin.provenance import ProvenanceWriteViolationError, install_readonly_guard  # noqa: E402

# Diagnostics is strictly read-only on all protected data & code zones
install_readonly_guard(__file__, repo_root=REPO_ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(description="Flow4Spin diagnostic suite (controlled by --test on|false)")
    parser.add_argument(
        "--test",
        type=str,
        default="false",
        help="Diagnostic switch: 'on' to run all checks, 'false' (default) to skip.",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path OUTSIDE protected data/code zones to save diagnostic JSON report.",
    )
    args = parser.parse_args()

    set_test_mode(args.test)
    report = run_all_diagnostics(REPO_ROOT)

    print(f"[Flow4Spin Diagnostics] test={report['test_mode']} | repo={report['repo_root']}")
    for r in report["results"]:
        status = "SKIP" if r["skipped"] else ("PASS" if r["passed"] else "FAIL")
        print(f"  [{status:4s}] {r['issue_id']:8s} ({r['severity']:8s}) {r['title']}")
        if not r["passed"] and not r["skipped"]:
            for ev in r["evidence"]:
                print(f"         -> {ev}")

    s = report["summary"]
    print(f"Summary: total={s['total']} passed={s['passed']} failed={s['failed']} skipped={s['skipped']}")

    if args.json_out:
        out_p = Path(args.json_out).resolve()
        # Audit hook enforces read-only protection on protected data & code zones automatically
        try:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        except ProvenanceWriteViolationError as exc:
            print(f"[ERROR] --json-out refused by RW-GUARD: {exc}", file=sys.stderr)
            return 2
        print(f"Saved diagnostic report to {out_p}")

    if not is_test_mode():
        return 0
    return 0 if s["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
