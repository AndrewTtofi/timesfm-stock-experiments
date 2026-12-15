#!/usr/bin/env python3
"""Post structured, plain-English code updates & bug-fix reports to Discord (#code-updates / #bug-reports).

Designed for open-source maintainers & automated release workflows:
  docker exec -e PYTHONPATH=/workspace timesfm-stock-ui python scripts/post_release_update.py \
      --kind code --title "Alpaca Risk Guards & Signal Hygiene" \
      --summary "Wired live Alpaca drawdown guards and removed negative-forecast buys." \
      --item "Autopilot|Alpaca circuit-breakers|Monitors live Alpaca daily loss & drawdown"
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from src.trading.alerts import send_bug_fix_update, send_code_update


def _detect_git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Post plain-English code updates or bug-fix reports to Discord.")
    parser.add_argument("--kind", choices=("code", "bugs"), required=True, help="Target update type: 'code' (#code-updates) or 'bugs' (#bug-reports).")
    parser.add_argument("--title", required=True, help="Short release or bug-fix headline.")
    parser.add_argument("--summary", required=True, help="1-2 sentence plain-English overview.")
    parser.add_argument(
        "--item",
        action="append",
        default=[],
        help=(
            "Table row separated by '|'. "
            "For --kind code: 'Area|Update|Plain-English Impact'. "
            "For --kind bugs: 'Priority|Area|What Was Broken|Fix Applied'."
        ),
    )
    parser.add_argument("--from-json", type=str, default="", help="Optional JSON file containing list of row arrays.")
    parser.add_argument("--version", type=str, default="", help="Optional release tag (e.g. v0.4.0).")
    parser.add_argument("--commit", type=str, default="", help="Optional git commit SHA (auto-detected if omitted).")
    parser.add_argument("--tests-note", type=str, default="", help="Optional test verification note (e.g. '60/60 pytest passed').")
    args = parser.parse_args()

    rows: list[list[str]] = []
    if args.from_json:
        raw = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        if isinstance(raw, list):
            rows.extend([[str(c) for c in r] for r in raw if isinstance(r, list)])
    for entry in args.item:
        parts = [p.strip() for p in entry.split("|")]
        rows.append(parts)

    sha = args.commit.strip() or _detect_git_sha()
    if args.kind == "code":
        changes = [(r[0], r[1], r[2]) for r in rows if len(r) >= 3]
        if not changes:
            raise SystemExit("Provide at least one --item 'Area|Update|Impact' row.")
        res = send_code_update(
            title=args.title,
            summary=args.summary,
            changes=changes,
            version=args.version,
            commit_sha=sha,
            tests_note=args.tests_note,
        )
    else:
        fixes = [(r[0], r[1], r[2], r[3]) for r in rows if len(r) >= 4]
        if not fixes:
            raise SystemExit("Provide at least one --item 'Priority|Area|Broken|Fix' row.")
        res = send_bug_fix_update(
            title=args.title,
            summary=args.summary,
            fixes=fixes,
            commit_sha=sha,
            tests_note=args.tests_note,
        )
    print(" -> ".join(res))


if __name__ == "__main__":
    main()
