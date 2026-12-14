#!/usr/bin/env python3
"""Quick CLI health & captured-bug inspector for Sentinel AI (runs inside Docker or locally).

Usage:
  docker exec -e PYTHONPATH=/workspace timesfm-stock-ui python scripts/check_bugs.py
  docker exec -e PYTHONPATH=/workspace timesfm-stock-ui python scripts/check_bugs.py --all
  docker exec -e PYTHONPATH=/workspace timesfm-stock-ui python scripts/check_bugs.py --resolve 3 --note "Fixed in commit xyz"
"""

from __future__ import annotations

import argparse

from src.trading.incident_tracker import IncidentTracker, format_incident_report_for_ai


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or resolve captured Sentinel AI runtime bugs.")
    parser.add_argument("--all", action="store_true", help="Show resolved incidents as well as open ones.")
    parser.add_argument("--limit", type=int, default=25, help="Maximum incidents to display.")
    parser.add_argument("--resolve", type=int, default=None, help="Mark a specific incident ID as RESOLVED.")
    parser.add_argument("--resolve-all", action="store_true", help="Mark all OPEN incidents as RESOLVED.")
    parser.add_argument("--note", type=str, default="Resolved via CLI", help="Resolution note.")
    args = parser.parse_args()

    tracker = IncidentTracker()

    if args.resolve is not None:
        ok = tracker.resolve_incident(args.resolve, note=args.note)
        print(f"Incident #INC-{args.resolve}: {'RESOLVED' if ok else 'not found or already resolved'}.")
        return

    if args.resolve_all:
        n = tracker.resolve_all_open(note=args.note)
        print(f"Marked {n} open incident(s) as RESOLVED.")
        return

    health = tracker.get_health_summary(hours=24)
    print(f"=== Sentinel AI System Health: {health['status']} ===")
    print(f"{health['summary_plain']}\n")

    df = tracker.list_incidents(status=None if args.all else "OPEN", limit=args.limit)
    if df.empty:
        print("No matching incidents recorded.")
        return

    for _, row in df.iterrows():
        print(format_incident_report_for_ai(row.to_dict()))
        print()


if __name__ == "__main__":
    main()
