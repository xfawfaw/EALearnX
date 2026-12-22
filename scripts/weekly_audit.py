"""Weekly performance & health audit CLI for EA-LearningX."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from python.src.weekly_audit import (  # noqa: E402
    TradeSummary,
    default_audit_window,
    default_ea_state_path,
    format_weekly_audit_html,
    generate_weekly_report,
    summarize_trades,
)

__all__ = [
    "TradeSummary",
    "default_audit_window",
    "default_ea_state_path",
    "format_weekly_audit_html",
    "generate_weekly_report",
    "summarize_trades",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EA-LearningX weekly performance audit.")
    default_start, default_end = default_audit_window()
    parser.add_argument("--start", default=default_start.isoformat(), help="Start date YYYY-MM-DD (UTC, inclusive)")
    parser.add_argument("--end", default=default_end.isoformat(), help="End date YYYY-MM-DD (UTC, inclusive)")
    parser.add_argument("--db", type=Path, default=Path("data/journal.db"), help="Path to journal.db")
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"), help="Path to ML models dir")
    parser.add_argument("--logs-dir", type=Path, default=Path("logs"), help="Path to Python logs dir")
    parser.add_argument("--account-id", default=None, help="Optional MT5 account ID filter (default: all accounts)")
    parser.add_argument("--save", action="store_true", help="Save report under data/weekly_audits/")
    args = parser.parse_args()

    start_d = dt.date.fromisoformat(args.start)
    end_d = dt.date.fromisoformat(args.end)
    report = generate_weekly_report(
        db_path=args.db,
        start_date=start_d,
        end_date=end_d,
        models_dir=args.models_dir,
        logs_dir=args.logs_dir,
        ea_state_path=default_ea_state_path(),
        account_id=args.account_id,
    )
    print(report)
    if args.save:
        out_dir = Path("data/weekly_audits")
        out_dir.mkdir(parents=True, exist_ok=True)
        acct_suffix = f"_acct_{args.account_id.strip()}" if args.account_id and args.account_id.strip() else ""
        out_file = out_dir / f"audit_{start_d.isoformat()}_to_{end_d.isoformat()}{acct_suffix}.md"
        out_file.write_text(report, encoding="utf-8")
        print(f"Saved audit report to {out_file}")


if __name__ == "__main__":
    main()
