"""Weekly performance & health audit generator for EA-LearningX."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TradeSummary:
    label: str
    count: int
    wins: int
    losses: int
    win_rate_pct: float
    net_pnl: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    expectancy_usc: float
    expectancy_r: float
    total_r: float
    max_dd_usc: float
    be_count: int


def summarize_trades(
    label: str,
    rows: list[dict[str, Any]],
    r_multiples: list[float] | None = None,
) -> TradeSummary:
    """Compute core trading KPIs for a sequence of closed trade dicts."""
    if not rows:
        return TradeSummary(
            label=label,
            count=0,
            wins=0,
            losses=0,
            win_rate_pct=0.0,
            net_pnl=0.0,
            profit_factor=0.0,
            avg_win=0.0,
            avg_loss=0.0,
            expectancy_usc=0.0,
            expectancy_r=0.0,
            total_r=0.0,
            max_dd_usc=0.0,
            be_count=0,
        )

    pnls = [float(r["last_profit"]) for r in rows]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
    wr = (len(wins) / len(pnls)) * 100.0
    avg_w = (sum(wins) / len(wins)) if wins else 0.0
    avg_l = (sum(losses) / len(losses)) if losses else 0.0

    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for p in pnls:
        cum += p
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd

    be_cnt = sum(1 for r in rows if r.get("be_applied"))
    tot_r = sum(r_multiples) if r_multiples else 0.0
    exp_r = (tot_r / len(r_multiples)) if r_multiples else 0.0
    return TradeSummary(
        label=label,
        count=len(pnls),
        wins=len(wins),
        losses=len(losses),
        win_rate_pct=wr,
        net_pnl=sum(pnls),
        profit_factor=pf,
        avg_win=avg_w,
        avg_loss=avg_l,
        expectancy_usc=sum(pnls) / len(pnls),
        expectancy_r=exp_r,
        total_r=tot_r,
        max_dd_usc=max_dd,
        be_count=be_cnt,
    )


def _is_manual_trade(row: dict[str, Any]) -> bool:
    return (
        not row.get("signal_id")
        and float(row.get("sl") or 0.0) == 0.0
        and float(row.get("tp") or 0.0) == 0.0
    )


def _match_signal(row: dict[str, Any], allowed_sigs: list[dict[str, Any]]) -> dict[str, Any] | None:
    if row.get("signal_id") and row.get("sig_session_name") is not None:
        return {
            "session_name": row["sig_session_name"],
            "confidence": row["sig_confidence"],
            "validation_note": row["sig_validation_note"],
            "sl_price": row["sig_sl_price"],
            "tp_price": row["sig_tp_price"],
            "limit_price": row["sig_limit_price"],
        }
    opened_at = int(row["opened_at"])
    best: dict[str, Any] | None = None
    best_dt = 61
    for s in allowed_sigs:
        delta = abs(opened_at - int(s["created_at"]))
        if delta < best_dt:
            best_dt = delta
            best = s
    return best


def _fmt_pf(pf: float) -> str:
    return "inf" if pf == float("inf") else f"{pf:.2f}"


def _format_summary_row(s: TradeSummary) -> str:
    be_pct = (s.be_count / s.count * 100.0) if s.count else 0.0
    return (
        f"| {s.label} | {s.count} ({s.wins}/{s.losses}) | {s.win_rate_pct:.1f}% | "
        f"{s.net_pnl:+.2f} | {_fmt_pf(s.profit_factor)} | {s.avg_win:+.2f} / {s.avg_loss:+.2f} | "
        f"{s.expectancy_usc:+.2f} ({s.expectancy_r:+.2f}R) | -{s.max_dd_usc:.2f} | {s.be_count}/{s.count} ({be_pct:.1f}%) |"
    )


def _normalize_blocker(note: str) -> str:
    if "Outside kill zone" in note:
        return "Outside kill zone"
    if "Weekend market closed" in note:
        return "Weekend closed"
    if "Friday >=" in note:
        return "Friday late guard"
    if "Daily rollover" in note:
        return "Daily rollover window"
    if "SMC Veto" in note:
        m = re.search(r"SMC Veto \[([^\]]+)\]", note)
        return f"SMC Veto: {m.group(1)}" if m else "SMC Veto"
    if "vetoed" in note.lower():
        return "M15 HTF EMA veto"
    if "Active unheld position" in note:
        return "Pre-BE/TP1 pyramid lock"
    if "ML gap veto" in note:
        return "ML prob gap veto"
    if "volatility floor" in note:
        return "SL volatility floor"
    if "volatility cap" in note:
        return "SL volatility cap"
    if "daily loss halt" in note.lower():
        return "Daily loss halt"
    if "MT5 EA paused" in note or "Execution paused" in note:
        return "EA/Execution paused"
    if "HMR" in note or "blackout" in note.lower():
        return "News/HMR blackout"
    parts = [p.strip() for p in note.split("|")]
    if len(parts) == 2 and "P(L)=" in note:
        return "Below ML threshold"
    return re.sub(r"[0-9.]+", "N", parts[0])[:60]


def _default_date_window(today_utc: dt.date | None = None) -> tuple[dt.date, dt.date]:
    ref = today_utc or dt.datetime.now(dt.timezone.utc).date()
    # Most recent Monday..Saturday/Sunday window (7 days if today is Sun, else Mon..today)
    days_since_mon = ref.weekday()
    start = ref - dt.timedelta(days=days_since_mon)
    end = ref
    return start, end


def generate_weekly_report(
    db_path: Path,
    start_date: dt.date,
    end_date: dt.date,
    models_dir: Path | None = None,
    logs_dir: Path | None = None,
    ea_state_path: Path | None = None,
) -> str:
    """Generate a markdown weekly audit report from journal.db, models, and logs."""
    start_ts = int(dt.datetime(start_date.year, start_date.month, start_date.day, tzinfo=dt.timezone.utc).timestamp())
    end_excl_ts = int(
        (dt.datetime(end_date.year, end_date.month, end_date.day, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)).timestamp()
    )
    prior_start_ts = start_ts - 7 * 86400

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        trade_cols = {r[1] for r in cur.execute("PRAGMA table_info(trades)").fetchall()}
        has_sig_id = "signal_id" in trade_cols
        has_exp_px = "expected_price" in trade_cols

        select_sig_col = "t.signal_id" if has_sig_id else "'' AS signal_id"
        select_exp_col = "t.expected_price" if has_exp_px else "0.0 AS expected_price"
        join_clause = "LEFT JOIN signals s ON t.signal_id = s.signal_id" if has_sig_id else "LEFT JOIN signals s ON 0 = 1"

        all_rows = [
            dict(r)
            for r in cur.execute(
                f"""
                SELECT t.ticket, t.symbol, t.side, t.volume, t.open_price, t.sl, t.tp,
                       t.opened_at, t.be_applied, t.last_profit, t.closed_at, t.status,
                       {select_sig_col}, {select_exp_col},
                       s.session_name AS sig_session_name,
                       s.confidence AS sig_confidence,
                       s.validation_note AS sig_validation_note,
                       s.sl_price AS sig_sl_price,
                       s.tp_price AS sig_tp_price,
                       s.limit_price AS sig_limit_price
                FROM trades t
                {join_clause}
                WHERE t.opened_at >= ? AND t.opened_at < ?
                ORDER BY t.opened_at ASC
                """,
                (prior_start_ts, end_excl_ts),
            ).fetchall()
        ]
        allowed_sigs = [
            dict(r)
            for r in cur.execute(
                "SELECT * FROM signals WHERE trade_allowed = 1 AND created_at >= ? AND created_at < ? ORDER BY created_at ASC",
                (prior_start_ts, end_excl_ts),
            ).fetchall()
        ]
        week_sigs = [
            dict(r)
            for r in cur.execute(
                "SELECT created_at, trade_allowed, session_name, validation_note FROM signals WHERE created_at >= ? AND created_at < ?",
                (start_ts, end_excl_ts),
            ).fetchall()
        ]
    finally:
        conn.close()

    prior_rows = [r for r in all_rows if r["opened_at"] < start_ts]
    week_rows = [r for r in all_rows if r["opened_at"] >= start_ts]
    manual_rows = [r for r in week_rows if _is_manual_trade(r)]
    ea_rows = [r for r in week_rows if not _is_manual_trade(r)]

    # Enrich EA rows with signal metadata, risk, R-multiples, slippage, layer, prob gap
    enriched: list[dict[str, Any]] = []
    for r in ea_rows:
        sig = _match_signal(r, allowed_sigs)
        ssl = float(sig["sl_price"]) if (sig and sig.get("sl_price")) else 0.0
        slim = float(sig["limit_price"]) if (sig and sig.get("limit_price")) else 0.0
        note = str(sig["validation_note"]) if (sig and sig.get("validation_note")) else ""
        sess = str(sig["session_name"]) if (sig and sig.get("session_name")) else "UNKNOWN"
        init_sl_dist = abs(slim - ssl) if (ssl > 0.0 and slim > 0.0) else (abs(float(r["open_price"]) - float(r["sl"])) if r["sl"] else 0.0)
        risk_usc = float(r["volume"]) * init_sl_dist * 100.0
        r_mult = (float(r["last_profit"]) / risk_usc) if risk_usc > 0.0 else 0.0
        layer = "B2" if "B2-Layer" in note else "B1"
        gap_bucket = "unknown"
        m = re.search(r"P\(L\)=([0-9.]+)/P\(S\)=([0-9.]+)", note)
        if m:
            gap = abs(float(m.group(1)) - float(m.group(2)))
            gap_bucket = "gap<0.06" if gap < 0.06 else ("0.06<=gap<0.15" if gap < 0.15 else "gap>=0.15")
        slip = None
        exp_px = float(r.get("expected_price") or 0.0)
        if exp_px > 0.0:
            slip = (float(r["open_price"]) - exp_px) if r["side"] == "BUY" else (exp_px - float(r["open_price"]))
        dur = (int(r["closed_at"]) - int(r["opened_at"])) if r.get("closed_at") else 0
        enriched.append(
            {
                **r,
                "sess": sess,
                "layer": layer,
                "gap_bucket": gap_bucket,
                "init_sl_dist": init_sl_dist,
                "risk_usc": risk_usc,
                "r_mult": r_mult,
                "slip": slip,
                "dur_sec": dur,
            }
        )

    prior_sum = summarize_trades("Prior 7d", prior_rows)
    week_all_sum = summarize_trades("This Week (All)", week_rows, [e["r_mult"] for e in enriched])
    week_ea_sum = summarize_trades("This Week (EA-Only)", ea_rows, [e["r_mult"] for e in enriched])

    lines: list[str] = [
        f"# EA-LearningX Weekly Audit ({start_date.isoformat()} to {end_date.isoformat()} UTC)",
        "",
        "## 1. Scorecard",
        "",
        "| Cohort | Trades (W/L) | Win Rate | Net PnL (USC) | PF | Avg W / Avg L | Expectancy | Closed Max DD | BE / TP1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        _format_summary_row(prior_sum),
        _format_summary_row(week_all_sum),
        _format_summary_row(week_ea_sum),
    ]

    if ea_state_path and ea_state_path.exists():
        try:
            st = json.loads(ea_state_path.read_text(encoding="utf-8"))
            end_bal = float(st.get("balance", 0.0))
            if end_bal > 0.0 and week_rows:
                start_bal = end_bal - week_all_sum.net_pnl
                bal = start_bal
                peak = bal
                max_dd_pct = 0.0
                for r in week_rows:
                    bal += float(r["last_profit"])
                    if bal > peak:
                        peak = bal
                    if peak > 0.0:
                        max_dd_pct = max(max_dd_pct, (peak - bal) / peak * 100.0)
                roi = (week_all_sum.net_pnl / start_bal * 100.0) if start_bal > 0.0 else 0.0
                lines.append(
                    f"\n*Account balance (est. week start -> end): `{start_bal:.2f}` -> `{end_bal:.2f} USC` "
                    f"(`{roi:+.1f}%` ROI, peak `{peak:.2f} USC`, closed max DD `-{max_dd_pct:.1f}%` from peak).*"
                )
        except Exception:
            pass

    if manual_rows:
        man_pnl = sum(float(r["last_profit"]) for r in manual_rows)
        tickets = ", ".join(f"#{r['ticket']} ({r['side']} {r['volume']:.2f}, {r['last_profit']:+.2f})" for r in manual_rows)
        lines.append(f"\n*Excluded {len(manual_rows)} manual/untagged trade(s): {tickets} (net `{man_pnl:+.2f} USC`).*")

    def _add_breakdown(title: str, key_fn: Any) -> None:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in enriched:
            groups[key_fn(e)].append(e)
        if not groups:
            return
        lines.extend(
            [
                "",
                f"### {title}",
                "",
                "| Bucket | Trades (W/L) | Win Rate | Net PnL (USC) | PF | Avg W / Avg L | Expectancy | Closed Max DD | BE / TP1 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k in sorted(groups):
            grp = groups[k]
            lines.append(_format_summary_row(summarize_trades(k, grp, [x["r_mult"] for x in grp])))

    _add_breakdown("Daily Breakdown (EA-Only)", lambda e: dt.datetime.fromtimestamp(e["opened_at"], tz=dt.timezone.utc).strftime("%Y-%m-%d (%a)"))
    _add_breakdown("By Session", lambda e: e["sess"])
    _add_breakdown("By Layer (B1 vs B2)", lambda e: e["layer"])
    _add_breakdown("By ML Prob Gap", lambda e: e["gap_bucket"])
    _add_breakdown("By Hour (UTC)", lambda e: f"{dt.datetime.fromtimestamp(e['opened_at'], tz=dt.timezone.utc).hour:02d}:00 UTC")

    # Section 3: Execution & Risk Diagnostics
    lines.extend(["", "## 2. Execution & Risk Diagnostics", ""])
    slips = [e["slip"] for e in enriched if e["slip"] is not None]
    if slips:
        lines.append(
            f"- **Slippage (`n={len(slips)}`, + = adverse, - = improvement):** "
            f"avg `{sum(slips)/len(slips):+.3f} USD`, min `{min(slips):+.2f}`, max `{max(slips):+.2f}`"
        )
    timestops = [e for e in enriched if float(e["last_profit"]) < 0 and not e["be_applied"] and abs(e["r_mult"]) < 0.25 and e["dur_sec"] >= 1750]
    if timestops:
        saved = sum(e["risk_usc"] + float(e["last_profit"]) for e in timestops if e["risk_usc"] > 0)
        lines.append(
            f"- **30m Pre-BE Time-Stop Cuts (`n={len(timestops)}`):** "
            f"net `{sum(float(e['last_profit']) for e in timestops):+.2f} USC` (est. `~{saved:.1f} USC` saved vs full `-1R` SL)"
        )
    if enriched:
        r_vals = [e["r_mult"] for e in enriched]
        lines.append(
            f"- **Total R (EA-Only):** `{sum(r_vals):+.2f}R` across `{len(r_vals)}` trades (avg `{sum(r_vals)/len(r_vals):+.2f}R`)"
        )
        risks = [e["risk_usc"] for e in enriched if e["risk_usc"] > 0]
        if risks:
            lines.append(
                f"- **Per-Trade Initial Risk (USC):** min `{min(risks):.1f}`, median `{statistics.median(risks):.1f}`, max `{max(risks):.1f}`"
            )

    # Section 4: Signal Funnel
    lines.extend(["", "## 3. Signal Funnel & Top Blockers", ""])
    total_sigs = len(week_sigs)
    allowed_cnt = sum(1 for s in week_sigs if s["trade_allowed"])
    lines.append(f"- Total bar signals evaluated: `{total_sigs}` | Allowed: `{allowed_cnt}`")
    block_counts: Counter[str] = Counter()
    for s in week_sigs:
        if not s["trade_allowed"]:
            block_counts[_normalize_blocker(str(s["validation_note"]))] += 1
    for reason, cnt in block_counts.most_common(10):
        lines.append(f"  - `{cnt:4d}x` {reason}")

    # Section 5: ML & Operational Health
    lines.extend(["", "## 4. ML & Operational Health", ""])
    if models_dir and models_dir.exists():
        for mp in sorted(models_dir.glob("*_metrics.json")):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                low_sample = " *(low sample <30)*" if int(m.get("oos_trades", 0)) < 30 else ""
                lines.append(
                    f"- `{mp.name}`: verified=`{m.get('verified_for_live')}`, "
                    f"OOS trades=`{m.get('oos_trades')}`{low_sample}, WR=`{float(m.get('oos_win_rate', 0))*100:.1f}%`, "
                    f"PF=`{float(m.get('oos_profit_factor', 0)):.2f}`, th=`{m.get('chosen_threshold')}`"
                )
            except Exception:
                pass
    if logs_dir and logs_dir.exists():
        err_cnt = 0
        warn_cnt = 0
        for lf in sorted(logs_dir.glob("bot.log*")):
            try:
                for line in lf.read_text(encoding="utf-8", errors="replace").splitlines():
                    if "[ERROR]" in line or "Traceback" in line:
                        err_cnt += 1
                    elif "[WARNING]" in line:
                        warn_cnt += 1
            except Exception:
                pass
        lines.append(f"- **Python logs (`{logs_dir}`):** `{err_cnt}` ERRORs, `{warn_cnt}` WARNINGs")

    return "\n".join(lines) + "\n"


def _default_ea_state_path() -> Path | None:
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return None
    p = Path(appdata) / "MetaQuotes" / "Terminal" / "Common" / "Files" / "EA-LearningX" / "ea_state.json"
    return p if p.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EA-LearningX weekly performance audit.")
    default_start, default_end = _default_date_window()
    parser.add_argument("--start", default=default_start.isoformat(), help="Start date YYYY-MM-DD (UTC, inclusive)")
    parser.add_argument("--end", default=default_end.isoformat(), help="End date YYYY-MM-DD (UTC, inclusive)")
    parser.add_argument("--db", type=Path, default=Path("data/journal.db"), help="Path to journal.db")
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"), help="Path to ML models dir")
    parser.add_argument("--logs-dir", type=Path, default=Path("logs"), help="Path to Python logs dir")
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
        ea_state_path=_default_ea_state_path(),
    )
    print(report)
    if args.save:
        out_dir = Path("data/weekly_audits")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"audit_{start_d.isoformat()}_to_{end_d.isoformat()}.md"
        out_file.write_text(report, encoding="utf-8")
        print(f"Saved audit report to {out_file}")


if __name__ == "__main__":
    main()
