"""Weekly performance & health audit engine for EA-LearningX."""

from __future__ import annotations

import datetime as dt
import html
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
    src = str(row.get("source") or "").upper()
    if src == "MANUAL":
        return True
    if src == "EA":
        return False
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
            "macro_h4_trend": row.get("sig_macro_h4_trend", ""),
            "macro_d1_trend": row.get("sig_macro_d1_trend", ""),
            "macro_in_ote": row.get("sig_macro_in_ote", 0),
            "macro_has_sweep": row.get("sig_macro_has_sweep", 0),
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


def default_audit_window(today_utc: dt.date | None = None) -> tuple[dt.date, dt.date]:
    """Return Monday..today UTC date range for the current trading week."""
    ref = today_utc or dt.datetime.now(dt.timezone.utc).date()
    start = ref - dt.timedelta(days=ref.weekday())
    return start, ref


def default_ea_state_path() -> Path | None:
    """Resolve default Common\\Files\\EA-LearningX\\ea_state.json on Windows."""
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return None
    p = Path(appdata) / "MetaQuotes" / "Terminal" / "Common" / "Files" / "EA-LearningX" / "ea_state.json"
    return p if p.exists() else None


def _collect_weekly_audit_data(
    db_path: Path,
    start_date: dt.date,
    end_date: dt.date,
    models_dir: Path | None = None,
    logs_dir: Path | None = None,
    ea_state_path: Path | None = None,
    account_id: str | None = None,
) -> dict[str, Any]:
    start_ts = int(dt.datetime(start_date.year, start_date.month, start_date.day, tzinfo=dt.timezone.utc).timestamp())
    end_excl_ts = int(
        (dt.datetime(end_date.year, end_date.month, end_date.day, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)).timestamp()
    )
    prior_start_ts = start_ts - 7 * 86400
    acct_filter = account_id.strip() if account_id and account_id.strip() else ""

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        trade_cols = {r[1] for r in cur.execute("PRAGMA table_info(trades)").fetchall()}
        sig_cols = {r[1] for r in cur.execute("PRAGMA table_info(signals)").fetchall()}
        has_sig_id = "signal_id" in trade_cols
        has_exp_px = "expected_price" in trade_cols
        has_source = "source" in trade_cols
        has_acct = "account_id" in trade_cols
        has_macro = "macro_h4_trend" in sig_cols

        select_sig_col = "t.signal_id" if has_sig_id else "'' AS signal_id"
        select_exp_col = "t.expected_price" if has_exp_px else "0.0 AS expected_price"
        select_src_col = "t.source" if has_source else "'' AS source"
        select_acct_col = "t.account_id" if has_acct else "'' AS account_id"
        select_macro_cols = (
            "s.macro_h4_trend AS sig_macro_h4_trend, "
            "s.macro_d1_trend AS sig_macro_d1_trend, "
            "s.macro_in_ote AS sig_macro_in_ote, "
            "s.macro_has_sweep AS sig_macro_has_sweep"
            if has_macro
            else (
                "'' AS sig_macro_h4_trend, "
                "'' AS sig_macro_d1_trend, "
                "0 AS sig_macro_in_ote, "
                "0 AS sig_macro_has_sweep"
            )
        )
        join_clause = "LEFT JOIN signals s ON t.signal_id = s.signal_id" if has_sig_id else "LEFT JOIN signals s ON 0 = 1"
        where_extra = " AND t.account_id = ?" if (acct_filter and has_acct) else ""
        query_params: list[Any] = [prior_start_ts, end_excl_ts]
        if where_extra:
            query_params.append(acct_filter)

        all_rows = [
            dict(r)
            for r in cur.execute(
                f"""
                SELECT t.ticket, t.symbol, t.side, t.volume, t.open_price, t.sl, t.tp,
                       t.opened_at, t.be_applied, t.last_profit, t.closed_at, t.status,
                       {select_sig_col}, {select_exp_col}, {select_src_col}, {select_acct_col},
                       s.session_name AS sig_session_name,
                       s.confidence AS sig_confidence,
                       s.validation_note AS sig_validation_note,
                       s.sl_price AS sig_sl_price,
                       s.tp_price AS sig_tp_price,
                       s.limit_price AS sig_limit_price,
                       {select_macro_cols}
                FROM trades t
                {join_clause}
                WHERE t.opened_at >= ? AND t.opened_at < ?{where_extra}
                ORDER BY t.opened_at ASC
                """,
                tuple(query_params),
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

    enriched: list[dict[str, Any]] = []
    for r in ea_rows:
        sig = _match_signal(r, allowed_sigs)
        ssl = float(sig["sl_price"]) if (sig and sig.get("sl_price")) else 0.0
        slim = float(sig["limit_price"]) if (sig and sig.get("limit_price")) else 0.0
        note = str(sig["validation_note"]) if (sig and sig.get("validation_note")) else ""
        sess = str(sig["session_name"]) if (sig and sig.get("session_name")) else "UNKNOWN"
        init_sl_dist = (
            abs(slim - ssl)
            if (ssl > 0.0 and slim > 0.0)
            else (abs(float(r["open_price"]) - float(r["sl"])) if r["sl"] else 0.0)
        )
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
        h4_tr = str(sig.get("macro_h4_trend") or "") if sig else ""
        in_ote = bool(sig.get("macro_in_ote")) if sig else False
        has_sweep = bool(sig.get("macro_has_sweep")) if sig else False
        if not h4_tr:
            macro_h4_align = "UNTAGGED"
            macro_ote_sweep = "UNTAGGED"
        else:
            side_u = str(r["side"]).upper()
            want = "BULLISH" if side_u == "BUY" else "BEARISH"
            opp = "BEARISH" if want == "BULLISH" else "BULLISH"
            if h4_tr == want:
                macro_h4_align = "WITH_H4"
            elif h4_tr == opp:
                macro_h4_align = "COUNTER_H4"
            else:
                macro_h4_align = "RANGING_H4"
            macro_ote_sweep = "OTE_OR_SWEEP" if (in_ote or has_sweep) else "NO_OTE_SWEEP"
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
                "macro_h4_align": macro_h4_align,
                "macro_ote_sweep": macro_ote_sweep,
            }
        )

    prior_sum = summarize_trades("Prior 7d", prior_rows)
    week_all_sum = summarize_trades("This Week (All)", week_rows, [e["r_mult"] for e in enriched])
    week_ea_sum = summarize_trades("This Week (EA-Only)", ea_rows, [e["r_mult"] for e in enriched])
    week_manual_sum = summarize_trades("This Week (Manual)", manual_rows)
    distinct_accounts = sorted({str(r.get("account_id") or "") for r in week_rows if r.get("account_id")})

    balance_info: dict[str, float] | None = None
    if len(distinct_accounts) <= 1 and ea_state_path and ea_state_path.exists():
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
                balance_info = {
                    "start_bal": start_bal,
                    "end_bal": end_bal,
                    "peak": peak,
                    "max_dd_pct": max_dd_pct,
                    "roi": roi,
                }
        except Exception:
            pass

    model_metrics: list[dict[str, Any]] = []
    if models_dir and models_dir.exists():
        for mp in sorted(models_dir.glob("*_metrics.json")):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                model_metrics.append({"name": mp.name, **m})
            except Exception:
                pass

    log_counts: tuple[int, int] | None = None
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
        log_counts = (err_cnt, warn_cnt)

    return {
        "prior_sum": prior_sum,
        "week_all_sum": week_all_sum,
        "week_ea_sum": week_ea_sum,
        "week_manual_sum": week_manual_sum,
        "manual_rows": manual_rows,
        "enriched": enriched,
        "week_sigs": week_sigs,
        "balance_info": balance_info,
        "model_metrics": model_metrics,
        "log_counts": log_counts,
        "account_id": acct_filter,
        "distinct_accounts": distinct_accounts,
    }


def generate_weekly_report(
    db_path: Path,
    start_date: dt.date,
    end_date: dt.date,
    models_dir: Path | None = None,
    logs_dir: Path | None = None,
    ea_state_path: Path | None = None,
    account_id: str | None = None,
) -> str:
    """Generate a markdown weekly audit report from journal.db, models, and logs."""
    data = _collect_weekly_audit_data(
        db_path=db_path,
        start_date=start_date,
        end_date=end_date,
        models_dir=models_dir,
        logs_dir=logs_dir,
        ea_state_path=ea_state_path,
        account_id=account_id,
    )
    prior_sum: TradeSummary = data["prior_sum"]
    week_all_sum: TradeSummary = data["week_all_sum"]
    week_ea_sum: TradeSummary = data["week_ea_sum"]
    week_manual_sum: TradeSummary = data["week_manual_sum"]
    manual_rows: list[dict[str, Any]] = data["manual_rows"]
    enriched: list[dict[str, Any]] = data["enriched"]
    week_sigs: list[dict[str, Any]] = data["week_sigs"]
    balance_info: dict[str, float] | None = data["balance_info"]
    model_metrics: list[dict[str, Any]] = data["model_metrics"]
    log_counts: tuple[int, int] | None = data["log_counts"]
    acct_id: str = data["account_id"]
    distinct_accounts: list[str] = data["distinct_accounts"]

    acct_suffix = f" [Acct #{acct_id}]" if acct_id else ""
    lines: list[str] = [
        f"# EA-LearningX Weekly Audit ({start_date.isoformat()} to {end_date.isoformat()} UTC){acct_suffix}",
        "",
        "## 1. Scorecard",
        "",
        "| Cohort | Trades (W/L) | Win Rate | Net PnL (USC) | PF | Avg W / Avg L | Expectancy | Closed Max DD | BE / TP1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        _format_summary_row(prior_sum),
        _format_summary_row(week_all_sum),
        _format_summary_row(week_ea_sum),
    ]
    if manual_rows:
        lines.append(_format_summary_row(week_manual_sum))

    if balance_info is not None:
        lines.append(
            f"\n*Account balance (est. week start -> end): `{balance_info['start_bal']:.2f}` -> `{balance_info['end_bal']:.2f} USC` "
            f"(`{balance_info['roi']:+.1f}%` ROI, peak `{balance_info['peak']:.2f} USC`, closed max DD `-{balance_info['max_dd_pct']:.1f}%` from peak).*"
        )
    elif len(distinct_accounts) > 1:
        accts_str = ", ".join(f"#{a}" for a in distinct_accounts)
        lines.append(
            f"\n*Multi-account period ({accts_str}) — pass `--account-id <id>` for per-account balance ROI.*"
        )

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
    if any(e.get("macro_h4_align") != "UNTAGGED" for e in enriched):
        _add_breakdown("By H4 Macro Alignment (Shadow)", lambda e: e["macro_h4_align"])
        _add_breakdown("By Fib OTE / Sweep (Shadow)", lambda e: e["macro_ote_sweep"])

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

    lines.extend(["", "## 4. ML & Operational Health", ""])
    for m in model_metrics:
        low_sample = " *(low sample <30)*" if int(m.get("oos_trades", 0)) < 30 else ""
        lines.append(
            f"- `{m['name']}`: verified=`{m.get('verified_for_live')}`, "
            f"OOS trades=`{m.get('oos_trades')}`{low_sample}, WR=`{float(m.get('oos_win_rate', 0))*100:.1f}%`, "
            f"PF=`{float(m.get('oos_profit_factor', 0)):.2f}`, th=`{m.get('chosen_threshold')}`"
        )
    m5 = next(
        (m for m in model_metrics if m.get("name") in ("intraday_mode_metrics.json", "m5_intraday_metrics.json")),
        None,
    )
    if m5 is not None and week_ea_sum.count > 0:
        oos_wr = float(m5.get("oos_win_rate", 0.0)) * 100.0
        oos_pf = float(m5.get("oos_profit_factor", 0.0))
        wr_delta = week_ea_sum.win_rate_pct - oos_wr
        drift_flag = " ⚠️ Drift watch" if (week_ea_sum.count >= 15 and week_ea_sum.profit_factor < 1.15) else ""
        lines.append(
            f"- **Live vs OOS Drift (Intraday):** WR `{week_ea_sum.win_rate_pct:.1f}%` vs `{oos_wr:.1f}%` (`{wr_delta:+.1f}%`) | "
            f"PF `{_fmt_pf(week_ea_sum.profit_factor)}` vs `{oos_pf:.2f}`{drift_flag}"
        )
    if log_counts is not None and logs_dir is not None:
        lines.append(f"- **Python logs (`{logs_dir}`):** `{log_counts[0]}` ERRORs, `{log_counts[1]}` WARNINGs")

    return "\n".join(lines) + "\n"


def format_weekly_audit_html(
    db_path: Path,
    start_date: dt.date,
    end_date: dt.date,
    *,
    currency: str = "USC",
    models_dir: Path | None = None,
    logs_dir: Path | None = None,
    ea_state_path: Path | None = None,
    account_id: str | None = None,
) -> str:
    """Render a compact mobile-friendly Telegram HTML weekly scorecard."""
    data = _collect_weekly_audit_data(
        db_path=db_path,
        start_date=start_date,
        end_date=end_date,
        models_dir=models_dir,
        logs_dir=logs_dir,
        ea_state_path=ea_state_path,
        account_id=account_id,
    )
    prior_sum: TradeSummary = data["prior_sum"]
    ea_sum: TradeSummary = data["week_ea_sum"]
    week_manual_sum: TradeSummary = data["week_manual_sum"]
    manual_rows: list[dict[str, Any]] = data["manual_rows"]
    enriched: list[dict[str, Any]] = data["enriched"]
    balance_info: dict[str, float] | None = data["balance_info"]
    model_metrics: list[dict[str, Any]] = data["model_metrics"]
    log_counts: tuple[int, int] | None = data["log_counts"]
    acct_id: str = data["account_id"]
    ccy = html.escape(currency)

    acct_tag = f" · <code>#{html.escape(acct_id)}</code>" if acct_id else ""
    lines: list[str] = [
        f"<b>📊 WEEKLY EA AUDIT</b>  <code>{start_date.isoformat()} → {end_date.isoformat()}</code>{acct_tag}",
        "──────────────────",
    ]

    if ea_sum.count == 0:
        lines.append("<i>No EA trades recorded this week.</i>")
    else:
        be_pct = (ea_sum.be_count / ea_sum.count * 100.0) if ea_sum.count else 0.0
        dd_txt = f"-{ea_sum.max_dd_usc:.2f} {ccy}"
        if balance_info is not None:
            dd_txt += f" (-{balance_info['max_dd_pct']:.1f}%)"
            lines.append(
                f"<b>BAL</b>     <code>{balance_info['start_bal']:.2f} → {balance_info['end_bal']:.2f} {ccy}</code> (<code>{balance_info['roi']:+.1f}%</code>)"
            )
        lines.extend(
            [
                f"<b>NET</b>     <code>{ea_sum.net_pnl:+.2f} {ccy}</code> (<code>{ea_sum.total_r:+.2f}R</code> · avg <code>{ea_sum.expectancy_r:+.2f}R</code>)",
                f"<b>TRADES</b>  <code>{ea_sum.count}</code> (<code>{ea_sum.wins}W/{ea_sum.losses}L</code> · <code>{ea_sum.win_rate_pct:.1f}%</code>) · <b>PF</b> <code>{_fmt_pf(ea_sum.profit_factor)}</code>",
                f"<b>BE/TP1</b>  <code>{ea_sum.be_count}/{ea_sum.count} ({be_pct:.0f}%)</code> · <b>MAX DD</b> <code>{dd_txt}</code>",
            ]
        )

        # Sessions & B1/B2 compact breakdown
        by_sess: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_layer: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in enriched:
            s_lbl = "LONDON" if "LONDON" in e["sess"] else ("NY" if "NY" in e["sess"] else e["sess"])
            by_sess[s_lbl].append(e)
            by_layer[e["layer"]].append(e)

        sess_parts = []
        for k in sorted(by_sess):
            sm = summarize_trades(k, by_sess[k])
            sess_parts.append(f"{html.escape(k)} {sm.count}t <code>{sm.net_pnl:+.0f}</code> (PF {_fmt_pf(sm.profit_factor)})")
        if sess_parts:
            lines.append(f"<b>SESS</b>    {' · '.join(sess_parts)}")

        layer_parts = []
        for k in sorted(by_layer):
            sm = summarize_trades(k, by_layer[k])
            layer_parts.append(f"{html.escape(k)} {sm.count}t <code>{sm.net_pnl:+.0f}</code> (PF {_fmt_pf(sm.profit_factor)})")
        if layer_parts:
            lines.append(f"<b>LAYER</b>   {' · '.join(layer_parts)}")

        # Execution & time-stop
        diag_parts = []
        slips = [e["slip"] for e in enriched if e["slip"] is not None]
        if slips:
            diag_parts.append(f"Slip <code>{sum(slips)/len(slips):+.3f}</code>")
        timestops = [e for e in enriched if float(e["last_profit"]) < 0 and not e["be_applied"] and abs(e["r_mult"]) < 0.25 and e["dur_sec"] >= 1750]
        if timestops:
            saved = sum(e["risk_usc"] + float(e["last_profit"]) for e in timestops if e["risk_usc"] > 0)
            diag_parts.append(f"30mCut <code>{len(timestops)}x</code> (~<code>{saved:.0f}</code> saved)")
        if diag_parts:
            lines.append(f"<b>EXEC</b>    {' · '.join(diag_parts)}")

    if prior_sum.count > 0:
        lines.append(
            f"<b>PRIOR</b>   <code>{prior_sum.count}t</code> · <code>{prior_sum.net_pnl:+.2f} {ccy}</code> · PF <code>{_fmt_pf(prior_sum.profit_factor)}</code>"
        )

    if manual_rows:
        lines.append(
            f"<b>MANUAL</b>  <i>Excluded {len(manual_rows)} manual trade(s): "
            f"{week_manual_sum.wins}W/{week_manual_sum.losses}L "
            f"({week_manual_sum.win_rate_pct:.0f}% · PF {_fmt_pf(week_manual_sum.profit_factor)} · {week_manual_sum.net_pnl:+.2f} {ccy})</i>"
        )

    # Health line
    health_parts: list[str] = []
    m5 = next(
        (m for m in model_metrics if m.get("name") in ("intraday_mode_metrics.json", "m5_intraday_metrics.json")),
        None,
    )
    if m5 is not None:
        oos_n = int(m5.get("oos_trades", 0))
        low_tag = " low-n" if oos_n < 30 else ""
        health_parts.append(
            f"Intraday OOS PF <code>{float(m5.get('oos_profit_factor', 0)):.2f}</code> (<code>{oos_n}t</code>{low_tag})"
        )
    if log_counts is not None:
        health_parts.append(f"Logs <code>{log_counts[0]}E/{log_counts[1]}W</code>")
    if health_parts:
        lines.extend(["──────────────────", f"<b>HEALTH</b>  {' · '.join(health_parts)}"])
    if m5 is not None and ea_sum.count > 0:
        oos_wr = float(m5.get("oos_win_rate", 0.0)) * 100.0
        oos_pf = float(m5.get("oos_profit_factor", 0.0))
        drift_flag = " ⚠️" if (ea_sum.count >= 15 and ea_sum.profit_factor < 1.15) else ""
        lines.append(
            f"<b>DRIFT</b>   Live <code>{ea_sum.win_rate_pct:.1f}% / PF {_fmt_pf(ea_sum.profit_factor)}</code> vs OOS <code>{oos_wr:.1f}% / PF {oos_pf:.2f}</code>{drift_flag}"
        )

    return "\n".join(lines)[:3800]
