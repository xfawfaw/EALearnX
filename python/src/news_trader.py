"""Post-News Battle Plan & High-Confluence Continuation Engine for XAUUSD."""

from __future__ import annotations

import html
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

import numpy as np
import pandas as pd

from .schemas import CalendarEvent, EaSignalPayload

WIB_TZ = timezone(timedelta(hours=7))


@dataclass(frozen=True)
class NewsCluster:
    """High-impact USD releases sharing the same timestamp (e.g. CPI + Core CPI)."""

    event_time_utc: datetime
    cluster_key: str
    titles: tuple[str, ...]
    items: tuple[CalendarEvent, ...]
    has_followup_within_45m: bool = False


@dataclass(frozen=True)
class PostNewsSetup:
    """Risk-capped post-news continuation setup queued for Telegram Confirm approval."""

    cluster_key: str
    event_titles: tuple[str, ...]
    direction: Literal["BUY", "SELL"]
    trigger_type: Literal["PULLBACK", "BREAKOUT"]
    entry_price: float
    sl_price: float
    tp1_price: float
    tp2_price: float
    trail_usd: float
    risk_lot: float
    risk_pct: float
    shock_move_usd: float
    body_ratio: float
    confluence_notes: tuple[str, ...]
    signal_payload: EaSignalPayload


def group_high_impact_clusters(events: list[CalendarEvent]) -> list[NewsCluster]:
    """Group High-impact USD/ALL events within 5 minutes into deduplicated clusters."""
    high_usd = sorted(
        (
            e
            for e in events
            if e.impact.lower() == "high" and e.country.upper() in {"USD", "ALL"}
        ),
        key=lambda e: e.event_time_utc,
    )
    if not high_usd:
        return []

    raw_groups: list[list[CalendarEvent]] = []
    for ev in high_usd:
        if not raw_groups or (ev.event_time_utc - raw_groups[-1][0].event_time_utc).total_seconds() > 300:
            raw_groups.append([ev])
        else:
            raw_groups[-1].append(ev)

    clusters: list[NewsCluster] = []
    for idx, grp in enumerate(raw_groups):
        t0 = grp[0].event_time_utc.astimezone(timezone.utc)
        has_followup = False
        if idx + 1 < len(raw_groups):
            gap_sec = (raw_groups[idx + 1][0].event_time_utc - t0).total_seconds()
            if 300 < gap_sec <= 2700:
                has_followup = True
        clusters.append(
            NewsCluster(
                event_time_utc=t0,
                cluster_key=str(int(t0.timestamp())),
                titles=tuple(e.title for e in grp),
                items=tuple(grp),
                has_followup_within_45m=has_followup,
            )
        )
    return clusters


def find_upcoming_news_cluster(
    events: list[CalendarEvent],
    now_utc: datetime,
    lead_minutes: int = 35,
) -> NewsCluster | None:
    """Return the next High-impact USD cluster starting within (0, lead_minutes]."""
    now_dt = now_utc.astimezone(timezone.utc)
    for cl in group_high_impact_clusters(events):
        delta_sec = (cl.event_time_utc - now_dt).total_seconds()
        if 0 < delta_sec <= lead_minutes * 60:
            return cl
    return None


def find_next_news_cluster(
    events: list[CalendarEvent],
    now_utc: datetime,
) -> NewsCluster | None:
    """Return the next upcoming or recently-released (<=55m ago) High-impact USD cluster."""
    now_dt = now_utc.astimezone(timezone.utc)
    for cl in group_high_impact_clusters(events):
        if (cl.event_time_utc - now_dt).total_seconds() >= -55 * 60:
            return cl
    return None


def _macro_rule_hint(titles: tuple[str, ...]) -> str:
    joined = " ".join(titles).lower()
    if any(k in joined for k in ("cpi", "pce", "ppi", "inflation")):
        return "Hotter Actual &gt; Forecast = Hawkish USD↑ → <b>Gold↓</b> · Cooler = <b>Gold↑</b>"
    if any(k in joined for k in ("non-farm", "nfp", "employment", "payroll", "gdp", "retail")):
        return "Stronger Actual &gt; Forecast = USD↑ → <b>Gold↓</b> · Weaker = <b>Gold↑</b>"
    if "unemployment" in joined or "jobless" in joined:
        return "Higher Claims/Jobless &gt; Forecast = USD↓ → <b>Gold↑</b> · Lower = <b>Gold↓</b>"
    if "fomc" in joined or "rate" in joined:
        return "Hawkish Hold/Hike = USD↑ → <b>Gold↓</b> · Dovish Cut/Guidance = <b>Gold↑</b>"
    return "Follow confirmed post-HMR structural displacement (never pre-guess T=0)."


def format_news_battle_plan_html(
    cluster: NewsCluster,
    smc_summary: str = "",
    hmr_pre_min: int = 15,
    hmr_post_min: int = 10,
) -> str:
    """Render a Telegram HTML Battle Plan card for an upcoming High-Impact USD release."""
    t_utc = cluster.event_time_utc.astimezone(timezone.utc)
    t_wib = t_utc.astimezone(WIB_TZ)
    hmr_start = (t_wib - timedelta(minutes=hmr_pre_min)).strftime("%H:%M")
    hmr_end = (t_wib + timedelta(minutes=hmr_post_min)).strftime("%H:%M")
    scan_end = (t_wib + timedelta(minutes=55)).strftime("%H:%M")

    item_lines: list[str] = []
    for ev in cluster.items[:6]:
        fc = html.escape(ev.forecast) if ev.forecast else "—"
        pv = html.escape(ev.previous) if ev.previous else "—"
        item_lines.append(f"• <b>{html.escape(ev.title)}</b>  <code>Fc {fc}</code> | <code>Pr {pv}</code>")

    followup_line = (
        "\n⚠️ <i>Follow-up High-Impact event within 45m — auto-continuation blocked for safety.</i>"
        if cluster.has_followup_within_45m
        else ""
    )
    smc_block = (
        f"\n<blockquote expandable>{html.escape(smc_summary[:700])}</blockquote>"
        if smc_summary
        else ""
    )
    return (
        f"<b>⚡ NEWS BATTLE PLAN</b>  ·  <code>{t_wib.strftime('%H:%M WIB')}</code> <i>({t_utc.strftime('%H:%M UTC')})</i>\n"
        "──────────────────\n"
        + "\n".join(item_lines)
        + "\n──────────────────\n"
        f"<b>BIAS GUIDE</b>  {_macro_rule_hint(cluster.titles)}\n"
        f"<b>HMR GUARD</b>   <code>{hmr_start}–{hmr_end} WIB</code> <i>(no entries — 1:200 lev)</i>\n"
        f"<b>POST-NEWS</b>   <code>{hmr_end}–{scan_end} WIB</code> <i>(Confirm-only, &le;6% risk cap)</i>"
        + followup_line
        + smc_block
    )


def evaluate_post_news_setup(
    m5_df: pd.DataFrame,
    events: list[CalendarEvent],
    now_utc: datetime,
    *,
    account_equity: float,
    spread_usd: float,
    max_risk_pct: float = 6.0,
    min_lot: float = 0.10,
    max_lot: float = 0.36,
    max_spread_usd: float = 0.60,
    hmr_post_min: int = 10,
) -> PostNewsSetup | None:
    """Evaluate closed M5 bars for a high-confluence post-news continuation setup (T+10m..T+55m)."""
    if m5_df is None or len(m5_df) < 60:
        return None
    if spread_usd > max_spread_usd:
        return None

    now_dt = now_utc.astimezone(timezone.utc)
    clusters = group_high_impact_clusters(events)
    active_cluster: NewsCluster | None = None
    for cl in reversed(clusters):
        elapsed_min = (now_dt - cl.event_time_utc).total_seconds() / 60.0
        if hmr_post_min <= elapsed_min <= 55.0:
            active_cluster = cl
            break
    if active_cluster is None or active_cluster.has_followup_within_45m:
        return None

    h = m5_df["h"].to_numpy(dtype=float)
    l = m5_df["l"].to_numpy(dtype=float)
    c = m5_df["c"].to_numpy(dtype=float)
    o = m5_df["o"].to_numpy(dtype=float)
    ts = m5_df["t"].to_numpy(dtype=np.int64)

    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr14 = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    ema21 = pd.Series(c).ewm(span=21, adjust=False).mean().to_numpy()
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()

    ev_unix = int(active_cluster.event_time_utc.timestamp())
    imp_idx = int(np.searchsorted(ts, ev_unix, side="left"))
    j = len(m5_df) - 1  # latest closed M5 bar
    if imp_idx < 25 or j < imp_idx + 2 or j - imp_idx > 12:
        return None

    pre_atr = max(float(atr14[imp_idx - 1]), 1.0)
    imp_move = float(c[imp_idx + 1] - o[imp_idx])
    imp_hi = float(max(h[imp_idx], h[imp_idx + 1]))
    imp_lo = float(min(l[imp_idx], l[imp_idx + 1]))
    imp_rng = max(imp_hi - imp_lo, 0.01)
    body_ratio = abs(imp_move) / imp_rng

    # Gate 1: Real structural shock >= max($14, 2.0 * pre_ATR) and clean body >= 0.55
    if abs(imp_move) < max(14.0, 2.0 * pre_atr) or body_ratio < 0.55:
        return None

    is_long = imp_move > 0
    # Gate 2: 20-bar M5 structure break + EMA50 alignment
    if is_long:
        if c[imp_idx + 1] <= float(np.max(h[imp_idx - 20 : imp_idx])):
            return None
        if c[imp_idx + 1] <= float(ema50[imp_idx + 1]):
            return None
    else:
        if c[imp_idx + 1] >= float(np.min(l[imp_idx - 20 : imp_idx])):
            return None
        if c[imp_idx + 1] >= float(ema50[imp_idx + 1]):
            return None

    # Gate 3: Latest closed M5 bar confirms Pullback (20-65% retrace) OR Breakout on right side of EMA21
    trigger_type: Literal["PULLBACK", "BREAKOUT"] | None = None
    if is_long:
        retrace = (imp_hi - float(l[j])) / imp_rng
        if c[j] > o[j] and c[j] > float(ema21[j]):
            if 0.20 <= retrace <= 0.65:
                trigger_type = "PULLBACK"
            elif c[j] > imp_hi:
                trigger_type = "BREAKOUT"
        if trigger_type is None:
            return None
        struct_sl_dist = float(c[j] - np.min(l[imp_idx + 1 : j + 1]) + 2.0)
    else:
        retrace = (float(h[j]) - imp_lo) / imp_rng
        if c[j] < o[j] and c[j] < float(ema21[j]):
            if 0.20 <= retrace <= 0.65:
                trigger_type = "PULLBACK"
            elif c[j] < imp_lo:
                trigger_type = "BREAKOUT"
        if trigger_type is None:
            return None
        struct_sl_dist = float(np.max(h[imp_idx + 1 : j + 1]) - c[j] + 2.0)

    sl_dist = round(float(np.clip(max(struct_sl_dist, 1.3 * float(atr14[j])), 9.0, 22.0)), 2)
    tp1_dist = round(1.0 * sl_dist, 2)
    tp2_dist = round(3.5 * sl_dist, 2)
    trail_usd = round(0.85 * sl_dist, 2)

    entry = round(float(c[j]), 2)
    if is_long:
        sl_price = round(entry - sl_dist, 2)
        tp1_price = round(entry + tp1_dist, 2)
        tp2_price = round(entry + tp2_dist, 2)
    else:
        sl_price = round(entry + sl_dist, 2)
        tp1_price = round(entry - tp1_dist, 2)
        tp2_price = round(entry - tp2_dist, 2)

    eq_base = max(float(account_equity), 1000.0)
    risk_budget = eq_base * (max_risk_pct / 100.0)
    risk_lot = round(float(np.clip(risk_budget / max(sl_dist * 100.0, 1.0), min_lot, max_lot)), 2)
    actual_risk_pct = round((risk_lot * sl_dist * 100.0) / eq_base * 100.0, 2)

    now_unix = int(now_dt.timestamp())
    notes = (
        f"Shock {imp_move:+.1f} USD (body {body_ratio:.0%})",
        "20-bar Struct Break + EMA50/21 aligned",
        f"Trigger: {trigger_type} post-HMR",
        f"Risk-capped {risk_lot:.2f} lot ({actual_risk_pct:.1f}% eq)",
    )
    payload = EaSignalPayload(
        signal_id=f"news_{active_cluster.cluster_key}_{uuid.uuid4().hex[:6]}",
        generated_at_unix=now_unix,
        expires_at_unix=now_unix + 600,
        bias="BULLISH" if is_long else "BEARISH",
        order_intent="MARKET_BUY" if is_long else "MARKET_SELL",
        trade_allowed=True,
        limit_price=entry,
        sl_price=sl_price,
        tp_price=tp2_price,
        tp1_price=tp1_price,
        trail_atr_usd=trail_usd,
        confidence=0.85,
        lot_scale=0.0,
        risk_lot_override=risk_lot,
        blackout_until_unix=0,
        max_hold_until_unix=now_unix + 36 * 300,
        strategy_mode="POST_NEWS",
        regime="NEWS_VOLATILE",
        reason=f"Post-News {trigger_type} | {' | '.join(notes)}"[:220],
    )
    return PostNewsSetup(
        cluster_key=active_cluster.cluster_key,
        event_titles=active_cluster.titles,
        direction="BUY" if is_long else "SELL",
        trigger_type=trigger_type,
        entry_price=entry,
        sl_price=sl_price,
        tp1_price=tp1_price,
        tp2_price=tp2_price,
        trail_usd=trail_usd,
        risk_lot=risk_lot,
        risk_pct=actual_risk_pct,
        shock_move_usd=round(imp_move, 2),
        body_ratio=round(body_ratio, 3),
        confluence_notes=notes,
        signal_payload=payload,
    )
