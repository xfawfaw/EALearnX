"""Unit tests for Post-News Battle Plan & High-Confluence Continuation engine."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.src.news_trader import (
    evaluate_post_news_setup,
    find_upcoming_news_cluster,
    format_news_battle_plan_html,
    group_high_impact_clusters,
)
from python.src.schemas import CalendarEvent


def _make_news_m5_df(
    event_dt: datetime,
    *,
    shock_move: float = -22.0,
    wick_only: bool = False,
    pullback_confirm: bool = True,
) -> pd.DataFrame:
    """Build 70 closed M5 bars around event_dt with controlled pre-ATR, shock, and pullback."""
    start_dt = event_dt - timedelta(minutes=5 * 60)
    rows = []
    px = 3800.0
    for idx in range(60):
        t = int((start_dt + timedelta(minutes=5 * idx)).timestamp())
        o = px
        c = px + (0.4 if idx % 2 == 0 else -0.4)
        rows.append({"t": t, "o": o, "h": max(o, c) + 1.2, "l": min(o, c) - 1.2, "c": c, "v": 100})
        px = c

    # Bar 60 & 61: 10-minute news release shock (event_dt and event_dt+5m)
    t60 = int(event_dt.timestamp())
    t61 = int((event_dt + timedelta(minutes=5)).timestamp())
    if wick_only:
        rows.append({"t": t60, "o": 3800.0, "h": 3805.0, "l": 3760.0, "c": 3795.0, "v": 900})
        rows.append({"t": t61, "o": 3795.0, "h": 3802.0, "l": 3762.0, "c": 3785.0, "v": 800})
    else:
        half = shock_move / 2.0
        rows.append({"t": t60, "o": 3800.0, "h": max(3800.0, 3800.0 + half) + 0.5, "l": min(3800.0, 3800.0 + half) - 0.5, "c": 3800.0 + half, "v": 900})
        rows.append({"t": t61, "o": 3800.0 + half, "h": max(3800.0 + half, 3800.0 + shock_move) + 0.5, "l": min(3800.0 + half, 3800.0 + shock_move) - 0.5, "c": 3800.0 + shock_move, "v": 950})

    # Bar 62 (T+10m..T+15m): 40% pullback + bearish confirmation close
    t62 = int((event_dt + timedelta(minutes=10)).timestamp())
    if pullback_confirm and shock_move < 0:
        # Imp low = 3777.5, imp high = 3800.5 -> 40% bounce ~ 3786.7, close bearish at 3781.0
        rows.append({"t": t62, "o": 3785.0, "h": 3787.0, "l": 3780.0, "c": 3781.0, "v": 500})
    else:
        rows.append({"t": t62, "o": 3780.0, "h": 3799.0, "l": 3779.0, "c": 3798.0, "v": 500})
    return pd.DataFrame(rows)


def test_cluster_grouping_and_followup_guard_and_battle_plan() -> None:
    cpi_t = datetime(2026, 12, 10, 13, 30, tzinfo=timezone.utc)
    fomc_t = datetime(2026, 12, 9, 19, 0, tzinfo=timezone.utc)
    fomc_pc = datetime(2026, 12, 9, 19, 30, tzinfo=timezone.utc)
    events = [
        CalendarEvent(title="FOMC Statement", country="USD", impact="High", event_time_utc=fomc_t),
        CalendarEvent(title="FOMC Press Conference", country="USD", impact="High", event_time_utc=fomc_pc),
        CalendarEvent(title="Core CPI m/m", country="USD", impact="High", event_time_utc=cpi_t, forecast="0.2%", previous="0.3%"),
        CalendarEvent(title="CPI y/y", country="USD", impact="High", event_time_utc=cpi_t, forecast="3.7%", previous="3.7%"),
    ]
    clusters = group_high_impact_clusters(events)
    assert len(clusters) == 3
    assert clusters[0].has_followup_within_45m is True  # FOMC Statement before Press Conf
    assert clusters[2].titles == ("Core CPI m/m", "CPI y/y")
    assert clusters[2].has_followup_within_45m is False

    upcoming = find_upcoming_news_cluster(events, cpi_t - timedelta(minutes=25), lead_minutes=35)
    assert upcoming is not None
    html_card = format_news_battle_plan_html(upcoming)
    assert "20:30 WIB" in html_card
    assert "Core CPI m/m" in html_card
    assert "Fc 0.2%" in html_card
    assert "20:15–20:40 WIB" in html_card


def test_evaluate_post_news_setup_fires_and_enforces_gates() -> None:
    ev_t = datetime(2026, 12, 10, 13, 30, tzinfo=timezone.utc)
    events = [CalendarEvent(title="CPI m/m", country="USD", impact="High", event_time_utc=ev_t, forecast="-0.1%", previous="0.4%")]

    df_ok = _make_news_m5_df(ev_t, shock_move=-22.0, wick_only=False, pullback_confirm=True)
    setup = evaluate_post_news_setup(
        df_ok,
        events,
        ev_t + timedelta(minutes=15),
        account_equity=5000.0,
        spread_usd=0.25,
        max_risk_pct=6.0,
    )
    assert setup is not None
    assert setup.direction == "SELL"
    assert setup.trigger_type == "PULLBACK"
    assert setup.risk_pct <= 6.1
    assert 0.10 <= setup.risk_lot <= 0.36
    assert setup.signal_payload.risk_lot_override == setup.risk_lot
    assert setup.signal_payload.sl_price > setup.entry_price > setup.tp1_price > setup.tp2_price

    # Wide spread blocked
    assert evaluate_post_news_setup(df_ok, events, ev_t + timedelta(minutes=15), account_equity=5000.0, spread_usd=0.90) is None
    # Inside HMR blackout (<10m) blocked
    assert evaluate_post_news_setup(df_ok, events, ev_t + timedelta(minutes=5), account_equity=5000.0, spread_usd=0.25) is None
    # Weak shock (<$14) blocked
    df_weak = _make_news_m5_df(ev_t, shock_move=-10.0)
    assert evaluate_post_news_setup(df_weak, events, ev_t + timedelta(minutes=15), account_equity=5000.0, spread_usd=0.25) is None
    # Wick-rejection chop (body < 0.55) blocked
    df_wick = _make_news_m5_df(ev_t, wick_only=True)
    assert evaluate_post_news_setup(df_wick, events, ev_t + timedelta(minutes=15), account_equity=5000.0, spread_usd=0.25) is None
