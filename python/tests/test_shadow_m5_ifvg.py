"""Unit tests for the isolated Phase 3 M5 IFVG read-only shadow logger."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from scripts.research_scalping import SignalCandidate
from scripts.shadow_m5_ifvg import (
    MAX_HOLD_BARS,
    ShadowEngine,
    build_report,
    evaluate_promotion_gate,
)


def _make_m5_bars(rows: list[tuple[int, float, float, float, float, float]]) -> pd.DataFrame:
    """Create minimal M5 DataFrame: (close_time, open, high, low, close, spread_pts)."""
    return pd.DataFrame(
        [
            {
                "open_time": ct - 300,
                "close_time": ct,
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "volume": 100.0,
                "spread": sp,
            }
            for ct, o, h, lo, c, sp in rows
        ]
    )


def _empty_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["open_time", "close_time", "open", "high", "low", "close", "volume", "spread"])


def _sig(
    side: str,
    entry: float,
    sl_dist: float = 5.0,
    rr: float = 2.0,
    tag: str = "A_IFVG",
    cot_wow: float = -1000.0,
) -> SignalCandidate:
    sl = entry - sl_dist if side == "LONG" else entry + sl_dist
    tp = entry + sl_dist * rr if side == "LONG" else entry - sl_dist * rr
    return SignalCandidate(
        bar_idx=0,
        side=side,  # type: ignore[arg-type]
        entry_type="LIMIT",
        entry_price=entry,
        sl_price=sl,
        tp_price=tp,
        sl_dist=sl_dist,
        rr=rr,
        ttl_bars=3,
        max_hold_bars=MAX_HOLD_BARS,
        tag=tag,
        in_kz=True,
        h1_trend="BEARISH" if side == "SHORT" else "BULLISH",
        h1_pd=0.6 if side == "SHORT" else 0.4,
        cot_mm_net=100000.0,
        cot_mm_wow=cot_wow,
        cot_mm_z52=0.0,
    )


def _read_rows(db_path: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute("SELECT * FROM shadow_signals ORDER BY id ASC").fetchall()
    finally:
        conn.close()


def test_long_pending_fill_and_tp_on_bid(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    eng = ShadowEngine(db_path=db, symbol="XAUUSDm", point=0.001)
    t0 = 1_798_000_200  # inside London/NY check doesn't affect injected detector

    # Bar 0: insert LONG LIMIT @ 3500.00, SL=3495.00, TP=3510.00
    b0 = _make_m5_bars([(t0, 3502.0, 3503.0, 3501.0, 3502.5, 300.0)])
    eng.process_closed_bar_snapshot(
        b0, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.30,
        signal_detector=lambda _: [_sig("LONG", 3500.0, sl_dist=5.0, rr=2.0, cot_wow=500.0)],
    )
    rows = _read_rows(db)
    assert len(rows) == 1 and rows[0]["status"] == "PENDING" and rows[0]["cot_aligned"] == 1

    # Bar 1: Bid low drops to 3499.75 -> NOT <= 3500.00 - 0.30 (3499.70), stays PENDING
    b1 = _make_m5_bars([(t0, 3502.0, 3503.0, 3501.0, 3502.5, 300.0), (t0 + 300, 3502.0, 3502.0, 3499.75, 3500.5, 300.0)])
    eng.process_closed_bar_snapshot(b1, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.30, signal_detector=lambda _: [])
    assert _read_rows(db)[0]["status"] == "PENDING"

    # Bar 2: Bid low hits 3499.60 (<= 3499.70) AND high hits 3512.0 -> fills OPEN only (no same-bar TP!)
    b2 = _make_m5_bars([
        (t0, 3502.0, 3503.0, 3501.0, 3502.5, 300.0),
        (t0 + 300, 3502.0, 3502.0, 3499.75, 3500.5, 300.0),
        (t0 + 600, 3500.5, 3512.0, 3499.60, 3505.0, 300.0),
    ])
    eng.process_closed_bar_snapshot(b2, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.30, signal_detector=lambda _: [])
    r = _read_rows(db)[0]
    assert r["status"] == "OPEN" and r["fill_price"] == 3500.0

    # Bar 3: Bid high hits 3510.0 -> TP hit
    b3 = pd.concat([b2, _make_m5_bars([(t0 + 900, 3505.0, 3510.2, 3504.0, 3509.5, 300.0)])], ignore_index=True)
    eng.process_closed_bar_snapshot(b3, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.30, signal_detector=lambda _: [])
    r = _read_rows(db)[0]
    assert r["status"] == "CLOSED" and r["exit_reason"] == "TP" and r["net_usd"] == 10.0 and r["r_mult"] == 2.0


def test_short_exit_checks_ask_with_spread_and_sl_wins_ties(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    eng = ShadowEngine(db_path=db, symbol="XAUUSDm", point=0.001)
    t0 = 1_798_000_200

    # SHORT LIMIT @ 3500.00, SL=3505.00 (Ask), TP=3490.00 (Ask)
    b0 = _make_m5_bars([(t0, 3498.0, 3499.0, 3497.0, 3498.5, 400.0)])
    eng.process_closed_bar_snapshot(
        b0, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.40,
        signal_detector=lambda _: [_sig("SHORT", 3500.0, sl_dist=5.0, rr=2.0, cot_wow=-250.0)],
    )
    # Bar 1: Bid high hits 3500.02 (>= 3500.01) -> fills SHORT OPEN
    b1 = pd.concat([b0, _make_m5_bars([(t0 + 300, 3499.0, 3500.02, 3498.0, 3499.0, 400.0)])], ignore_index=True)
    eng.process_closed_bar_snapshot(b1, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.40, signal_detector=lambda _: [])
    assert _read_rows(db)[0]["status"] == "OPEN"

    # Bar 2: Bid high=3504.70, spread=$0.40 => Ask=3505.10 >= SL(3505.0) AND Bid low=3489.0 => Ask=3489.40 <= TP
    # SL must win the tie!
    b2 = pd.concat([b1, _make_m5_bars([(t0 + 600, 3499.0, 3504.70, 3489.0, 3495.0, 400.0)])], ignore_index=True)
    eng.process_closed_bar_snapshot(b2, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.40, signal_detector=lambda _: [])
    r = _read_rows(db)[0]
    assert r["status"] == "CLOSED" and r["exit_reason"] == "SL" and r["net_usd"] == -5.0 and r["r_mult"] == -1.0


def test_conservative_fill_bar_sl_and_pending_expiry(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    eng = ShadowEngine(db_path=db, symbol="XAUUSDm", point=0.001)
    t0 = 1_798_000_200

    # Insert LONG LIMIT @ 3500.00 (SL=3495.0)
    b0 = _make_m5_bars([(t0, 3502.0, 3503.0, 3501.0, 3502.5, 200.0)])
    eng.process_closed_bar_snapshot(
        b0, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.20,
        signal_detector=lambda _: [_sig("LONG", 3500.0, sl_dist=5.0)],
    )
    # Next bar fills AND breaches SL on fill bar -> immediate CLOSED (SL)
    b1 = pd.concat([b0, _make_m5_bars([(t0 + 300, 3502.0, 3515.0, 3494.5, 3512.0, 200.0)])], ignore_index=True)
    eng.process_closed_bar_snapshot(b1, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.20, signal_detector=lambda _: [])
    r = _read_rows(db)[0]
    assert r["status"] == "CLOSED" and r["exit_reason"] == "SL" and r["bars_held"] == 0

    # Now insert another LONG LIMIT @ 3490.00 and wait 3 unfilled bars -> EXPIRED
    eng.process_closed_bar_snapshot(
        pd.concat([b1, _make_m5_bars([(t0 + 600, 3512.0, 3513.0, 3511.0, 3512.0, 200.0)])], ignore_index=True),
        _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.20,
        signal_detector=lambda _: [_sig("LONG", 3490.0, sl_dist=5.0)],
    )
    bars = pd.concat([b1, _make_m5_bars([(t0 + 600, 3512.0, 3513.0, 3511.0, 3512.0, 200.0)])], ignore_index=True)
    for step in range(1, 4):
        bars = pd.concat([bars, _make_m5_bars([(t0 + 600 + step * 300, 3512.0, 3513.0, 3511.0, 3512.0, 200.0)])], ignore_index=True)
        eng.process_closed_bar_snapshot(bars, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.20, signal_detector=lambda _: [])
    assert _read_rows(db)[1]["status"] == "EXPIRED" and _read_rows(db)[1]["bars_waited"] == 3


def test_time_stop_at_20_bars_and_idempotent_restart(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    eng = ShadowEngine(db_path=db, symbol="XAUUSDm", point=0.001)
    t0 = 1_798_000_200

    b0 = _make_m5_bars([(t0, 3502.0, 3503.0, 3501.0, 3502.5, 200.0)])
    eng.process_closed_bar_snapshot(
        b0, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.20,
        signal_detector=lambda _: [_sig("LONG", 3500.0, sl_dist=10.0, rr=2.0)],
    )
    # Re-feeding exact same snapshot is idempotent (no duplicate signal)
    res_dup = eng.process_closed_bar_snapshot(
        b0, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.20,
        signal_detector=lambda _: [_sig("LONG", 3500.0, sl_dist=10.0, rr=2.0)],
    )
    assert res_dup["skipped_idempotent"] is True
    assert len(_read_rows(db)) == 1

    # Fill on bar 1
    bars = pd.concat([b0, _make_m5_bars([(t0 + 300, 3501.0, 3501.5, 3499.5, 3501.0, 200.0)])], ignore_index=True)
    eng.process_closed_bar_snapshot(bars, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.20, signal_detector=lambda _: [])
    assert _read_rows(db)[0]["status"] == "OPEN"

    # Advance 20 quiet bars -> closes TIME on bar 20 at close=3503.0
    for k in range(1, MAX_HOLD_BARS + 1):
        bars = pd.concat([bars, _make_m5_bars([(t0 + 300 + k * 300, 3501.0, 3504.0, 3498.0, 3503.0, 200.0)])], ignore_index=True)
        eng.process_closed_bar_snapshot(bars, _empty_df(), _empty_df(), pd.DataFrame(), live_spread_usd=0.20, signal_detector=lambda _: [])
    r = _read_rows(db)[0]
    assert r["status"] == "CLOSED" and r["exit_reason"] == "TIME" and r["bars_held"] == MAX_HOLD_BARS and r["net_usd"] == 3.0


def test_report_non_overlapping_and_promotion_gates(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    ShadowEngine(db_path=db, symbol="XAUUSDm", point=0.001)
    conn = sqlite3.connect(str(db))
    # Insert 2 overlapping SHORT closes (only first should count) + 1 non-overlapping SHORT win
    conn.executemany(
        """
        INSERT INTO shadow_signals (
            symbol, sig_close_time, side, tag, session,
            entry_limit, sl_price, tp_price, sl_dist, rr, signal_spread_usd,
            h1_trend, h1_pd, cot_mm_net, cot_mm_wow, cot_mm_z52, cot_aligned,
            status, bars_waited, bars_held,
            fill_time, fill_price, fill_spread_usd, exit_time, exit_price, exit_spread_usd,
            exit_reason, net_usd, r_mult
        ) VALUES ('XAUUSDm', ?, ?, 'A_IFVG', 'LONDON', 3500, 3505, 3490, 5, 2, 0.3,
                  'BEARISH', 0.5, 100000, -500, 0.0, 1, 'CLOSED', 1, 2,
                  ?, 3500, 0.3, ?, 3490, 0.3, 'TP', ?, ?)
        """,
        [
            (1000, "SHORT", 1300, 2000, 10.0, 2.0),
            (1300, "SHORT", 1600, 2200, -5.0, -1.0),  # overlaps first (1600 < 2000)
            (2500, "SHORT", 2800, 3500, 10.0, 2.0),
        ],
    )
    conn.commit()
    conn.close()

    rep = build_report(db)
    assert rep["slices"]["SHORT_ONLY_KZ"]["n"] == 2
    assert rep["slices"]["SHORT_ONLY_KZ"]["n_raw_closed"] == 3
    assert rep["gate"]["status"] == "COLLECTING"

    g_pass = evaluate_promotion_gate(
        {"n": 80, "pf": 1.2},
        {"n": 60, "pf": 1.40, "mean_r": 0.15},
        {"n": 20, "pf": 0.90},
    )
    assert g_pass["status"] == "PASS"

    g_fail = evaluate_promotion_gate(
        {"n": 80, "pf": 1.0},
        {"n": 60, "pf": 1.10, "mean_r": 0.05},
        {"n": 20, "pf": 0.95},
    )
    assert g_fail["status"] == "FAIL"
