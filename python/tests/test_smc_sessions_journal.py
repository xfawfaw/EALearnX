"""Unit tests for deterministic SMC, trading session kill-zones, and SQLite journal."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.src.journal import TradeJournal
from python.src.schemas import (
    AiTradeDecision,
    AnalysisReport,
    EaClosedDeal,
    EaPosition,
    EaSignalPayload,
    MarketContext,
    OhlcvBar,
    SessionStatus,
)
from python.src.sessions import evaluate_session
from python.src.smc import build_smc_snapshot, find_unmitigated_fvgs


def _make_bars(prices: list[tuple[float, float, float, float]], start_t: int = 1760000000, step: int = 3600) -> list[OhlcvBar]:
    return [
        OhlcvBar(t=start_t + i * step, o=o, h=h, l=l, c=c, v=1000)
        for i, (o, h, l, c) in enumerate(prices)
    ]


def test_session_killzones_and_blocks() -> None:
    # Wednesday 08:30 UTC -> London Kill Zone
    london = evaluate_session(datetime(2026, 11, 11, 8, 30, tzinfo=timezone.utc))
    assert london.in_killzone is True
    assert london.market_open is True
    assert london.session_name == "LONDON_KILLZONE"

    # Wednesday 13:30 UTC -> NY / London-NY Overlap
    ny = evaluate_session(datetime(2026, 11, 11, 13, 30, tzinfo=timezone.utc))
    assert ny.in_killzone is True
    assert ny.session_name == "NY_OVERLAP_KILLZONE"

    # Wednesday 18:30 UTC (01:30 WIB) -> Still inside extended NY Overlap Kill Zone
    ny_ext = evaluate_session(datetime(2026, 11, 11, 18, 30, tzinfo=timezone.utc))
    assert ny_ext.in_killzone is True
    assert ny_ext.session_name == "NY_OVERLAP_KILLZONE"

    # Wednesday 19:30 UTC (02:30 WIB) -> Late NY Session (outside kill zone)
    ny_late = evaluate_session(datetime(2026, 11, 11, 19, 30, tzinfo=timezone.utc))
    assert ny_late.in_killzone is False
    assert ny_late.session_name == "NY_LATE_SESSION"

    # Friday 14:55 UTC (21:55 WIB) -> Still inside NY Overlap Kill Zone
    fri_ok = evaluate_session(datetime(2026, 11, 13, 14, 55, tzinfo=timezone.utc))
    assert fri_ok.in_killzone is True
    assert fri_ok.session_name == "NY_OVERLAP_KILLZONE"

    # Friday >= 15:00 UTC (22:00 WIB) -> Friday late guard blocks new entries
    fri_cut = evaluate_session(datetime(2026, 11, 13, 15, 0, tzinfo=timezone.utc))
    assert fri_cut.in_killzone is False
    assert fri_cut.market_open is True
    assert fri_cut.session_name == "FRIDAY_LATE_GUARD"

    # Friday 19:00 UTC -> Friday late guard remains outside kill zone
    fri_late = evaluate_session(datetime(2026, 11, 13, 19, 0, tzinfo=timezone.utc))
    assert fri_late.in_killzone is False
    assert fri_late.session_name == "FRIDAY_LATE_GUARD"

    # Wednesday 02:00 UTC -> Asian Session (outside kill zone)
    asian = evaluate_session(datetime(2026, 11, 11, 2, 0, tzinfo=timezone.utc))
    assert asian.in_killzone is False
    assert asian.market_open is True
    assert asian.session_name == "ASIAN_SESSION"

    # Wednesday 21:30 UTC -> Daily Rollover block
    roll = evaluate_session(datetime(2026, 11, 11, 21, 30, tzinfo=timezone.utc))
    assert roll.in_killzone is False
    assert roll.session_name == "DAILY_ROLLOVER"

    # Saturday -> Weekend closed
    sat = evaluate_session(datetime(2026, 11, 14, 12, 0, tzinfo=timezone.utc))
    assert sat.market_open is False
    assert sat.in_killzone is False


def test_smc_detects_bullish_structure_ob_and_fvg() -> None:
    # Construct bullish impulse leaving an unmitigated bullish OB and FVG below 2660
    bars_h1 = _make_bars([
        (2620, 2623, 2618, 2621),
        (2621, 2626, 2620, 2625),
        (2625, 2630, 2624, 2628),  # Swing high ~2630
        (2628, 2629, 2622, 2623),
        (2623, 2625, 2619, 2620),  # Swing low ~2619
        (2620, 2624, 2619, 2622),
        (2622, 2624, 2620, 2621),  # Bearish OB candle [2620-2624]
        (2621, 2636, 2621, 2635),  # Strong bullish displacement
        (2635, 2648, 2628, 2646),  # Leaves Bullish FVG [2624 - 2628]
        (2646, 2655, 2644, 2653),
        (2653, 2660, 2650, 2658),
    ])
    bull_fvg, _ = find_unmitigated_fvgs(bars_h1, "H1", current_price=2658.0, min_gap_usd=0.5)
    assert len(bull_fvg) >= 1
    assert any(z.low == 2624.0 and z.high == 2628.0 for z in bull_fvg)

    market = MarketContext(
        updated_at_unix=1760000000,
        symbol="XAUUSDm",
        bid=2657.8,
        ask=2658.1,
        spread_usd=0.3,
        atr_h1_14=8.0,
        h4_bars=bars_h1,
        h1_bars=bars_h1,
        m15_bars=bars_h1,
    )
    smc = build_smc_snapshot(market)
    assert smc.h1.trend == "BULLISH"
    assert len(smc.bullish_obs) >= 1
    assert smc.anchored_buy_limit is not None
    assert smc.anchored_buy_limit.entry < 2658.0
    assert smc.anchored_buy_limit.sl < smc.anchored_buy_limit.entry < smc.anchored_buy_limit.tp


def test_journal_records_signals_and_trade_lifecycle(tmp_path: Path) -> None:
    journal = TradeJournal(tmp_path / "journal.db")
    dec = AiTradeDecision(
        bias="BULLISH",
        macro_summary="Macro",
        news_sentiment_score=0.45,
        news_sentiment_summary="Positive",
        technical_summary="H1 OB",
        order_intent="BUY_LIMIT",
        limit_price=2640.0,
        sl_price=2630.0,
        tp_price=2660.0,
        confidence=0.82,
        reason="Test setup",
    )
    sig = EaSignalPayload(
        signal_id="sig_abc",
        generated_at_unix=100,
        expires_at_unix=200,
        bias="BULLISH",
        order_intent="BUY_LIMIT",
        trade_allowed=True,
        limit_price=2640.0,
        sl_price=2630.0,
        tp_price=2660.0,
        confidence=0.82,
    )
    report = AnalysisReport(
        decision=dec,
        signal=sig,
        hmr_blackout_active=False,
        session_status=SessionStatus(
            session_name="NY_OVERLAP_KILLZONE", in_killzone=True, market_open=True, reason="NY"
        ),
        confluence_score=5,
        validation_note="OK",
    )
    journal.record_analysis(report)

    pos = EaPosition(
        ticket=9001,
        type="BUY",
        volume=0.10,
        open_price=2640.0,
        sl=2640.25,
        tp=2660.0,
        profit=42.50,
        be_applied=True,
    )
    journal.upsert_open_position("XAUUSDm", pos)
    journal.mark_position_closed(9001)

    stats = journal.get_stats()
    assert stats.total_analyses == 1
    assert stats.actionable_signals == 1
    assert stats.trades_closed == 1
    assert stats.be_triggered_count == 1
    assert stats.wins == 1
    assert stats.win_rate_pct == 100.0
    assert stats.net_realized_pnl == 42.50

    learning_txt = journal.format_learning_context()
    assert "1W/0L (100.0%)" in learning_txt
    assert "BUY: 1/1 wins" in learning_txt
    assert "#9001 BUY" in learning_txt
    assert "BUY_LIMIT (BULLISH)" in learning_txt

    # Reconcile MT5 exact deal history (updating #9001 and inserting fast-closed #9002 loss)
    journal.sync_closed_deals(
        "XAUUSDm",
        [
            EaClosedDeal(pos_id=9001, side="BUY", volume=0.10, close_price=2645.0, net_pnl=50.0, closed_at=1760000100),
            EaClosedDeal(pos_id=9002, side="SELL", volume=0.10, close_price=2646.0, net_pnl=-20.0, closed_at=1760000200),
        ],
    )
    updated_stats = journal.get_stats()
    assert updated_stats.trades_closed == 2
    assert updated_stats.wins == 1
    assert updated_stats.losses == 1
    assert updated_stats.net_realized_pnl == 30.0
    assert updated_stats.profit_factor == 2.5


def test_sync_closed_deals_sums_partial_tp_legs_and_ignores_active_ticket(tmp_path: Path) -> None:
    from python.src.schemas import EaClosedDeal

    journal = TradeJournal(tmp_path / "journal.db")
    pos = EaPosition(
        ticket=4812173299,
        type="SELL",
        volume=0.16,
        open_price=3656.88,
        sl=3671.66,
        tp=3607.33,
        profit=120.0,
        be_applied=True,
    )
    journal.upsert_open_position("XAUUSDc", pos)

    # While runner leg is still active, partial TP1 deal must NOT mark trade CLOSED
    tp1_deal = EaClosedDeal(
        pos_id=4812173299, side="SELL", volume=0.08, close_price=3641.55, net_pnl=122.60, closed_at=1000
    )
    journal.sync_closed_deals("XAUUSDc", [tp1_deal], active_tickets={4812173299})
    assert journal.get_stats().trades_closed == 0

    # Once runner closes too, both partial deals sum into exact total realized PnL (489.20)
    runner_deal = EaClosedDeal(
        pos_id=4812173299, side="SELL", volume=0.08, close_price=3611.05, net_pnl=366.60, closed_at=2000
    )
    journal.sync_closed_deals("XAUUSDc", [runner_deal, tp1_deal], active_tickets=set())
    stats = journal.get_stats()
    assert stats.trades_closed == 1
    assert round(stats.net_realized_pnl, 2) == 489.20


def test_journal_attributes_signal_slippage_and_side_stats(tmp_path: Path) -> None:
    from python.src.schemas import EaClosedDeal, MlPrediction

    journal = TradeJournal(tmp_path / "journal.db")
    pred = MlPrediction(
        mode="INTRADAY_MODE",
        bar_time_unix=1796700000,
        timeframe="M5",
        regime="VOLATILE",
        regime_probs={"TRENDING": 0.2, "RANGING": 0.2, "VOLATILE": 0.6},
        prob_long=0.52,
        prob_short=0.31,
        threshold=0.41,
        order_intent="MARKET_BUY",
        confidence=52,
        entry_price=3750.00,
        sl_price=3740.00,
        tp_price=3780.00,
        reason="Test attribution",
        verified_for_live=True,
    )
    sig = EaSignalPayload(
        signal_id="ml_intraday_mode_1796700000_ab12cd",
        generated_at_unix=1796700001,
        expires_at_unix=1796700301,
        bias="BULLISH",
        order_intent="MARKET_BUY",
        trade_allowed=True,
        limit_price=3750.00,
        sl_price=3740.00,
        tp_price=3780.00,
        confidence=0.52,
        reason="Test attribution",
    )
    journal.record_ml_signal(pred, sig, "NY_OVERLAP_KILLZONE")

    # EA comment carries "LX_" + last 14 chars of signal_id
    pos = EaPosition(
        ticket=777001,
        type="BUY",
        volume=0.40,
        open_price=3750.45,
        sl=3740.45,
        tp=3780.45,
        profit=10.0,
        be_applied=False,
        comment="LX_700000_ab12cd",
    )
    journal.upsert_open_position("XAUUSDc", pos)
    journal.sync_closed_deals(
        "XAUUSDc",
        [EaClosedDeal(pos_id=777001, side="BUY", volume=0.40, close_price=3765.00, net_pnl=320.0, closed_at=1796701000)],
        active_tickets=set(),
    )

    stats = journal.get_stats()
    assert stats.buy_wins == 1
    assert stats.buy_losses == 0
    assert stats.sell_wins == 0
    assert stats.avg_slippage_usd == 0.45


def test_macro_context_ote_second_bottom_and_journal_shadow(tmp_path: Path) -> None:
    import sqlite3
    from python.src.schemas import MlPrediction
    from python.src.smc import compute_macro_context, format_smc_summary

    # Construct rising D1 bars with swing highs/lows (BULLISH) and H4 bars with a recent sweep below prior low (2ndBtm) inside BUY_OTE
    d1_bars = _make_bars(
        [
            (3500, 3510, 3495, 3508),
            (3508, 3520, 3505, 3518),
            (3518, 3530, 3512, 3525),  # Swing high 1
            (3525, 3526, 3510, 3512),
            (3512, 3515, 3502, 3506),  # Swing low 1
            (3506, 3522, 3505, 3520),
            (3520, 3540, 3518, 3538),
            (3538, 3555, 3535, 3550),  # Swing high 2
            (3550, 3552, 3530, 3532),
            (3532, 3536, 3522, 3528),  # Swing low 2 (HL)
            (3528, 3548, 3526, 3545),
            (3545, 3570, 3542, 3566),  # BOS_UP
        ],
        step=86400,
    )
    h4_bars = _make_bars(
        [
            (3600, 3610, 3595, 3608),
            (3608, 3620, 3605, 3618),
            (3618, 3640, 3615, 3635),  # swing high 3640
            (3635, 3638, 3602, 3605),
            (3605, 3612, 3590, 3600),  # prior swing low 3590
            (3600, 3615, 3598, 3610),
            (3610, 3614, 3596, 3604),
            (3604, 3612, 3586, 3599),  # sweeps 3590 low and closes back above -> 2ndBtm
        ],
        step=14400,
    )
    macro = compute_macro_context(h4_bars, d1_bars, current_price=3599.0)
    assert macro.d1_trend == "BULLISH"
    assert macro.d1_ema_bias == "BULLISH"
    assert macro.h4_ote_side == "BUY_OTE"
    assert macro.h4_second_bottom is True
    assert macro.h4_ote_low < macro.h4_ote_high

    mkt = MarketContext(
        updated_at_unix=1760000000,
        symbol="XAUUSDc",
        bid=3598.9,
        ask=3599.1,
        spread_usd=0.2,
        atr_h1_14=10.0,
        h4_bars=h4_bars,
        h1_bars=h4_bars,
        m15_bars=h4_bars,
    )
    snap = build_smc_snapshot(mkt, d1_bars=d1_bars)
    assert snap.d1 is not None
    assert snap.macro is not None
    summary = format_smc_summary(snap)
    assert "Macro=" in summary
    assert "2ndBtm" in summary

    # Verify idempotent migration on a legacy signals table lacking macro_* columns
    db_file = tmp_path / "legacy_journal.db"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE signals (
            signal_id TEXT PRIMARY KEY,
            created_at INTEGER NOT NULL,
            bias TEXT NOT NULL,
            order_intent TEXT NOT NULL,
            trade_allowed INTEGER NOT NULL,
            confluence_score INTEGER NOT NULL,
            confidence REAL NOT NULL,
            sentiment_score REAL NOT NULL,
            session_name TEXT NOT NULL,
            limit_price REAL NOT NULL,
            sl_price REAL NOT NULL,
            tp_price REAL NOT NULL,
            validation_note TEXT NOT NULL
        );
        """
    )
    conn.close()

    journal = TradeJournal(db_file)
    pred = MlPrediction(
        mode="INTRADAY_MODE",
        bar_time_unix=1796700000,
        timeframe="M5",
        regime="TRENDING",
        prob_long=0.52,
        prob_short=0.31,
        threshold=0.42,
        order_intent="MARKET_BUY",
        confidence=52,
        entry_price=3599.0,
        sl_price=3589.0,
        tp_price=3625.0,
        macro_h4_trend="BULLISH",
        macro_d1_trend="BULLISH",
        macro_h4_pd=0.24,
        macro_in_ote=True,
        macro_has_sweep=True,
    )
    sig = EaSignalPayload(
        signal_id="ml_macro_shadow_1",
        generated_at_unix=1796700001,
        expires_at_unix=1796700301,
        bias="BULLISH",
        order_intent="MARKET_BUY",
        trade_allowed=True,
        limit_price=3599.0,
        sl_price=3589.0,
        tp_price=3625.0,
        confidence=0.52,
    )
    journal.record_ml_signal(pred, sig, "LONDON_KILLZONE")

    conn2 = sqlite3.connect(db_file)
    row = conn2.execute(
        "SELECT macro_h4_trend, macro_d1_trend, macro_h4_pd, macro_in_ote, macro_has_sweep FROM signals WHERE signal_id=?",
        ("ml_macro_shadow_1",),
    ).fetchone()
    conn2.close()
    assert row == ("BULLISH", "BULLISH", 0.24, 1, 1)


def test_journal_separates_ea_and_manual_sources(tmp_path: Path) -> None:
    from python.src.journal import TradeJournal
    from python.src.schemas import EaClosedDeal

    journal = TradeJournal(tmp_path / "journal_sources.db")
    journal.sync_closed_deals(
        "XAUUSDc",
        [
            EaClosedDeal(pos_id=1001, side="BUY", volume=0.40, close_price=3680.0, net_pnl=240.0, closed_at=1796800100, magic=20261114),
            EaClosedDeal(pos_id=1002, side="SELL", volume=0.20, close_price=3685.0, net_pnl=-90.0, closed_at=1796800200, magic=0),
        ],
        active_tickets=set(),
    )

    ea = journal.get_stats(source="EA")
    man = journal.get_stats(source="MANUAL")
    all_st = journal.get_stats()

    assert ea.trades_closed == 1 and ea.wins == 1 and ea.losses == 0 and ea.net_realized_pnl == 240.0
    assert man.trades_closed == 1 and man.wins == 0 and man.losses == 1 and man.net_realized_pnl == -90.0
    assert all_st.trades_closed == 2 and all_st.net_realized_pnl == 150.0

    ctx = journal.format_learning_context()
    assert "#1001" in ctx
    assert "#1002" not in ctx


def test_journal_multi_account_stats_and_listing(tmp_path: Path) -> None:
    from python.src.journal import TradeJournal
    from python.src.schemas import EaClosedDeal, EaPosition

    journal = TradeJournal(tmp_path / "journal_multi.db")
    journal.upsert_open_position(
        "XAUUSDc",
        EaPosition(ticket=1111, type="BUY", volume=0.40, open_price=3670.0, sl=3660.0, tp=3700.0, profit=50.0, be_applied=True),
        account_id="160223958",
    )
    journal.sync_closed_deals(
        "XAUUSDc",
        [EaClosedDeal(pos_id=1111, side="BUY", volume=0.40, close_price=3685.0, net_pnl=300.0, closed_at=1796800100, magic=20261114)],
        active_tickets=set(),
        account_id="160223958",
    )
    journal.sync_closed_deals(
        "XAUUSDc",
        [EaClosedDeal(pos_id=2222, side="SELL", volume=0.30, close_price=3690.0, net_pnl=-120.0, closed_at=1796800500, magic=20261114)],
        active_tickets=set(),
        account_id="443104369",
    )

    assert journal.list_accounts() == ["443104369", "160223958"]
    s1 = journal.get_stats(source="EA", account_id="160223958")
    s2 = journal.get_stats(source="EA", account_id="443104369")
    s_all = journal.get_stats(source="EA", account_id=None)
    assert s1.trades_closed == 1 and s1.net_realized_pnl == 300.0
    assert s2.trades_closed == 1 and s2.net_realized_pnl == -120.0
    assert s_all.trades_closed == 2 and s_all.net_realized_pnl == 180.0
