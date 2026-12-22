import asyncio
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from python.src.bridge import Mt5Bridge
from python.src.config import Settings
from python.src.ml_engine import MlSignalRunner
from python.src.ml_trainer import train_and_validate_mode
from python.src.schemas import CalendarEvent


def _bars(n: int = 700, step: int = 900, start: int = 1700000000) -> pd.DataFrame:
    rng = np.random.default_rng(9)
    t = start + np.arange(n) * step
    c = 3850.0 + np.cumsum(np.sin(np.arange(n) / 18.0) * 0.4 + rng.normal(0.0, 0.5, n))
    o = np.roll(c, 1)
    o[0] = c[0]
    w = np.abs(rng.normal(0.8, 0.2, n)) + 0.1
    return pd.DataFrame(
        {
            "t": t,
            "o": o,
            "h": np.maximum(o, c) + w,
            "l": np.minimum(o, c) - w,
            "c": c,
            "v": np.full(n, 200.0),
        }
    )


class _FakeFeed:
    def __init__(self, m15_df: pd.DataFrame, m5_df: pd.DataFrame) -> None:
        self.m15_df = m15_df
        self.m5_df = m5_df

    def fetch_closed_bars(self, tf: str, count: int) -> pd.DataFrame:
        src = self.m5_df if tf == "M5" else self.m15_df
        return src.tail(count).reset_index(drop=True)

    def fetch_tick_spread(self) -> tuple[float, float, float]:
        return (3850.0, 3850.24, 0.24)


class _FakeDataFeeds:
    def __init__(self, events: list[CalendarEvent] | None = None) -> None:
        self.events = events or []

    async def fetch_economic_calendar(self, force: bool = False) -> list[CalendarEvent]:
        return self.events


def test_runner_deduplicates_same_closed_bar_and_blocks_unverified_auto(tmp_path):
    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        require_killzone=False,
        ml_min_sl_usd=0.0,
    )
    m15_df = _bars(700, 900)
    m5_df = _bars(1200, 300)

    train_and_validate_mode(
        "INTRADAY_MODE",
        m5_df,
        m15_df,
        settings.ml_models_dir,
        min_pf=99.0,
        min_trades=20,
    )

    bridge = Mt5Bridge(settings.bridge_dir)
    runner = MlSignalRunner(settings, _FakeFeed(m15_df, m5_df), _FakeDataFeeds(), bridge)

    pred, sig, is_new = asyncio.run(
        runner.step_live_cycle(
            "INTRADAY_MODE",
            "auto",
            now_utc=datetime(2026, 11, 16, 13, 0, tzinfo=timezone.utc),
        )
    )
    assert is_new is True
    assert pred is not None
    assert sig is not None
    assert sig.trade_allowed is False
    assert "unverified" in sig.reason.lower()

    # Second call on exact same closed bar must not re-emit
    pred2, sig2, is_new2 = asyncio.run(
        runner.step_live_cycle(
            "INTRADAY_MODE",
            "auto",
            now_utc=datetime(2026, 11, 16, 13, 1, tzinfo=timezone.utc),
        )
    )
    assert is_new2 is False
    assert sig2 is None


def test_runner_verified_auto_emits_signal_with_max_hold_and_respects_hmr_blackout(tmp_path):
    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        require_killzone=True,
        ml_min_sl_usd=0.0,
    )
    m15_df = _bars(700, 900)
    m5_df = _bars(1400, 300)

    bundle = train_and_validate_mode(
        "INTRADAY_MODE",
        m5_df,
        m15_df,
        settings.ml_models_dir,
        min_pf=0.20,
        min_trades=1,
    )
    assert bundle.metrics.verified_for_live is True

    # Force low threshold + mock high prob prediction or verify Confirm mode writes signal
    bridge = Mt5Bridge(settings.bridge_dir)
    now_kill = datetime(2026, 11, 16, 13, 30, tzinfo=timezone.utc)  # NY overlap killzone

    # 1) Active HMR blackout must block execution
    blackout_event = CalendarEvent(
        title="US CPI",
        country="USD",
        impact="High",
        event_time_utc=now_kill,
    )
    runner_blk = MlSignalRunner(
        settings,
        _FakeFeed(m15_df, m5_df),
        _FakeDataFeeds([blackout_event]),
        bridge,
    )
    assert runner_blk.is_mode_verified("INTRADAY_MODE") is True
    _, sig_blk, is_new = asyncio.run(
        runner_blk.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill)
    )
    assert is_new is True
    assert sig_blk is not None
    assert sig_blk.trade_allowed is False
    assert sig_blk.blackout_until_unix > int(now_kill.timestamp())

    # 2) In confirm mode, signal payload is written to bridge with trade_allowed=False
    runner_cfg = MlSignalRunner(settings, _FakeFeed(m15_df, m5_df), _FakeDataFeeds(), bridge)
    pred, sig_cfg, is_new_cfg = asyncio.run(
        runner_cfg.step_live_cycle("INTRADAY_MODE", "confirm", now_utc=now_kill)
    )
    assert is_new_cfg is True
    assert pred is not None
    assert sig_cfg is not None
    assert sig_cfg.trade_allowed is False
    assert bridge.signal_path.exists()

    # 3) Manual confirmation emits trade_allowed=True, Variant E TP1/Trail, and positive max_hold_until_unix
    pred_forced = pred.model_copy(
        update={
            "order_intent": "MARKET_BUY",
            "entry_price": 3850.24,
            "sl_price": 3846.0,
            "tp1_price": 3854.48,
            "tp_price": 3864.38,
            "trail_atr_usd": 4.24,
            "max_hold_until_unix": int(now_kill.timestamp()) + 32 * 900,
        }
    )
    sig_conf = runner_cfg.confirm_prediction(pred_forced, now_utc=now_kill)
    assert sig_conf is not None
    assert sig_conf.trade_allowed is True
    assert sig_conf.tp1_price == 3854.48
    assert sig_conf.tp_price == 3864.38
    assert sig_conf.trail_atr_usd == 4.24
    assert sig_conf.max_hold_until_unix == int(now_kill.timestamp()) + 32 * 900
    assert sig_conf.strategy_mode == "INTRADAY_MODE"


def test_runner_retrain_mode_updates_cache_and_runs_m5(tmp_path):
    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        require_killzone=False,
        ml_m15_bars=650,
        ml_m5_bars=1000,
        ml_smc_gate_enabled=False,
        ml_killzone_threshold_floor=0.0,
        ml_off_killzone_threshold_boost=0.0,
        ml_min_sl_usd=0.0,
    )
    m15_df = _bars(700, 900)
    m5_df = _bars(1200, 300)
    bridge = Mt5Bridge(settings.bridge_dir)
    runner = MlSignalRunner(settings, _FakeFeed(m15_df, m5_df), _FakeDataFeeds(), bridge)

    assert runner.get_bundle("INTRADAY_MODE") is None
    bundle = asyncio.run(runner.retrain_mode("INTRADAY_MODE", min_pf=0.1, min_trades=1))
    assert bundle.mode == "INTRADAY_MODE"
    assert runner.is_mode_verified("INTRADAY_MODE") is True

    pred, _ = runner.predict_mode("INTRADAY_MODE")
    assert pred.timeframe == "M5"
    assert pred.regime in {"TRENDING", "RANGING", "VOLATILE"}


def test_runner_blocks_when_unheld_position_open_or_spread_wide(tmp_path):
    import json
    from unittest.mock import MagicMock
    from python.src.schemas import EaPosition, EaState, MlPrediction

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        require_killzone=False,
        ml_min_sl_usd=0.0,
    )
    m15_df = _bars(700, 900)
    m5_df = _bars(1200, 300)
    train_and_validate_mode("INTRADAY_MODE", m5_df, m15_df, settings.ml_models_dir, min_pf=0.1, min_trades=1)

    class _WideOrNormalFeed(_FakeFeed):
        def __init__(self, m15, m5, spread=0.24):
            super().__init__(m15, m5)
            self._spread = spread

        def fetch_tick_spread(self):
            return (3850.0, 3850.0 + self._spread, self._spread)

    bridge = Mt5Bridge(settings.bridge_dir)
    now_kill = datetime(2026, 11, 16, 13, 30, tzinfo=timezone.utc)
    fake_pred = MlPrediction(
        mode="INTRADAY_MODE",
        bar_time_unix=int(m5_df["t"].iloc[-1]),
        timeframe="M5",
        regime="TRENDING",
        prob_long=0.72,
        prob_short=0.18,
        threshold=0.50,
        order_intent="MARKET_BUY",
        confidence=72,
        entry_price=3850.24,
        sl_price=3845.0,
        tp1_price=3855.48,
        tp_price=3867.70,
        trail_atr_usd=5.24,
        max_hold_until_unix=int(now_kill.timestamp()) + 28800,
        reason="Test bull setup",
        verified_for_live=True,
    )

    # 1. Active unheld position blocks execution
    state_unheld = EaState(
        updated_at_unix=int(now_kill.timestamp()),
        symbol="XAUUSDm",
        digits=3,
        bid=3850.0,
        ask=3850.24,
        spread_usd=0.24,
        balance=1000.0,
        equity=1000.0,
        free_margin=900.0,
        daily_pnl_usd=0.0,
        paused=False,
        daily_halt=False,
        hmr_blackout=False,
        positions=[
            EaPosition(
                ticket=9001, type="BUY", volume=0.01, open_price=3849.0,
                sl=3845.0, tp=3857.0, profit=1.0, be_applied=False, held=False,
            )
        ],
    )
    bridge._atomic_write_json(bridge.state_path, json.loads(state_unheld.model_dump_json()))

    r1 = MlSignalRunner(settings, _WideOrNormalFeed(m15_df, m5_df, 0.24), _FakeDataFeeds(), bridge)
    r1.predict_mode = MagicMock(return_value=(fake_pred, m15_df))
    _, sig_unheld, _ = asyncio.run(r1.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_unheld is not None
    assert sig_unheld.trade_allowed is False
    assert "unheld position" in sig_unheld.reason.lower()

    # 2. Risk-free unheld position #1 (be_applied=True after TP1) allows B2 pyramid Layer #2 (TP1 tightened to 1.25x ATR)
    state_be = state_unheld.model_copy(
        update={
            "positions": [
                state_unheld.positions[0].model_copy(
                    update={"be_applied": True, "sl": 3849.30, "volume": 0.01}
                )
            ]
        }
    )
    bridge._atomic_write_json(bridge.state_path, json.loads(state_be.model_dump_json()))
    r2_be = MlSignalRunner(settings, _WideOrNormalFeed(m15_df, m5_df, 0.24), _FakeDataFeeds(), bridge)
    r2_be.predict_mode = MagicMock(return_value=(fake_pred, m15_df))
    _, sig_be, _ = asyncio.run(r2_be.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_be is not None
    assert sig_be.trade_allowed is True
    assert sig_be.tp1_price == 3857.52  # 3850.24 + (1.25 / 0.90) * 5.24

    # 2a. Opposite direction signal while BE-locked BUY is open must be blocked (no counter-hedge)
    sell_pred = fake_pred.model_copy(
        update={
            "order_intent": "MARKET_SELL",
            "entry_price": 3850.0,
            "sl_price": 3855.24,
            "tp1_price": 3844.76,
            "tp_price": 3832.54,
        }
    )
    r2_opp = MlSignalRunner(settings, _WideOrNormalFeed(m15_df, m5_df, 0.24), _FakeDataFeeds(), bridge)
    r2_opp.predict_mode = MagicMock(return_value=(sell_pred, m15_df))
    _, sig_opp, _ = asyncio.run(r2_opp.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_opp is not None
    assert sig_opp.trade_allowed is False
    assert "mismatch" in sig_opp.reason.lower()

    # 2b. 4 unheld positions (even if all BE-locked) blocks Layer #5 (max 4 unheld)
    four_be = [state_be.positions[0].model_copy(update={"ticket": 9001 + k}) for k in range(4)]
    state_four = state_be.model_copy(update={"positions": four_be})
    bridge._atomic_write_json(bridge.state_path, json.loads(state_four.model_dump_json()))
    r2_four = MlSignalRunner(settings, _WideOrNormalFeed(m15_df, m5_df, 0.24), _FakeDataFeeds(), bridge)
    r2_four.predict_mode = MagicMock(return_value=(fake_pred, m15_df))
    _, sig_four, _ = asyncio.run(r2_four.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_four is not None
    assert sig_four.trade_allowed is False
    assert "max 4 unheld" in sig_four.reason.lower()

    # 2b-offkz. B2 pyramid blocked outside Kill Zone even when BE-locked
    bridge._atomic_write_json(bridge.state_path, json.loads(state_be.model_dump_json()))
    now_off_kz = datetime(2026, 11, 16, 4, 0, tzinfo=timezone.utc)
    r2_off = MlSignalRunner(settings, _WideOrNormalFeed(m15_df, m5_df, 0.24), _FakeDataFeeds(), bridge)
    r2_off.predict_mode = MagicMock(return_value=(fake_pred, m15_df))
    _, sig_off, _ = asyncio.run(r2_off.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_off_kz))
    assert sig_off is not None
    assert sig_off.trade_allowed is False
    assert "outside kill zone" in sig_off.reason.lower()

    # 2b-counter. B2 pyramid blocked on Counter-CT setup even inside Kill Zone
    ct_pred = fake_pred.model_copy(update={"smc_path": "inst_counter", "reason": "SMC OK [Counter-CT]"})
    r2_ct = MlSignalRunner(settings, _WideOrNormalFeed(m15_df, m5_df, 0.24), _FakeDataFeeds(), bridge)
    r2_ct.predict_mode = MagicMock(return_value=(ct_pred, m15_df))
    _, sig_ct, _ = asyncio.run(r2_ct.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_ct is not None
    assert sig_ct.trade_allowed is False
    assert "requires [trend]" in sig_ct.reason.lower()

    # 2c. Held-only position allows new ML trade (if spread <= 0.60)
    state_held = state_unheld.model_copy(
        update={"positions": [state_unheld.positions[0].model_copy(update={"held": True})]}
    )
    bridge._atomic_write_json(bridge.state_path, json.loads(state_held.model_dump_json()))
    r2 = MlSignalRunner(settings, _WideOrNormalFeed(m15_df, m5_df, 0.24), _FakeDataFeeds(), bridge)
    r2.predict_mode = MagicMock(return_value=(fake_pred, m15_df))
    _, sig_held, _ = asyncio.run(r2.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_held is not None
    assert sig_held.trade_allowed is True
    assert sig_held.tp1_price == 3855.48
    assert sig_held.trail_atr_usd == 5.24

    # 3. Spread > $0.60 blocks execution even with no active unheld positions
    r3 = MlSignalRunner(settings, _WideOrNormalFeed(m15_df, m5_df, 0.75), _FakeDataFeeds(), bridge)
    r3.predict_mode = MagicMock(return_value=(fake_pred, m15_df))
    _, sig_wide, _ = asyncio.run(r3.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_wide is not None
    assert sig_wide.trade_allowed is False
    assert "spread" in sig_wide.reason.lower()

    # 4. Extreme VOLATILE SL distance (> ml_max_sl_usd = $15) blocks execution
    wide_sl_pred = fake_pred.model_copy(
        update={
            "order_intent": "MARKET_SELL",
            "entry_price": 3583.81,
            "sl_price": 3602.31,  # $18.50 SL > $15.00 cap
            "tp1_price": 3565.31,
            "tp_price": 3522.14,
            "trail_atr_usd": 18.50,
        }
    )
    r4 = MlSignalRunner(settings, _WideOrNormalFeed(m15_df, m5_df, 0.20), _FakeDataFeeds(), bridge)
    r4.predict_mode = MagicMock(return_value=(wide_sl_pred, m15_df))
    _, sig_vol_cap, _ = asyncio.run(r4.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_vol_cap is not None
    assert sig_vol_cap.trade_allowed is False
    assert "volatility cap" in sig_vol_cap.reason.lower()

    # 5. MT5 EA daily_halt=True blocks auto execution cleanly
    state_halted = state_unheld.model_copy(update={"positions": [], "daily_halt": True})
    bridge._atomic_write_json(bridge.state_path, json.loads(state_halted.model_dump_json()))
    r5 = MlSignalRunner(settings, _WideOrNormalFeed(m15_df, m5_df, 0.20), _FakeDataFeeds(), bridge)
    r5.predict_mode = MagicMock(return_value=(fake_pred, m15_df))
    _, sig_halt, _ = asyncio.run(r5.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_halt is not None
    assert sig_halt.trade_allowed is False
    assert "daily loss halt" in sig_halt.reason.lower()


def _make_df(rows: list[tuple[float, float, float, float]], step: int = 900, start: int = 1790000000) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "t": [start + i * step for i in range(len(rows))],
            "o": [r[0] for r in rows],
            "h": [r[1] for r in rows],
            "l": [r[2] for r in rows],
            "c": [r[3] for r in rows],
            "v": [250.0 for _ in rows],
        }
    )


def test_v3_smc_gate_trend_midrange_and_counter_trend() -> None:
    from python.src.smc import evaluate_smc_ml_gate

    # 1) Mid-range chop (~P/D 0.46) with no Bearish OB / FVG / Sweep within 1.5*ATR -> must block SHORT
    mid_rows: list[tuple[float, float, float, float]] = [
        (3650.0 + i * 0.5, 3651.0 + i * 0.5, 3649.5 + i * 0.5, 3650.4 + i * 0.5)
        for i in range(25)
    ]
    # Clean peak at 3670.0 (bar 27), steady overlapping decline to swing low 3645.0 (bar 33), then gentle bounce to 3656.5
    mid_rows.extend([
        (3662.5, 3666.0, 3662.0, 3665.5),  # 25
        (3665.5, 3668.5, 3665.0, 3668.0),  # 26
        (3668.0, 3670.0, 3667.5, 3667.6),  # 27 swing high = 3670.0
        (3667.6, 3667.8, 3663.0, 3663.5),  # 28
        (3663.5, 3664.0, 3658.5, 3659.0),  # 29 (bearish candle -> no OB)
        (3659.0, 3659.5, 3654.0, 3654.5),  # 30
        (3654.5, 3655.0, 3649.0, 3649.5),  # 31
        (3649.5, 3650.0, 3646.5, 3647.0),  # 32
        (3647.0, 3647.5, 3645.0, 3647.2),  # 33 swing low = 3645.0
        (3647.2, 3650.0, 3647.0, 3649.5),  # 34
        (3649.5, 3652.0, 3649.0, 3651.8),  # 35
        (3651.8, 3654.2, 3651.5, 3654.0),  # 36
        (3654.0, 3656.0, 3653.8, 3655.5),  # 37
        (3655.5, 3657.0, 3655.0, 3656.5),  # 38 (close 3656.5 -> P/D = 0.46)
    ])
    mid_df = _make_df(mid_rows)
    res_mid = evaluate_smc_ml_gate("SHORT", mid_df, None, prob=0.46, opp_prob=0.38, atr_m15=2.0)
    assert res_mid.allowed is False
    assert res_mid.path == "blocked_no_zone"

    # 2) Bearish H1 trend (zigzag LH/LL) + Bearish M15 OB pullback right below OB -> must allow inst_trend
    trend_rows: list[tuple[float, float, float, float]] = [
        (3680.0 - i * 0.5, 3681.0 - i * 0.5, 3679.0 - i * 0.5, 3679.6 - i * 0.5)
        for i in range(32)
    ]
    trend_rows[24] = (3665.0, 3667.0, 3664.8, 3666.8)  # bullish candle = Bearish OB [3664.8 - 3667.0]
    trend_rows[25] = (3666.5, 3666.6, 3656.0, 3657.0)  # bearish impulse
    trend_rows[26] = (3657.0, 3657.5, 3652.0, 3653.0)
    for k in range(27, 32):
        trend_rows[k] = (3661.0 + (k - 27) * 0.6, 3662.2 + (k - 27) * 0.6, 3660.5 + (k - 27) * 0.6, 3661.8 + (k - 27) * 0.6)
    h1_bear_closes = [
        3700, 3705, 3710, 3704, 3696, 3688, 3680, 3686, 3692, 3695, 3690, 3682, 3674, 3665, 3640, 3646, 3650, 3652
    ]
    h1_bear_df = _make_df(
        [(c - 1.0, c + 1.5, c - 1.5, c) for c in h1_bear_closes],
        step=3600,
    )
    trend_df = _make_df(trend_rows)
    res_trend = evaluate_smc_ml_gate("SHORT", trend_df, h1_bear_df, prob=0.45, opp_prob=0.36, atr_m15=3.0)
    assert res_trend.allowed is True
    assert res_trend.path == "inst_trend"
    assert res_trend.h1_pd >= 0.35  # live M15 bounce (3664.2) updates h1_pd even when H1 closed low (3652)
    assert "BearOB" in res_trend.factors
    assert "NearBSL" not in res_trend.factors

    # Mid-air entry ($3.80 below BearOB, > 0.75*3.0=$2.25 and < 1.5*3.0=$4.50) must be blocked
    far_rows = list(trend_rows)
    far_rows[-1] = (3661.5, 3662.0, 3660.8, 3661.0)
    res_far = evaluate_smc_ml_gate("SHORT", _make_df(far_rows), h1_bear_df, prob=0.45, opp_prob=0.36, atr_m15=3.0)
    assert res_far.allowed is False
    assert res_far.path == "blocked_no_zone"

    # 3) Bullish HTF uptrend (HH/HL) + extreme Premium + BSL sweep at top:
    #    Dual-aligned opposing H1+M15 BULLISH blocks Counter-CT SELL;
    #    when H1 is RANGING (mixed HTF), strong margin + BSL_Sweep allows inst_counter,
    #    weak margin blocks (blocked_counter_margin), and NearBSL alone without sweep/CHoCH is blocked.
    bull_rows: list[tuple[float, float, float, float]] = [
        (3600.0 + i * 2.0, 3601.5 + i * 2.0, 3599.0 + i * 2.0, 3601.2 + i * 2.0)
        for i in range(35)
    ]
    bull_rows[29] = (3662.0, 3666.0, 3661.0, 3664.0)
    bull_rows[30] = (3664.0, 3664.5, 3658.0, 3659.0)
    bull_rows[31] = (3659.0, 3663.0, 3658.5, 3662.0)
    bull_rows[32] = (3662.0, 3668.5, 3661.5, 3664.2)  # swept 3666.0 and closed below
    bull_rows[33] = (3664.2, 3665.0, 3662.0, 3663.5)
    bull_rows[34] = (3663.5, 3664.8, 3662.8, 3664.0)
    bull_df = _make_df(bull_rows)
    h1_bull_closes = [
        3580, 3588, 3595, 3590, 3585, 3594, 3604, 3615, 3608, 3602, 3614, 3628, 3642, 3652, 3660, 3656, 3662, 3664
    ]
    h1_bull_df = _make_df(
        [(c - 1.0, c + 1.5, c - 1.5, c) for c in h1_bull_closes],
        step=3600,
    )
    m15_bull_closes = [
        3580, 3585, 3592, 3587, 3583, 3591, 3600, 3610, 3604, 3598,
        3608, 3620, 3630, 3624, 3618, 3628, 3640, 3650, 3643, 3638,
        3648, 3660, 3655, 3662, 3666, 3660, 3663, 3664, 3663, 3664,
    ]
    m15_bull_rows = [(c - 1.0, c + 1.5, c - 1.5, c) for c in m15_bull_closes]
    m15_bull_rows[27] = (3663.0, 3669.0, 3662.0, 3664.2)  # sweeps 3667.5 (bar 24 high) and closes below
    m15_dual_df = _make_df(m15_bull_rows)
    res_ct_dual = evaluate_smc_ml_gate("SHORT", m15_dual_df, h1_bull_df, prob=0.45, opp_prob=0.40, atr_m15=3.0)
    assert res_ct_dual.allowed is False
    assert res_ct_dual.path == "blocked_counter_htf"

    res_ct_ok = evaluate_smc_ml_gate("SHORT", bull_df, h1_bull_df, prob=0.45, opp_prob=0.40, atr_m15=3.0)
    assert res_ct_ok.allowed is True
    assert res_ct_ok.path == "inst_counter"
    assert "BSL_Sweep" in res_ct_ok.factors

    res_ct_weak = evaluate_smc_ml_gate("SHORT", bull_df, h1_bull_df, prob=0.41, opp_prob=0.40, atr_m15=3.0)
    assert res_ct_weak.allowed is False
    assert res_ct_weak.path == "blocked_counter_margin"

    bull_no_sweep = list(bull_rows)
    bull_no_sweep[30] = (3663.0, 3664.2, 3661.5, 3663.8)
    bull_no_sweep[32] = (3662.0, 3665.2, 3661.5, 3664.2)  # no sweep above 3666.0, NearBSL only
    res_ct_nosweep = evaluate_smc_ml_gate(
        "SHORT", _make_df(bull_no_sweep), h1_bull_df, prob=0.45, opp_prob=0.40, atr_m15=3.0
    )
    assert res_ct_nosweep.allowed is False


def test_ml_runner_adaptive_threshold_and_smc_gate_integration(tmp_path) -> None:
    from unittest.mock import patch
    from python.src.ml_trainer import TrainedBundle
    from python.src.schemas import MlMetricsSummary

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        require_killzone=False,
        ml_smc_gate_enabled=True,
        ml_off_killzone_threshold_boost=0.02,
        ml_h4_ranging_veto=False,
    )
    m15_df = _bars(350, 900)
    m5_df = _bars(500, 300)

    class _ConstProbModel:
        def __init__(self, p1: float) -> None:
            self.p1 = p1

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            n = len(X)
            return np.column_stack([np.full(n, 1.0 - self.p1), np.full(n, self.p1)])

    class _FakeRegime:
        def predict_proba_causal(self, X: np.ndarray):
            n = len(X)
            probs = np.tile(np.array([[0.2, 0.2, 0.6]]), (n, 1))
            return probs, ["VOLATILE"] * n

    def _make_runner(p_short: float) -> MlSignalRunner:
        runner = MlSignalRunner(settings, _FakeFeed(m15_df, m5_df), _FakeDataFeeds(), Mt5Bridge(settings.bridge_dir))
        runner._bundles["INTRADAY_MODE"] = TrainedBundle(
            mode="INTRADAY_MODE",
            feature_cols=[],
            regime_model=_FakeRegime(),  # type: ignore[arg-type]
            xgb_long=_ConstProbModel(0.20),
            xgb_short=_ConstProbModel(p_short),
            threshold=0.40,
            metrics=MlMetricsSummary(
                mode="INTRADAY_MODE",
                trained_at_unix=1795816809,
                oos_trades=40,
                oos_win_rate=0.65,
                oos_profit_factor=1.80,
                oos_net_pnl_usd=300.0,
                chosen_threshold=0.40,
                verified_for_live=True,
            ),
        )
        return runner

    from python.src.smc import SmcMlGateResult

    pass_gate = SmcMlGateResult(
        allowed=True, path="inst_trend", reason="SMC OK [Trend]: test", h1_trend="BEARISH", h1_pd=0.60, m15_trend="BEARISH", m15_pd=0.55, factors=("BearOB",), confluence_score=0.35
    )
    high_gate = SmcMlGateResult(
        allowed=True, path="inst_trend", reason="SMC OK [Trend]: high", h1_trend="BEARISH", h1_pd=0.72, m15_trend="BEARISH", m15_pd=0.68, factors=("BearOB", "BearFVG", "NearBSL"), confluence_score=1.0
    )
    veto_gate = SmcMlGateResult(
        allowed=False, path="blocked_no_zone", reason="SMC Veto [blocked_no_zone]: test", h1_trend="BEARISH", h1_pd=0.45, m15_trend="RANGING", m15_pd=0.36, factors=()
    )

    kz_time = datetime(2026, 11, 30, 13, 30, tzinfo=timezone.utc)   # NY Overlap Kill Zone
    off_time = datetime(2026, 11, 30, 4, 0, tzinfo=timezone.utc)   # Asian Off-Killzone

    # Case 1: Default 0.41 KZ floor + 0.02 Off-KZ boost -> 0.41 KZ / 0.43 Off-KZ
    # P(S)=0.42 passes Kill Zone (th=0.41), blocked in Asian Off-Killzone (th=0.43)
    r_mid_prob = _make_runner(0.42)
    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=pass_gate):
        pred_kz, _ = r_mid_prob.predict_mode("INTRADAY_MODE", now_utc=kz_time)
        assert pred_kz.threshold == 0.41
        assert pred_kz.order_intent == "MARKET_SELL"

        pred_off, _ = r_mid_prob.predict_mode("INTRADAY_MODE", now_utc=off_time)
        assert pred_off.threshold == 0.43
        assert pred_off.order_intent == "NONE"
        assert pred_off.lot_scale == 0.0

    # Case 2: P(S)=0.44 passes Asian Off-Killzone ML threshold (0.43), but SMC Veto blocks entry cleanly
    r_high_prob = _make_runner(0.44)
    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=veto_gate):
        pred_veto, _ = r_high_prob.predict_mode("INTRADAY_MODE", now_utc=off_time)
        assert pred_veto.threshold == 0.43
        assert pred_veto.order_intent == "NONE"
        assert "SMC Veto" in pred_veto.reason

    # Case 3: P(S)=0.44 in Asian Off-Killzone + SMC OK executes MARKET_SELL, high confluence yields larger lot_scale
    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=pass_gate):
        pred_ok, _ = r_high_prob.predict_mode("INTRADAY_MODE", now_utc=off_time)
        assert pred_ok.order_intent == "MARKET_SELL"
        assert "SMC OK" in pred_ok.reason
        assert 0.0 < pred_ok.lot_scale < 0.6

    r_top_prob = _make_runner(0.62)
    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=high_gate):
        pred_top, _ = r_top_prob.predict_mode("INTRADAY_MODE", now_utc=kz_time)
        assert pred_top.lot_scale > pred_ok.lot_scale
        assert pred_top.lot_scale >= 0.90


def test_runner_blocks_sl_below_volatility_floor(tmp_path) -> None:
    from unittest.mock import MagicMock
    from python.src.schemas import MlPrediction

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        require_killzone=True,
        ml_min_sl_usd=8.5,
        ml_max_sl_usd=15.0,
    )
    m15_df = _bars(350, 900)
    m5_df = _bars(500, 300)
    bridge = Mt5Bridge(settings.bridge_dir)
    now_kill = datetime(2026, 11, 16, 13, 30, tzinfo=timezone.utc)

    base_pred = MlPrediction(
        mode="INTRADAY_MODE",
        bar_time_unix=int(m5_df["t"].iloc[-1]),
        timeframe="M5",
        regime="VOLATILE",
        prob_long=0.62,
        prob_short=0.25,
        threshold=0.41,
        order_intent="MARKET_BUY",
        confidence=62,
        entry_price=3850.0,
        sl_price=3844.76,  # $5.24 < $8.50 floor
        tp1_price=3855.24,
        tp_price=3863.97,
        trail_atr_usd=5.24,
        max_hold_until_unix=int(now_kill.timestamp()) + 32 * 300,
        lot_scale=0.5,
        smc_path="inst_trend",
        reason="SMC OK [Trend]",
        verified_for_live=True,
    )
    r_low = MlSignalRunner(settings, _FakeFeed(m15_df, m5_df), _FakeDataFeeds(), bridge)
    r_low._bundles["INTRADAY_MODE"] = object()  # type: ignore[assignment]
    r_low.predict_mode = MagicMock(return_value=(base_pred, m5_df))
    _, sig_low, _ = asyncio.run(r_low.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_low is not None
    assert sig_low.trade_allowed is False
    assert "volatility floor" in sig_low.reason.lower()

    ok_pred = base_pred.model_copy(update={"sl_price": 3841.0, "tp1_price": 3859.0, "tp_price": 3874.0})
    r_ok = MlSignalRunner(settings, _FakeFeed(m15_df, m5_df), _FakeDataFeeds(), bridge)
    r_ok._bundles["INTRADAY_MODE"] = object()  # type: ignore[assignment]
    r_ok.predict_mode = MagicMock(return_value=(ok_pred, m5_df))
    _, sig_ok, _ = asyncio.run(r_ok.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_ok is not None
    assert sig_ok.trade_allowed is True


def test_runner_tiered_sl_floor_regime_and_prob_gates(tmp_path) -> None:
    from unittest.mock import MagicMock
    from python.src.schemas import MlPrediction

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        require_killzone=True,
        ml_min_sl_usd=8.5,
        ml_tiered_min_sl_usd=6.0,
        ml_tiered_sl_prob_boost=0.04,
        ml_max_sl_usd=15.0,
    )
    m15_df = _bars(350, 900)
    m5_df = _bars(500, 300)
    bridge = Mt5Bridge(settings.bridge_dir)
    now_kill = datetime(2026, 11, 16, 13, 30, tzinfo=timezone.utc)

    def _run_case(sl_dist: float, regime: str, prob_long: float, bar_offset: int):
        pred = MlPrediction(
            mode="INTRADAY_MODE",
            bar_time_unix=int(m5_df["t"].iloc[-1]) + bar_offset * 300,
            timeframe="M5",
            regime=regime,  # type: ignore[arg-type]
            prob_long=prob_long,
            prob_short=0.30,
            threshold=0.41,
            order_intent="MARKET_BUY",
            confidence=int(round(prob_long * 100)),
            entry_price=3685.35,
            sl_price=round(3685.35 - sl_dist, 2),
            tp1_price=round(3685.35 + sl_dist, 2),
            tp_price=round(3685.35 + 2.66 * sl_dist, 2),
            trail_atr_usd=sl_dist,
            max_hold_until_unix=int(now_kill.timestamp()) + 32 * 300,
            lot_scale=0.5,
            smc_path="inst_trend",
            reason="SMC OK [Trend]",
            verified_for_live=True,
        )
        runner = MlSignalRunner(settings, _FakeFeed(m15_df, m5_df), _FakeDataFeeds(), bridge)
        runner._bundles["INTRADAY_MODE"] = object()  # type: ignore[assignment]
        runner.predict_mode = MagicMock(return_value=(pred, m5_df))
        _, sig, _ = asyncio.run(runner.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
        return sig

    # 1. SL < $6.00 always blocked even in VOLATILE with high prob
    sig_too_tight = _run_case(5.50, "VOLATILE", 0.60, 1)
    assert sig_too_tight is not None and sig_too_tight.trade_allowed is False
    assert "volatility floor" in sig_too_tight.reason.lower()

    # 2. $6.00 <= SL < $8.50 in RANGING blocked regardless of prob
    sig_ranging = _run_case(6.50, "RANGING", 0.55, 2)
    assert sig_ranging is not None and sig_ranging.trade_allowed is False
    assert "ranging blocked" in sig_ranging.reason.lower()

    # 3. $6.00 <= SL < $8.50 in VOLATILE but P=0.44 < 0.45 (0.41 + 0.04) blocked
    sig_low_prob = _run_case(6.50, "VOLATILE", 0.44, 3)
    assert sig_low_prob is not None and sig_low_prob.trade_allowed is False
    assert "0.44 < 0.45" in sig_low_prob.reason

    # 4. $6.00 <= SL < $8.50 in VOLATILE with P=0.48 >= 0.45 allowed
    sig_ok = _run_case(6.40, "VOLATILE", 0.48, 4)
    assert sig_ok is not None and sig_ok.trade_allowed is True


def test_runner_blocks_b2_pyramid_when_manual_be_before_tp1(tmp_path) -> None:
    import json
    from unittest.mock import MagicMock
    from python.src.schemas import EaPosition, EaState, MlPrediction

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        require_killzone=True,
        ml_min_sl_usd=8.5,
        ml_max_sl_usd=15.0,
    )
    m15_df = _bars(350, 900)
    m5_df = _bars(500, 300)
    bridge = Mt5Bridge(settings.bridge_dir)
    now_kill = datetime(2026, 11, 16, 13, 30, tzinfo=timezone.utc)

    pred = MlPrediction(
        mode="INTRADAY_MODE",
        bar_time_unix=int(m5_df["t"].iloc[-1]),
        timeframe="M5",
        regime="VOLATILE",
        prob_long=0.28,
        prob_short=0.48,
        threshold=0.42,
        order_intent="MARKET_SELL",
        confidence=48,
        entry_price=3693.84,
        sl_price=3704.0,
        tp1_price=3683.68,
        tp_price=3666.0,
        trail_atr_usd=10.16,
        max_hold_until_unix=int(now_kill.timestamp()) + 32 * 300,
        lot_scale=0.5,
        smc_path="inst_trend",
        reason="SMC OK [Trend]",
        verified_for_live=True,
    )

    # Manual early BE before TP1: be_applied=True, tp1_done=False -> MUST block B2 pyramid
    state_pre_tp1 = EaState(
        updated_at_unix=int(now_kill.timestamp()),
        symbol="XAUUSDc",
        digits=3,
        bid=3693.80,
        ask=3694.00,
        spread_usd=0.20,
        balance=5000.0,
        equity=5200.0,
        free_margin=4800.0,
        daily_pnl_usd=200.0,
        paused=False,
        daily_halt=False,
        hmr_blackout=False,
        positions=[
            EaPosition(
                ticket=4904017165,
                type="SELL",
                volume=0.67,
                open_price=3698.81,
                sl=3698.51,
                tp=3665.53,
                profit=280.0,
                be_applied=True,
                tp1_done=False,
                held=False,
            )
        ],
    )
    bridge._atomic_write_json(bridge.state_path, json.loads(state_pre_tp1.model_dump_json()))
    r_block = MlSignalRunner(settings, _FakeFeed(m15_df, m5_df), _FakeDataFeeds(), bridge)
    r_block._bundles["INTRADAY_MODE"] = object()  # type: ignore[assignment]
    r_block.predict_mode = MagicMock(return_value=(pred, m5_df))
    _, sig_block, _ = asyncio.run(r_block.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_block is not None
    assert sig_block.trade_allowed is False
    assert "pre-tp1" in sig_block.reason.lower()

    # Once TP1 is done (tp1_done=True) AND BE locked -> B2 pyramid allowed
    state_post_tp1 = state_pre_tp1.model_copy(
        update={"positions": [state_pre_tp1.positions[0].model_copy(update={"tp1_done": True})]}
    )
    bridge._atomic_write_json(bridge.state_path, json.loads(state_post_tp1.model_dump_json()))
    r_allow = MlSignalRunner(settings, _FakeFeed(m15_df, m5_df), _FakeDataFeeds(), bridge)
    r_allow._bundles["INTRADAY_MODE"] = object()  # type: ignore[assignment]
    r_allow.predict_mode = MagicMock(return_value=(pred, m5_df))
    _, sig_allow, _ = asyncio.run(r_allow.step_live_cycle("INTRADAY_MODE", "auto", now_utc=now_kill))
    assert sig_allow is not None
    assert sig_allow.trade_allowed is True


def test_runner_blocks_coinflip_ml_probability_gap(tmp_path) -> None:
    from unittest.mock import patch
    from python.src.ml_regime import RegimeModel
    from python.src.ml_trainer import TrainedBundle
    from python.src.schemas import MlMetricsSummary
    from python.src.smc import SmcMlGateResult

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        ml_min_prob_gap=0.06,
        ml_ny_min_prob_gap=0.15,
        ml_h4_ranging_veto=False,
    )
    m15_df = _bars(350, 900)
    m5_df = _bars(500, 300)

    class _ConstProbModel:
        def __init__(self, p1: float) -> None:
            self.p1 = p1

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            n = len(X)
            return np.column_stack([np.full(n, 1.0 - self.p1), np.full(n, self.p1)])

    class _FakeRegime(RegimeModel):
        def __init__(self) -> None:
            pass

        def predict_proba_causal(self, X: np.ndarray):
            n = len(X)
            return np.tile(np.array([[0.1, 0.1, 0.8]]), (n, 1)), ["VOLATILE"] * n

    def _runner(p_l: float, p_s: float) -> MlSignalRunner:
        r = MlSignalRunner(settings, _FakeFeed(m15_df, m5_df), _FakeDataFeeds(), Mt5Bridge(settings.bridge_dir))
        r._bundles["INTRADAY_MODE"] = TrainedBundle(
            mode="INTRADAY_MODE",
            feature_cols=[],
            regime_model=_FakeRegime(),
            xgb_long=_ConstProbModel(p_l),
            xgb_short=_ConstProbModel(p_s),
            threshold=0.41,
            metrics=MlMetricsSummary(
                mode="INTRADAY_MODE",
                trained_at_unix=1795816809,
                oos_trades=40,
                oos_win_rate=0.65,
                oos_profit_factor=2.0,
                oos_net_pnl_usd=1000.0,
                chosen_threshold=0.41,
                verified_for_live=True,
            ),
        )
        return r

    pass_gate = SmcMlGateResult(
        allowed=True, path="inst_trend", reason="SMC OK [Trend]: test",
        h1_trend="BEARISH", h1_pd=0.60, m15_trend="BEARISH", m15_pd=0.55,
        factors=("BearFVG",), confluence_score=0.5,
    )
    london_time = datetime(2026, 11, 30, 8, 30, tzinfo=timezone.utc)
    ny_time = datetime(2026, 11, 30, 13, 30, tzinfo=timezone.utc)

    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=pass_gate):
        pred_coin, _ = _runner(0.436, 0.437).predict_mode("INTRADAY_MODE", now_utc=london_time)
        assert pred_coin.order_intent == "NONE"
        assert "gap veto" in pred_coin.reason.lower()

        pred_lon_ok, _ = _runner(0.35, 0.45).predict_mode("INTRADAY_MODE", now_utc=london_time)
        assert pred_lon_ok.order_intent == "MARKET_SELL"

        pred_ny_veto, _ = _runner(0.35, 0.45).predict_mode("INTRADAY_MODE", now_utc=ny_time)
        assert pred_ny_veto.order_intent == "NONE"
        assert "gap veto" in pred_ny_veto.reason.lower()
        assert "0.15" in pred_ny_veto.reason

        pred_ny_ok, _ = _runner(0.30, 0.46).predict_mode("INTRADAY_MODE", now_utc=ny_time)
        assert pred_ny_ok.order_intent == "MARKET_SELL"


def test_predict_mode_populates_macro_shadow_without_altering_execution(tmp_path) -> None:
    from unittest.mock import patch
    from python.src.ml_trainer import TrainedBundle
    from python.src.ml_regime import RegimeModel
    from python.src.ml_features import FEATURE_COLUMNS, REGIME_COLUMNS, compute_features
    from python.src.schemas import MlMetricsSummary
    from python.src.smc import SmcMlGateResult

    m15_df = _bars(700, 900)
    m5_df = _bars(900, 300)
    feat = compute_features(m5_df, htf_df=m15_df)
    reg = RegimeModel.fit(feat[list(REGIME_COLUMNS)].to_numpy(dtype=float), random_state=42)

    class _ConstProb:
        def __init__(self, p: float) -> None:
            self.p = p

        def predict_proba(self, X):
            return np.tile([1.0 - self.p, self.p], (len(X), 1))

    class _RaisingMacroFeed(_FakeFeed):
        def fetch_closed_bars(self, tf: str, count: int) -> pd.DataFrame:
            if tf in {"H4", "D1"}:
                raise RuntimeError(f"Unsupported {tf}")
            return super().fetch_closed_bars(tf, count)

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        ml_smc_gate_enabled=True,
        ml_min_prob_gap=0.06,
        ml_h4_ranging_veto=False,
    )
    bundle = TrainedBundle(
        mode="INTRADAY_MODE",
        feature_cols=list(FEATURE_COLUMNS) + ["p_trending", "p_ranging", "p_volatile"],
        regime_model=reg,
        xgb_long=_ConstProb(0.55),
        xgb_short=_ConstProb(0.30),
        threshold=0.41,
        metrics=MlMetricsSummary(
            mode="INTRADAY_MODE",
            trained_at_unix=1795816809,
            oos_trades=30,
            oos_win_rate=0.65,
            oos_profit_factor=2.0,
            oos_net_pnl_usd=1000.0,
            chosen_threshold=0.41,
            verified_for_live=True,
        ),
    )

    r_ok = MlSignalRunner(settings, _FakeFeed(m15_df, m5_df), _FakeDataFeeds(), Mt5Bridge(settings.bridge_dir))
    r_ok._bundles["INTRADAY_MODE"] = bundle
    r_err = MlSignalRunner(settings, _RaisingMacroFeed(m15_df, m5_df), _FakeDataFeeds(), Mt5Bridge(settings.bridge_dir))
    r_err._bundles["INTRADAY_MODE"] = bundle

    pass_gate = SmcMlGateResult(
        allowed=True, path="inst_trend", reason="SMC OK [Trend]: test",
        h1_trend="BULLISH", h1_pd=0.28, m15_trend="BULLISH", m15_pd=0.35,
        factors=("BullOB", "SSL_Sweep"), confluence_score=0.70,
    )
    kz_time = datetime(2026, 11, 30, 13, 30, tzinfo=timezone.utc)
    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=pass_gate):
        p_ok, _ = r_ok.predict_mode("INTRADAY_MODE", now_utc=kz_time)
        p_err, _ = r_err.predict_mode("INTRADAY_MODE", now_utc=kz_time)

    # Identical execution decisions regardless of macro shadow availability
    assert p_ok.order_intent == p_err.order_intent == "MARKET_BUY"
    assert p_ok.lot_scale == p_err.lot_scale
    assert p_ok.macro_h4_trend in {"BULLISH", "BEARISH", "RANGING"}
    assert p_ok.macro_d1_trend in {"BULLISH", "BEARISH", "RANGING"}
    assert p_ok.macro_in_ote is True
    assert p_ok.macro_has_sweep is True
    assert p_err.macro_h4_trend == ""


def test_p1_smc_headwind_veto_and_breaker_block() -> None:
    from python.src.smc import evaluate_smc_ml_gate

    # 1) Opposing Headwind Veto: Bearish trend + BearOB nearby, but unmitigated Bullish FVG sits $1.00 below px (< 0.50*3.0=$1.50)
    hw_rows: list[tuple[float, float, float, float]] = [
        (3680.0 - i * 0.5, 3681.0 - i * 0.5, 3679.0 - i * 0.5, 3679.6 - i * 0.5)
        for i in range(32)
    ]
    hw_rows[24] = (3665.0, 3667.0, 3664.8, 3666.8)  # Bearish OB [3664.8 - 3667.0]
    hw_rows[25] = (3666.5, 3666.6, 3656.0, 3657.0)
    hw_rows[26] = (3657.0, 3657.5, 3652.0, 3653.0)
    hw_rows[27] = (3653.0, 3656.0, 3652.5, 3655.5)  # c0.h = 3656.0
    hw_rows[28] = (3655.5, 3661.0, 3655.2, 3660.5)
    hw_rows[29] = (3660.5, 3664.5, 3660.0, 3664.0)  # c2.l = 3660.0 -> Bullish FVG [3656.0 - 3660.0]
    hw_rows[30] = (3664.0, 3664.5, 3661.0, 3661.5)
    hw_rows[31] = (3661.5, 3662.0, 3660.8, 3661.0)  # px=3661.0 -> BullFVG $1.00 below (< $1.50)
    h1_bear_closes = [
        3700, 3705, 3710, 3704, 3696, 3688, 3680, 3686, 3692, 3695, 3690, 3682, 3674, 3665, 3640, 3646, 3650, 3652
    ]
    h1_bear_df = _make_df([(c - 1.0, c + 1.5, c - 1.5, c) for c in h1_bear_closes], step=3600)
    res_hw = evaluate_smc_ml_gate("SHORT", _make_df(hw_rows), h1_bear_df, prob=0.48, opp_prob=0.35, atr_m15=3.0)
    assert res_hw.allowed is False
    assert res_hw.path == "blocked_headwind"
    res_hw_off = evaluate_smc_ml_gate(
        "SHORT", _make_df(hw_rows), h1_bear_df, prob=0.48, opp_prob=0.35, atr_m15=3.0, check_headwind=False
    )
    assert res_hw_off.path != "blocked_headwind"

    # 2) Breaker Block: Broken Bearish OB below price acts as Bullish Breaker (BullBrk)
    brk_rows: list[tuple[float, float, float, float]] = [
        (3600.0 + i * 0.8, 3601.5 + i * 0.8, 3599.5 + i * 0.8, 3601.0 + i * 0.8)
        for i in range(32)
    ]
    brk_rows[20] = (3620.0, 3622.0, 3619.5, 3621.8)  # Bearish OB [3619.5 - 3622.0]
    brk_rows[21] = (3621.5, 3621.6, 3614.0, 3614.5)  # bearish impulse >= 0.65*3.0=1.95
    brk_rows[22] = (3614.5, 3616.0, 3614.0, 3615.5)
    for k in range(23, 29):
        brk_rows[k] = (3616.0 + (k - 23) * 2.0, 3618.5 + (k - 23) * 2.0, 3615.5 + (k - 23) * 2.0, 3618.0 + (k - 23) * 2.0)
    brk_rows[29] = (3628.0, 3628.5, 3624.0, 3624.5)
    brk_rows[30] = (3624.5, 3625.0, 3622.2, 3623.0)
    brk_rows[31] = (3623.0, 3623.8, 3622.1, 3622.5)  # px=3622.5, $0.50 above Bullish Breaker [3619.5-3622.0]
    h1_bull_closes = [
        3580, 3588, 3595, 3590, 3585, 3594, 3604, 3615, 3608, 3602, 3614, 3628, 3642, 3652, 3660, 3620, 3622, 3623
    ]
    h1_bull_df = _make_df([(c - 1.0, c + 1.5, c - 1.5, c) for c in h1_bull_closes], step=3600)
    res_brk = evaluate_smc_ml_gate("LONG", _make_df(brk_rows), h1_bull_df, prob=0.48, opp_prob=0.35, atr_m15=3.0)
    assert res_brk.allowed is True
    assert "BullBrk" in res_brk.factors


def test_p0b_flash_spike_guard_blocks_extreme_tr(tmp_path) -> None:
    import asyncio
    from unittest.mock import patch
    from python.src.bridge import Mt5Bridge
    from python.src.config import Settings
    from python.src.ml_engine import MlSignalRunner
    from python.src.ml_features import FEATURE_COLUMNS, REGIME_COLUMNS, compute_features
    from python.src.ml_regime import RegimeModel
    from python.src.ml_trainer import TrainedBundle
    from python.src.schemas import MlMetricsSummary
    from python.src.smc import SmcMlGateResult

    m5_df = _bars(900, 300)
    m5_df.iloc[-1, m5_df.columns.get_loc("h")] = float(m5_df.iloc[-1]["c"]) + 80.0
    m5_df.iloc[-1, m5_df.columns.get_loc("l")] = float(m5_df.iloc[-1]["c"]) - 80.0
    m15_df = _bars(700, 900)
    feats = compute_features(m5_df, htf_df=m15_df)
    reg = RegimeModel.fit(feats[list(REGIME_COLUMNS)].to_numpy(dtype=float))

    class _ConstProb:
        def __init__(self, p: float) -> None:
            self.p = p

        def predict_proba(self, X):
            return np.tile([1.0 - self.p, self.p], (len(X), 1))

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        ml_flash_spike_atr_mult=2.8,
        ml_loss_cooldown_minutes=0,
        ml_h4_ranging_veto=False,
    )
    bundle = TrainedBundle(
        mode="INTRADAY_MODE",
        feature_cols=list(FEATURE_COLUMNS) + ["p_trending", "p_ranging", "p_volatile"],
        regime_model=reg,
        xgb_long=_ConstProb(0.55),
        xgb_short=_ConstProb(0.30),
        threshold=0.41,
        metrics=MlMetricsSummary(
            mode="INTRADAY_MODE",
            trained_at_unix=1795816809,
            oos_trades=30,
            oos_win_rate=0.65,
            oos_profit_factor=2.0,
            oos_net_pnl_usd=1000.0,
            chosen_threshold=0.41,
            verified_for_live=True,
        ),
    )
    runner = MlSignalRunner(settings, _FakeFeed(m15_df, m5_df), _FakeDataFeeds(), Mt5Bridge(settings.bridge_dir))
    runner._bundles["INTRADAY_MODE"] = bundle
    pass_gate = SmcMlGateResult(
        allowed=True, path="inst_trend", reason="SMC OK [Trend]: test",
        h1_trend="BULLISH", h1_pd=0.35, m15_trend="BULLISH", m15_pd=0.35,
        factors=("BullOB",), confluence_score=0.70,
    )
    kz_time = datetime(2026, 11, 30, 8, 30, tzinfo=timezone.utc)
    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=pass_gate):
        _, payload, emitted = asyncio.run(runner.step_live_cycle("INTRADAY_MODE", "auto", now_utc=kz_time))
    assert emitted is True
    assert payload is not None
    assert payload.trade_allowed is False
    assert "Flash spike guard" in payload.reason


def test_loss_only_same_side_cooldown(tmp_path) -> None:
    import asyncio
    from unittest.mock import patch
    from python.src.bridge import Mt5Bridge
    from python.src.config import Settings
    from python.src.ml_engine import MlSignalRunner
    from python.src.ml_features import FEATURE_COLUMNS, REGIME_COLUMNS, compute_features
    from python.src.ml_regime import RegimeModel
    from python.src.ml_trainer import TrainedBundle
    from python.src.schemas import EaClosedDeal, MlMetricsSummary
    from python.src.smc import SmcMlGateResult

    class _DealsFeed(_FakeFeed):
        def __init__(self, m15_df, m5_df, deals):
            super().__init__(m15_df, m5_df)
            self._deals = deals

        def fetch_closed_deals(self, days: int | None = None):
            return self._deals, set()

    m5_df = _bars(900, 300)
    m15_df = _bars(700, 900)
    feats = compute_features(m5_df, htf_df=m15_df)
    reg = RegimeModel.fit(feats[list(REGIME_COLUMNS)].to_numpy(dtype=float))

    class _ConstProb:
        def __init__(self, p: float) -> None:
            self.p = p

        def predict_proba(self, X):
            return np.tile([1.0 - self.p, self.p], (len(X), 1))

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        ml_flash_spike_atr_mult=0.0,
        ml_loss_cooldown_minutes=30,
        ml_min_sl_usd=0.0,
        ml_h4_ranging_veto=False,
    )
    bundle = TrainedBundle(
        mode="INTRADAY_MODE",
        feature_cols=list(FEATURE_COLUMNS) + ["p_trending", "p_ranging", "p_volatile"],
        regime_model=reg,
        xgb_long=_ConstProb(0.55),
        xgb_short=_ConstProb(0.30),
        threshold=0.41,
        metrics=MlMetricsSummary(
            mode="INTRADAY_MODE",
            trained_at_unix=1795816809,
            oos_trades=30,
            oos_win_rate=0.65,
            oos_profit_factor=2.0,
            oos_net_pnl_usd=1000.0,
            chosen_threshold=0.41,
            verified_for_live=True,
        ),
    )
    kz_time = datetime(2026, 11, 30, 8, 30, tzinfo=timezone.utc)
    now_unix = int(kz_time.timestamp())
    pass_gate = SmcMlGateResult(
        allowed=True, path="inst_trend", reason="SMC OK [Trend]: test",
        h1_trend="BULLISH", h1_pd=0.35, m15_trend="BULLISH", m15_pd=0.35,
        factors=("BullOB",), confluence_score=0.70,
    )

    # 1) Recent BUY loss (5m ago) blocks MARKET_BUY
    loss_deals = [EaClosedDeal(pos_id=101, side="BUY", volume=0.50, close_price=3650.0, net_pnl=-250.0, closed_at=now_unix - 300)]
    r_loss = MlSignalRunner(settings, _DealsFeed(m15_df, m5_df, loss_deals), _FakeDataFeeds(), Mt5Bridge(settings.bridge_dir))
    r_loss._bundles["INTRADAY_MODE"] = bundle
    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=pass_gate):
        _, p_loss, _ = asyncio.run(r_loss.step_live_cycle("INTRADAY_MODE", "auto", now_utc=kz_time))
    assert p_loss is not None and p_loss.trade_allowed is False
    assert "Loss-only 30m same-side cooldown" in p_loss.reason

    # 2) Recent BUY win (5m ago) OR opposite-side SELL loss does NOT block MARKET_BUY
    win_and_opp_deals = [
        EaClosedDeal(pos_id=102, side="BUY", volume=0.50, close_price=3660.0, net_pnl=+400.0, closed_at=now_unix - 300),
        EaClosedDeal(pos_id=103, side="SELL", volume=0.50, close_price=3655.0, net_pnl=-200.0, closed_at=now_unix - 180),
    ]
    r_win = MlSignalRunner(settings, _DealsFeed(m15_df, m5_df, win_and_opp_deals), _FakeDataFeeds(), Mt5Bridge(settings.bridge_dir))
    r_win._bundles["INTRADAY_MODE"] = bundle
    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=pass_gate):
        _, p_win, _ = asyncio.run(r_win.step_live_cycle("INTRADAY_MODE", "auto", now_utc=kz_time))
    assert p_win is not None and p_win.trade_allowed is True


def test_keyraid_london_trend_only_blocks_counter_and_ny() -> None:
    from python.src.smc import evaluate_smc_ml_gate

    def _df_at(rows, end_dt, step_sec):
        end_ts = int(end_dt.timestamp())
        start_ts = end_ts - (len(rows) - 1) * step_sec
        return pd.DataFrame(
            [
                {"t": start_ts + i * step_sec, "o": r[0], "h": r[1], "l": r[2], "c": r[3], "v": 100}
                for i, r in enumerate(rows)
            ]
        )

    # M15 bars: flat gentle decline with NO OB/FVG/local-sweep/CHoCH, last bar wicks PDH=3711.5 and closes 3710.0
    m15_rows = [(3708.0, 3708.5, 3707.5, 3708.2) for _ in range(31)]
    m15_rows.append((3708.2, 3712.2, 3708.0, 3710.0))  # wicks above PDH=3711.5, closes below

    # H1 bars: BEARISH structure (LH/LL) with yesterday PDH = 3711.5
    h1_bear_closes = [
        3700, 3705, 3710, 3704, 3696, 3688, 3680, 3686, 3692, 3695, 3690, 3682, 3674, 3665, 3640, 3646, 3650, 3652
    ]
    h1_bear_rows = [(c - 1.0, c + 1.5, c - 1.5, c) for c in h1_bear_closes]

    # 1) NY afternoon (14:00 UTC): PDH KeyRaid must NOT trigger
    ny_dt = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)
    res_ny = evaluate_smc_ml_gate(
        "SHORT", _df_at(m15_rows, ny_dt, 900), _df_at(h1_bear_rows, ny_dt, 3600), prob=0.50, opp_prob=0.35, atr_m15=3.0
    )
    assert res_ny.allowed is False
    assert "KeyRaid" not in res_ny.factors

    # 2) London (09:00 UTC) with BEARISH H1 -> inst_trend ALLOWED with KeyRaid
    lon_dt = datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc)
    res_lon_trend = evaluate_smc_ml_gate(
        "SHORT", _df_at(m15_rows, lon_dt, 900), _df_at(h1_bear_rows, lon_dt, 3600), prob=0.50, opp_prob=0.35, atr_m15=3.0
    )
    assert res_lon_trend.allowed is True
    assert res_lon_trend.path == "inst_trend"
    assert "KeyRaid" in res_lon_trend.factors

    # 3) London (09:00 UTC) with RANGING H1 + extreme P/D (counter-trend setup) -> KeyRaid must NOT trigger Counter-CT
    h1_rng_rows = [(3685.0, 3700.0, 3680.0, 3686.0) for _ in range(18)]
    m15_ct_rows = [(3685.0, 3686.0, 3684.0, 3685.5) for _ in range(30)]
    m15_ct_rows.append((3685.5, 3699.0, 3685.0, 3698.5))
    m15_ct_rows.append((3698.5, 3701.2, 3698.0, 3699.0))  # high P/D, wicks PDH=3700, no local M15 sweep/CHoCH
    res_lon_ct = evaluate_smc_ml_gate(
        "SHORT", _df_at(m15_ct_rows, lon_dt, 900), _df_at(h1_rng_rows, lon_dt, 3600), prob=0.50, opp_prob=0.35, atr_m15=3.0
    )
    assert res_lon_ct.allowed is False


def test_loss_cooldown_ignores_manual_trades_magic_zero(tmp_path: Path) -> None:
    import asyncio
    from unittest.mock import patch
    from python.src.bridge import Mt5Bridge
    from python.src.config import Settings
    from python.src.ml_engine import MlSignalRunner
    from python.src.ml_features import FEATURE_COLUMNS, REGIME_COLUMNS, compute_features
    from python.src.ml_regime import RegimeModel
    from python.src.ml_trainer import TrainedBundle
    from python.src.schemas import EaClosedDeal, MlMetricsSummary
    from python.src.smc import SmcMlGateResult

    m5_df = _bars(900, 300)
    m15_df = _bars(700, 900)
    feats = compute_features(m5_df, htf_df=m15_df)
    reg = RegimeModel.fit(feats[list(REGIME_COLUMNS)].to_numpy(dtype=float))

    class _DealsFeed(_FakeFeed):
        def __init__(self, m15, m5, deals):
            super().__init__(m15, m5)
            self._deals = deals

        def fetch_closed_deals(self, days: int | None = None):
            return self._deals, set()

    class _ConstProb:
        def __init__(self, p1: float) -> None:
            self._p1 = p1

        def predict_proba(self, X):
            return np.tile([1.0 - self._p1, self._p1], (len(X), 1))

    class _FakeFeeds:
        async def fetch_economic_calendar(self):
            return []

    settings = Settings(
        _env_file=None,
        ml_models_dir=tmp_path / "models",
        mt5_common_files_dir=tmp_path / "bridge",
        require_killzone=True,
        ml_flash_spike_atr_mult=0.0,
        ml_loss_cooldown_minutes=30,
        ml_min_sl_usd=0.0,
        ml_max_sl_usd=50.0,
        ml_h4_ranging_veto=False,
    )
    bundle = TrainedBundle(
        mode="INTRADAY_MODE",
        feature_cols=list(FEATURE_COLUMNS) + ["p_trending", "p_ranging", "p_volatile"],
        regime_model=reg,
        xgb_long=_ConstProb(0.65),
        xgb_short=_ConstProb(0.25),
        threshold=0.41,
        metrics=MlMetricsSummary(
            mode="INTRADAY_MODE",
            trained_at_unix=1700000000,
            oos_trades=40,
            oos_win_rate=0.65,
            oos_profit_factor=2.0,
            oos_net_pnl_usd=1000.0,
            chosen_threshold=0.41,
            verified_for_live=True,
        ),
    )
    kz_time = datetime(2026, 11, 30, 8, 30, tzinfo=timezone.utc)
    now_unix = int(kz_time.timestamp())
    pass_gate = SmcMlGateResult(
        allowed=True, path="inst_trend", reason="SMC OK [Trend]: test",
        h1_trend="BULLISH", h1_pd=0.35, m15_trend="BULLISH", m15_pd=0.35,
        factors=("BullOB",), confluence_score=0.70,
    )

    # 1) Manual BUY loss (magic=0, 5m ago) must NOT block MARKET_BUY
    manual_loss = [EaClosedDeal(pos_id=201, side="BUY", volume=0.50, close_price=3650.0, net_pnl=-250.0, closed_at=now_unix - 300, magic=0)]
    r_man = MlSignalRunner(settings, _DealsFeed(m15_df, m5_df, manual_loss), _FakeFeeds(), Mt5Bridge(settings.bridge_dir))
    r_man._bundles["INTRADAY_MODE"] = bundle
    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=pass_gate):
        _, p_man, _ = asyncio.run(r_man.step_live_cycle("INTRADAY_MODE", "auto", now_utc=kz_time))
    assert p_man is not None and p_man.trade_allowed is True

    # 2) EA BUY loss (magic=20261114, 5m ago) DOES block MARKET_BUY
    ea_loss = [EaClosedDeal(pos_id=202, side="BUY", volume=0.50, close_price=3650.0, net_pnl=-250.0, closed_at=now_unix - 300, magic=20261114)]
    r_ea = MlSignalRunner(settings, _DealsFeed(m15_df, m5_df, ea_loss), _FakeFeeds(), Mt5Bridge(settings.bridge_dir))
    r_ea._bundles["INTRADAY_MODE"] = bundle
    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=pass_gate):
        _, p_ea, _ = asyncio.run(r_ea.step_live_cycle("INTRADAY_MODE", "auto", now_utc=kz_time))
    assert p_ea is not None and p_ea.trade_allowed is False
    assert "Loss-only 30m same-side cooldown" in p_ea.reason


def test_h4_ranging_veto_blocks_both_sleeves_and_allows_trending(tmp_path) -> None:
    from unittest.mock import patch
    from python.src.ml_features import FEATURE_COLUMNS, REGIME_COLUMNS, compute_features
    from python.src.ml_regime import RegimeModel
    from python.src.ml_trainer import TrainedBundle
    from python.src.schemas import MlMetricsSummary
    from python.src.smc import SmcMlGateResult

    m5_df = _bars(500, 300)
    m15_df = _bars(350, 900)
    # Flat oscillating H4 bars -> RANGING structure
    h4_range = _make_df([(3650.0, 3660.0, 3640.0, 3650.0) for _ in range(40)], step=14400)
    # Rising H4 bars with HH/HL -> BULLISH structure
    h4_bull_closes = [
        3600, 3610, 3620, 3612, 3605, 3615, 3625, 3638, 3628, 3620, 3632, 3645, 3658, 3670, 3660, 3672, 3685, 3695
    ]
    h4_bull = _make_df([(c - 2.0, c + 3.0, c - 3.0, c) for c in h4_bull_closes], step=14400)

    feats = compute_features(m5_df, htf_df=m15_df)
    reg = RegimeModel.fit(feats[list(REGIME_COLUMNS)].to_numpy(dtype=float))

    class _ConstProb:
        def __init__(self, p1: float) -> None:
            self._p1 = p1

        def predict_proba(self, X):
            return np.tile([1.0 - self._p1, self._p1], (len(X), 1))

    class _H4Feed(_FakeFeed):
        def __init__(self, m15, m5, h4):
            super().__init__(m15, m5)
            self._h4 = h4

        def fetch_closed_bars(self, tf: str, count: int) -> pd.DataFrame:
            if tf == "H4":
                return self._h4
            return super().fetch_closed_bars(tf, count)

    settings = Settings(
        _env_file=None,
        ml_models_dir=tmp_path / "models",
        mt5_common_files_dir=tmp_path / "bridge",
        ml_h4_ranging_veto=True,
        ml_sleeve2_enabled=True,
    )
    bundle = TrainedBundle(
        mode="INTRADAY_MODE",
        feature_cols=list(FEATURE_COLUMNS) + ["p_trending", "p_ranging", "p_volatile"],
        regime_model=reg,
        xgb_long=_ConstProb(0.58),
        xgb_short=_ConstProb(0.30),
        threshold=0.41,
        metrics=MlMetricsSummary(
            mode="INTRADAY_MODE",
            trained_at_unix=1700000000,
            oos_trades=30,
            oos_win_rate=0.70,
            oos_profit_factor=2.5,
            oos_net_pnl_usd=1000.0,
            chosen_threshold=0.41,
            verified_for_live=True,
        ),
    )
    pass_gate = SmcMlGateResult(
        allowed=True, path="inst_trend", reason="SMC OK [Trend]: test",
        h1_trend="BULLISH", h1_pd=0.35, m15_trend="BULLISH", m15_pd=0.35,
        factors=("BullOB",), confluence_score=0.70,
    )
    kz_time = datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc)

    # 1) H4=RANGING blocks BOTH Sleeve 1 and Sleeve 2
    r_rng = MlSignalRunner(settings, _H4Feed(m15_df, m5_df, h4_range), _FakeDataFeeds(), Mt5Bridge(settings.bridge_dir))
    r_rng._bundles["INTRADAY_MODE"] = bundle
    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=pass_gate), \
         patch("python.src.ml_engine.evaluate_sleeve2_bar") as mock_s2:
        pred_rng, _ = r_rng.predict_mode("INTRADAY_MODE", now_utc=kz_time)
    assert pred_rng.order_intent == "NONE"
    assert "H4 Ranging chop veto" in pred_rng.reason
    mock_s2.assert_not_called()

    # 2) H4=BULLISH allows normal Sleeve 1 execution
    r_bull = MlSignalRunner(settings, _H4Feed(m15_df, m5_df, h4_bull), _FakeDataFeeds(), Mt5Bridge(settings.bridge_dir))
    r_bull._bundles["INTRADAY_MODE"] = bundle
    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=pass_gate):
        pred_bull, _ = r_bull.predict_mode("INTRADAY_MODE", now_utc=kz_time)
    assert pred_bull.order_intent == "MARKET_BUY"


def test_ny_counter_trend_blocked_while_london_allowed(tmp_path) -> None:
    from unittest.mock import patch
    from python.src.ml_features import FEATURE_COLUMNS, REGIME_COLUMNS, compute_features
    from python.src.ml_regime import RegimeModel
    from python.src.ml_trainer import TrainedBundle
    from python.src.schemas import MlMetricsSummary
    from python.src.smc import SmcMlGateResult

    m5_df = _bars(500, 300)
    m15_df = _bars(350, 900)
    h4_bull_closes = [
        3600, 3610, 3620, 3612, 3605, 3615, 3625, 3638, 3628, 3620, 3632, 3645, 3658, 3670, 3660, 3672, 3685, 3695
    ]
    h4_bull = _make_df([(c - 2.0, c + 3.0, c - 3.0, c) for c in h4_bull_closes], step=14400)
    feats = compute_features(m5_df, htf_df=m15_df)
    reg = RegimeModel.fit(feats[list(REGIME_COLUMNS)].to_numpy(dtype=float))

    class _ConstProb:
        def __init__(self, p1: float) -> None:
            self._p1 = p1

        def predict_proba(self, X):
            return np.tile([1.0 - self._p1, self._p1], (len(X), 1))

    class _H4Feed(_FakeFeed):
        def fetch_closed_bars(self, tf: str, count: int) -> pd.DataFrame:
            if tf == "H4":
                return h4_bull
            return super().fetch_closed_bars(tf, count)

    settings = Settings(
        _env_file=None,
        ml_models_dir=tmp_path / "models",
        mt5_common_files_dir=tmp_path / "bridge",
        ml_block_ny_counter_trend=True,
        ml_h4_ranging_veto=True,
        ml_sleeve2_enabled=False,
    )
    bundle = TrainedBundle(
        mode="INTRADAY_MODE",
        feature_cols=list(FEATURE_COLUMNS) + ["p_trending", "p_ranging", "p_volatile"],
        regime_model=reg,
        xgb_long=_ConstProb(0.30),
        xgb_short=_ConstProb(0.58),
        threshold=0.41,
        metrics=MlMetricsSummary(
            mode="INTRADAY_MODE",
            trained_at_unix=1700000000,
            oos_trades=30,
            oos_win_rate=0.70,
            oos_profit_factor=2.5,
            oos_net_pnl_usd=1000.0,
            chosen_threshold=0.41,
            verified_for_live=True,
        ),
    )
    ct_gate = SmcMlGateResult(
        allowed=True, path="inst_counter", reason="SMC OK [Counter-CT]: test",
        h1_trend="BULLISH", h1_pd=0.88, m15_trend="RANGING", m15_pd=0.82,
        factors=("BSL_Sweep",), confluence_score=0.50,
    )
    london_dt = datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc)
    ny_dt = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)

    runner = MlSignalRunner(settings, _H4Feed(m15_df, m5_df), _FakeDataFeeds(), Mt5Bridge(settings.bridge_dir))
    runner._bundles["INTRADAY_MODE"] = bundle

    with patch("python.src.ml_engine.evaluate_smc_ml_gate", return_value=ct_gate):
        p_lon, _ = runner.predict_mode("INTRADAY_MODE", now_utc=london_dt)
        p_ny, _ = runner.predict_mode("INTRADAY_MODE", now_utc=ny_dt)

    assert p_lon.order_intent == "MARKET_SELL"
    assert p_ny.order_intent == "NONE"
    assert "blocked_ny_counter" in p_ny.reason


def test_step_live_cycle_skips_predict_mode_when_peek_bar_unchanged(tmp_path) -> None:
    from unittest.mock import MagicMock
    from python.src.schemas import MlPrediction

    m5_df = _bars(350, 300)
    m15_df = _bars(350, 900)
    bar_ts = int(m5_df["t"].iloc[-1])

    class _PeekFeed(_FakeFeed):
        def __init__(self, m15, m5, ts_val):
            super().__init__(m15, m5)
            self.ts_val = ts_val
            self.peek_calls = 0

        def fetch_latest_closed_bar_time(self, timeframe: str = "M5") -> int | None:
            self.peek_calls += 1
            return self.ts_val

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        require_killzone=False,
        ml_h4_ranging_veto=False,
    )
    feed = _PeekFeed(m15_df, m5_df, bar_ts)
    runner = MlSignalRunner(settings, feed, _FakeDataFeeds(), Mt5Bridge(settings.bridge_dir))
    runner._bundles["INTRADAY_MODE"] = object()  # type: ignore[assignment]

    pred = MlPrediction(
        mode="INTRADAY_MODE",
        bar_time_unix=bar_ts,
        timeframe="M5",
        regime="TRENDING",
        prob_long=0.40,
        prob_short=0.38,
        threshold=0.41,
        order_intent="NONE",
        confidence=40,
        entry_price=3850.0,
        sl_price=0.0,
        tp_price=0.0,
        verified_for_live=True,
    )
    mock_predict = MagicMock(return_value=(pred, m5_df))
    runner.predict_mode = mock_predict

    # First bar close -> runs predict_mode once
    _, _, emitted1 = asyncio.run(runner.step_live_cycle("INTRADAY_MODE", "auto"))
    assert emitted1 is True
    assert mock_predict.call_count == 1

    # Unchanged closed bar -> peek short-circuits, predict_mode NOT called
    _, _, emitted2 = asyncio.run(runner.step_live_cycle("INTRADAY_MODE", "auto"))
    assert emitted2 is False
    assert feed.peek_calls == 1
    assert mock_predict.call_count == 1

    # New closed bar -> predict_mode runs immediately
    new_ts = bar_ts + 300
    feed.ts_val = new_ts
    mock_predict.return_value = (pred.model_copy(update={"bar_time_unix": new_ts}), m5_df)
    _, _, emitted3 = asyncio.run(runner.step_live_cycle("INTRADAY_MODE", "auto"))
    assert emitted3 is True
    assert mock_predict.call_count == 2





