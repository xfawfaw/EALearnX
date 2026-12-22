"""Tests for Sleeve 2 Trend-Continuation Momentum Engine (Supertrend + QQE MOD + H1 + ML)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from python.src.bridge import Mt5Bridge
from python.src.config import Settings
from python.src.ml_engine import MlSignalRunner
from python.src.ml_features import FEATURE_COLUMNS, REGIME_COLUMNS, compute_features
from python.src.ml_regime import RegimeModel
from python.src.ml_trainer import TrainedBundle
from python.src.schemas import EaClosedDeal, MlMetricsSummary
from python.src.sleeve2 import compute_qqe_mod, compute_supertrend, evaluate_sleeve2_bar


def _make_bars_from_closes(closes: list[float], step: int = 300, start_ts: int = 1796000000) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(closes):
        o = closes[i - 1] if i > 0 else c
        hi = max(o, c) + 2.5
        lo = min(o, c) - 2.5
        rows.append({"t": start_ts + i * step, "o": o, "h": hi, "l": lo, "c": c, "v": 200})
    return pd.DataFrame(rows)


def test_supertrend_and_qqe_are_strictly_causal() -> None:
    rng = np.random.default_rng(7)
    closes = 3650.0 + np.cumsum(rng.normal(0.0, 1.8, size=180))
    df_full = _make_bars_from_closes(closes.tolist())
    df_prefix = df_full.iloc[:130].copy()

    st_d_full, st_l_full = compute_supertrend(
        df_full["h"].to_numpy(), df_full["l"].to_numpy(), df_full["c"].to_numpy()
    )
    st_d_pref, st_l_pref = compute_supertrend(
        df_prefix["h"].to_numpy(), df_prefix["l"].to_numpy(), df_prefix["c"].to_numpy()
    )
    assert np.array_equal(st_d_full[:130], st_d_pref)
    assert np.allclose(st_l_full[:130], st_l_pref)

    q_full = compute_qqe_mod(df_full["c"].to_numpy())
    q_pref = compute_qqe_mod(df_prefix["c"].to_numpy())
    assert np.array_equal(q_full[:130], q_pref)


def test_evaluate_sleeve2_bar_triggers_on_fresh_flip_and_blocks_mismatches() -> None:
    n = 10
    opens = np.full(n, 3660.0)
    closes = np.full(n, 3657.0)  # bearish body
    atrs = np.full(n, 6.0)
    st_dir = np.full(n, -1, dtype=int)
    st_line = np.full(n, 3668.0)  # dist = 11.0 / 6.0 = 1.83x <= 4.0x
    qqe_dir = np.zeros(n, dtype=int)
    qqe_dir[-1] = -1  # fresh flip from 0 -> -1

    ok = evaluate_sleeve2_bar(n - 1, opens, closes, atrs, st_dir, st_line, qqe_dir, "BEARISH", 0.36, 0.43)
    assert ok.allowed is True
    assert ok.side == "SHORT"
    assert "S2-Mom" in ok.reason

    # Non-fresh QQE (-1 -> -1) must block
    qqe_repeat = qqe_dir.copy()
    qqe_repeat[-2] = -1
    assert evaluate_sleeve2_bar(n - 1, opens, closes, atrs, st_dir, st_line, qqe_repeat, "BEARISH", 0.36, 0.43).allowed is False

    # Opposing H1 trend must block
    assert evaluate_sleeve2_bar(n - 1, opens, closes, atrs, st_dir, st_line, qqe_dir, "BULLISH", 0.36, 0.43).allowed is False

    # Non-bearish candle body must block
    opens_bad = opens.copy()
    opens_bad[-1] = 3655.0
    assert evaluate_sleeve2_bar(n - 1, opens_bad, closes, atrs, st_dir, st_line, qqe_dir, "BEARISH", 0.36, 0.43).allowed is False

    # ML gap < 0.03 must block
    assert evaluate_sleeve2_bar(n - 1, opens, closes, atrs, st_dir, st_line, qqe_dir, "BEARISH", 0.41, 0.43).allowed is False


def test_ml_engine_sleeve2_fires_on_ny_gap_veto_and_blocks_pyramid_and_ranging(tmp_path: Path) -> None:
    # Build an M5 series that ends with a fresh bearish QQE flip under bearish Supertrend(20, 3.8)
    # 220 bars trending up then breaking down, bouncing slightly (QQE -> 0), then dumping sharply
    base = [3680.0 + 0.25 * i for i in range(180)]
    drop1 = [3725.0 - 2.5 * i for i in range(20)]  # down to 3675
    bounce = [3675.0 + 1.4 * i for i in range(10)]  # bounce to 3687.6 (pushes QQE out of -1)
    dump = [3687.0 - 3.0 * i for i in range(15)]    # sharp dump to 3645 -> fresh QQE -1 & ST -1
    m5_closes = base + drop1 + bounce + dump

    # Check that our synthetic series produces a fresh bearish QQE + ST flip on the final bar
    m5_df = _make_bars_from_closes(m5_closes, step=300)
    st_d, _ = compute_supertrend(m5_df["h"].to_numpy(), m5_df["l"].to_numpy(), m5_df["c"].to_numpy())
    qd = compute_qqe_mod(m5_df["c"].to_numpy())
    # Find the last index where qd flips to -1 while st_d == -1
    flip_indices = [i for i in range(1, len(m5_df)) if st_d[i] == -1 and qd[i] == -1 and qd[i - 1] != -1]
    assert flip_indices, "Synthetic series must produce a bearish QQE+ST flip"
    m5_df = m5_df.iloc[: flip_indices[-1] + 1].reset_index(drop=True)

    # M15 and H1 bearish series aligned with the dump
    m15_df = _make_bars_from_closes([3720.0 - 0.5 * i for i in range(120)], step=900)
    # H1 bearish swing (LH/LL): 3720 -> 3690 -> 3710 -> 3660
    h1_seq = [3710.0, 3720.0, 3715.0, 3705.0, 3695.0, 3690.0, 3696.0, 3704.0, 3710.0, 3702.0, 3688.0, 3675.0, 3665.0, 3660.0]
    h1_df = _make_bars_from_closes([3710.0] * 30 + h1_seq, step=3600)

    feats = compute_features(m5_df, htf_df=m15_df)
    reg = RegimeModel.fit(feats[list(REGIME_COLUMNS)].to_numpy(dtype=float))

    class _MockFeed:
        def __init__(self, deals=None):
            self._deals = deals or []
        def fetch_closed_bars(self, tf, bars):
            if tf == "M15":
                return m15_df
            if tf == "H1":
                return h1_df
            return m5_df
        def fetch_tick_spread(self):
            return (3660.0, 3660.2, 0.2)
        def fetch_closed_deals(self, days=1):
            return self._deals, set()

    class _FakeRegime:
        def __init__(self, label: str) -> None:
            self._label = label
        def predict_proba_causal(self, X):
            p = np.zeros((len(X), 3), dtype=float)
            idx = {"TRENDING": 0, "RANGING": 1, "VOLATILE": 2}[self._label]
            p[:, idx] = 0.90
            return p, [self._label] * len(X)

    class _ConstProb:
        def __init__(self, p1: float) -> None:
            self._p1 = p1
        def predict_proba(self, X):
            return np.tile([1.0 - self._p1, self._p1], (len(X), 1))

    class _FakeFeeds:
        async def fetch_economic_calendar(self):
            return []

    ny_time = datetime(2026, 12, 18, 13, 30, tzinfo=timezone.utc)  # NY KZ: gap >= 0.10 for S1
    settings = Settings(
        _env_file=None,
        ml_models_dir=tmp_path / "models",
        mt5_common_files_dir=tmp_path / "bridge",
        require_killzone=True,
        ml_flash_spike_atr_mult=0.0,
        ml_loss_cooldown_minutes=30,
        ml_min_sl_usd=8.5,
        ml_tiered_min_sl_usd=6.0,
        ml_max_sl_usd=50.0,
        ml_sleeve2_enabled=True,
        ml_sleeve2_min_prob=0.40,
        ml_sleeve2_min_gap=0.03,
        ml_sleeve2_allow_layer=False,
        ml_h4_ranging_veto=False,
    )
    bundle = TrainedBundle(
        mode="INTRADAY_MODE",
        feature_cols=list(FEATURE_COLUMNS) + ["p_trending", "p_ranging", "p_volatile"],
        regime_model=_FakeRegime("TRENDING"),
        xgb_long=_ConstProb(0.36),
        xgb_short=_ConstProb(0.43),  # gap=0.07 < NY 0.10 (S1 vetoed), but >= 0.40 & >= 0.03 (S2 passes!)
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

    # 1) Fires MARKET_SELL via Sleeve 2 when S1 is vetoed by NY 0.10 gap
    bridge = Mt5Bridge(settings.bridge_dir)
    bridge.ensure_dir()
    runner = MlSignalRunner(settings, _MockFeed(), _FakeFeeds(), bridge)
    runner._bundles["INTRADAY_MODE"] = bundle
    pred, payload, _ = asyncio.run(runner.step_live_cycle("INTRADAY_MODE", "auto", now_utc=ny_time))
    assert pred is not None and pred.smc_path == "sleeve2_momentum"
    assert payload is not None and payload.order_intent == "MARKET_SELL"
    assert payload.trade_allowed is True
    assert "S2-Mom" in payload.reason

    # 2) Never pyramids onto an already-open BE-locked position when ml_sleeve2_allow_layer=False
    (settings.bridge_dir / "ea_state.json").write_text(
        '{"updated_at_unix":1797600000,"symbol":"XAUUSDc","digits":3,"bid":3660.0,"ask":3660.2,'
        '"spread_usd":0.20,"currency":"USC","balance":3000.0,"equity":3000.0,"free_margin":3000.0,'
        '"daily_pnl_usd":0.0,"paused":false,"daily_halt":false,"hmr_blackout":false,'
        '"positions":[{"ticket":991,"type":"SELL","volume":0.28,"open_price":3680.0,"sl":3679.7,'
        '"tp":3620.0,"profit":50.0,"be_applied":true,"tp1_done":true,"held":false,"comment":"LX_1"}]}',
        encoding="utf-8",
    )
    runner2 = MlSignalRunner(settings, _MockFeed(), _FakeFeeds(), bridge)
    runner2._bundles["INTRADAY_MODE"] = bundle
    _, payload_pyr, _ = asyncio.run(runner2.step_live_cycle("INTRADAY_MODE", "auto", now_utc=ny_time))
    assert payload_pyr is not None and payload_pyr.trade_allowed is False
    assert "Sleeve 2 does not pyramid" in payload_pyr.reason

    # 2b) When ml_sleeve2_allow_layer=True, TP1-gated same-side Kill-Zone Sleeve 2 layer IS allowed
    settings_layer = settings.model_copy(update={"ml_sleeve2_allow_layer": True})
    runner2_ok = MlSignalRunner(settings_layer, _MockFeed(), _FakeFeeds(), bridge)
    runner2_ok._bundles["INTRADAY_MODE"] = bundle
    _, payload_layer, _ = asyncio.run(runner2_ok.step_live_cycle("INTRADAY_MODE", "auto", now_utc=ny_time))
    assert payload_layer is not None and payload_layer.trade_allowed is True
    assert "B2-Layer" in payload_layer.reason

    # 2c) Opposite-side open position still blocks Sleeve 2 layer even when allow_layer=True
    (settings.bridge_dir / "ea_state.json").write_text(
        '{"updated_at_unix":1797600000,"symbol":"XAUUSDc","digits":3,"bid":3660.0,"ask":3660.2,'
        '"spread_usd":0.20,"currency":"USC","balance":3000.0,"equity":3000.0,"free_margin":3000.0,'
        '"daily_pnl_usd":0.0,"paused":false,"daily_halt":false,"hmr_blackout":false,'
        '"positions":[{"ticket":992,"type":"BUY","volume":0.28,"open_price":3640.0,"sl":3640.3,'
        '"tp":3700.0,"profit":50.0,"be_applied":true,"tp1_done":true,"held":false,"comment":"LX_2"}]}',
        encoding="utf-8",
    )
    runner2_opp = MlSignalRunner(settings_layer, _MockFeed(), _FakeFeeds(), bridge)
    runner2_opp._bundles["INTRADAY_MODE"] = bundle
    _, payload_opp, _ = asyncio.run(runner2_opp.step_live_cycle("INTRADAY_MODE", "auto", now_utc=ny_time))
    assert payload_opp is not None and payload_opp.trade_allowed is False
    assert "mismatch" in payload_opp.reason.lower()

    # 3) Enforces 30m same-side EA loss cooldown
    (settings.bridge_dir / "ea_state.json").unlink()
    now_unix = int(ny_time.timestamp())
    cd_feed = _MockFeed(
        deals=[EaClosedDeal(pos_id=501, side="SELL", volume=0.30, close_price=3665.0, net_pnl=-150.0, closed_at=now_unix - 300, magic=20261114)]
    )
    runner3 = MlSignalRunner(settings, cd_feed, _FakeFeeds(), bridge)
    runner3._bundles["INTRADAY_MODE"] = bundle
    _, payload_cd, _ = asyncio.run(runner3.step_live_cycle("INTRADAY_MODE", "auto", now_utc=ny_time))
    assert payload_cd is not None and payload_cd.trade_allowed is False
    assert "Loss-only 30m same-side cooldown" in payload_cd.reason
