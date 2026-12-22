"""Triple-Barrier Labeling, Calibrated XGBoost, Walk-Forward Validator & Rollback.

Implements:
- Mode specification for INTRADAY_MODE.
- Path-dependent Triple-Barrier labeling with conservative SL-first tie-breaking and spread cost.
- Calibrated XGBoost classifiers with isotonic/sigmoid probability calibration.
- Purged chronological walk-forward validation with embargo.
- Best threshold search across candidate decision thresholds.
- Sequential non-overlapping position backtest simulation.
- Quality gating (profit factor & trade count) with automated rollback to preserve verified bundles.
"""

from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import time
from typing import Any
import warnings

# Suppress upstream hmmlearn DeprecationWarning on numpy 2.x array shape mutation
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"hmmlearn.*")

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from xgboost import XGBClassifier

from python.src.ml_features import FEATURE_COLUMNS, REGIME_COLUMNS, compute_features
from python.src.ml_regime import RegimeModel
from python.src.schemas import MlMetricsSummary, StrategyMode
from python.src.sessions import evaluate_session
from python.src.sleeve2 import compute_qqe_mod, compute_supertrend, evaluate_sleeve2_bar
from python.src.smc import analyze_timeframe_structure, df_to_ohlcv_bars, evaluate_smc_ml_gate

logger = logging.getLogger(__name__)

CANDIDATE_THRESHOLDS: tuple[float, ...] = (0.38, 0.40, 0.41, 0.42, 0.44, 0.46, 0.48, 0.50, 0.55, 0.60, 0.65, 0.70)


@dataclass(frozen=True)
class ModeSpec:
    """Trading strategy mode parameters (Triple-Barrier labels + Variant E split exits)."""

    sl_atr: float
    tp_atr: float
    horizon_bars: int
    bar_seconds: int
    timeframe: str
    tp1_atr: float = 1.5
    layer_tp1_atr: float = 1.25
    tp2_atr: float = 5.0
    trail_atr: float = 1.5
    be_buffer_usd: float = 0.30
    runner_horizon_bars: int = 32


MODE_SPECS: dict[StrategyMode, ModeSpec] = {
    "INTRADAY_MODE": ModeSpec(
        sl_atr=1.5,
        tp_atr=2.25,
        horizon_bars=24,
        bar_seconds=300,
        timeframe="M5",
        tp1_atr=0.90,
        layer_tp1_atr=1.25,
        tp2_atr=6.0,
        trail_atr=1.25,
        be_buffer_usd=0.30,
        runner_horizon_bars=32,
    ),
}


class CalibratedModelWrapper:
    """Wraps calibrated model or fallback to ensure predict_proba always returns shape (N, 2)."""

    def __init__(self, model: Any, default_class: int = 0) -> None:
        self.model = model
        self.default_class = default_class

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.model.predict_proba(X)
        if raw.ndim == 2 and raw.shape[1] == 2:
            return raw
        n = len(X)
        probs = np.zeros((n, 2), dtype=float)
        classes = getattr(self.model, "classes_", np.array([self.default_class]))
        if len(classes) == 1:
            if classes[0] == 1:
                probs[:, 1] = 1.0
                probs[:, 0] = 0.0
            else:
                probs[:, 0] = 1.0
                probs[:, 1] = 0.0
        elif raw.ndim == 2 and raw.shape[1] == 1:
            probs[:, 0] = 1.0 - raw[:, 0]
            probs[:, 1] = raw[:, 0]
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def __getattr__(self, name: str) -> Any:
        if name in ("__getstate__", "__setstate__", "model", "default_class"):
            raise AttributeError(name)
        return getattr(self.model, name)


class LogitPriorCalibratedModel:
    """Applies symmetric logit-prior shift on top of XGBClassifier without Platt collapse."""

    def __init__(self, model: Any, logit_shift: float = 0.0) -> None:
        self.model = model
        self.logit_shift = float(logit_shift)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.model.predict_proba(X)
        if raw.ndim != 2 or raw.shape[1] != 2:
            raw = CalibratedModelWrapper(self.model).predict_proba(X)
        p1 = np.clip(raw[:, 1].astype(float), 1e-5, 1.0 - 1e-5)
        logits = np.log(p1 / (1.0 - p1)) + self.logit_shift
        cal_p1 = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        return np.column_stack([1.0 - cal_p1, cal_p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def __getattr__(self, name: str) -> Any:
        if name in ("__getstate__", "__setstate__", "model", "logit_shift"):
            raise AttributeError(name)
        return getattr(self.model, name)


def effective_min_prob_gap(dt_utc: datetime, base_gap: float, ny_gap: float = 0.0) -> float:
    """Return session-aware minimum probability gap (tighter during 19:00-00:00 WIB NY session)."""
    utc_dt = dt_utc.astimezone(timezone.utc)
    if ny_gap > 0.0 and 12 <= utc_dt.hour < 17:
        return max(float(base_gap), float(ny_gap))
    return max(0.0, float(base_gap))


def _compute_recency_weights(n: int, decay: float) -> np.ndarray | None:
    """Compute exponential recency sample weights exp(-decay * age) over [0..n-1]."""
    if decay <= 0.0 or n <= 0:
        return None
    age = (float(n) - np.arange(n, dtype=float)) / max(1.0, float(n))
    return np.exp(-float(decay) * age)


@dataclass
class TrainedBundle:
    """Serializable bundle containing trained regime & direction models and live verification metadata."""

    mode: StrategyMode
    feature_cols: list[str]
    regime_model: RegimeModel
    xgb_long: Any
    xgb_short: Any
    threshold: float
    metrics: MlMetricsSummary


def compute_triple_barrier_outcomes(
    df: pd.DataFrame,
    sl_atr: float,
    tp_atr: float,
    horizon_bars: int,
    spread_cost_usd: float = 0.30,
    lot_size: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute path-dependent Triple-Barrier outcomes for Long and Short trades.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe containing price columns ('c'/'close', 'h'/'high', 'l'/'low') and 'atr_14'/'atr'.
    sl_atr : float
        Stop-loss multiplier relative to ATR.
    tp_atr : float
        Take-profit multiplier relative to ATR.
    horizon_bars : int
        Maximum number of bars before timeout exit.
    spread_cost_usd : float
        Roundtrip spread cost deducted per trade in USD (default $0.30).
    lot_size : float
        Trade lot size (default 0.01 lot = $1.00 per $1.00 XAUUSD move).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        (y_long, y_short, pnl_long_usd, pnl_short_usd)
    """
    n = len(df)
    if n == 0:
        return (
            np.empty(0, dtype=int),
            np.empty(0, dtype=int),
            np.empty(0, dtype=float),
            np.empty(0, dtype=float),
        )

    c = df["c"].to_numpy(dtype=float) if "c" in df.columns else df["close"].to_numpy(dtype=float)
    h = df["h"].to_numpy(dtype=float) if "h" in df.columns else df["high"].to_numpy(dtype=float)
    l = df["l"].to_numpy(dtype=float) if "l" in df.columns else df["low"].to_numpy(dtype=float)
    atr = (
        df["atr_14"].to_numpy(dtype=float)
        if "atr_14" in df.columns
        else df["atr"].to_numpy(dtype=float)
    )

    y_long = np.zeros(n, dtype=int)
    y_short = np.zeros(n, dtype=int)
    pnl_long_usd = np.zeros(n, dtype=float)
    pnl_short_usd = np.zeros(n, dtype=float)

    usd_per_dollar_move = 100.0 * lot_size

    for i in range(n):
        entry_price = c[i]
        bar_atr = atr[i]
        sl_dist = sl_atr * bar_atr
        tp_dist = tp_atr * bar_atr

        long_sl = entry_price - sl_dist
        long_tp = entry_price + tp_dist

        short_sl = entry_price + sl_dist
        short_tp = entry_price - tp_dist

        long_exit_price: float | None = None
        short_exit_price: float | None = None

        scan_end = min(n, i + 1 + horizon_bars)
        for j in range(i + 1, scan_end):
            # Check Long
            if long_exit_price is None:
                sl_hit = l[j] <= long_sl
                tp_hit = h[j] >= long_tp
                if sl_hit and tp_hit:
                    # Conservative SL-first tie-breaking
                    long_exit_price = long_sl
                elif sl_hit:
                    long_exit_price = long_sl
                elif tp_hit:
                    long_exit_price = long_tp

            # Check Short
            if short_exit_price is None:
                sl_hit = h[j] >= short_sl
                tp_hit = l[j] <= short_tp
                if sl_hit and tp_hit:
                    # Conservative SL-first tie-breaking
                    short_exit_price = short_sl
                elif sl_hit:
                    short_exit_price = short_sl
                elif tp_hit:
                    short_exit_price = short_tp

            if long_exit_price is not None and short_exit_price is not None:
                break

        # Timeout handling
        if long_exit_price is None:
            timeout_idx = min(n - 1, i + horizon_bars)
            long_exit_price = c[timeout_idx]

        if short_exit_price is None:
            timeout_idx = min(n - 1, i + horizon_bars)
            short_exit_price = c[timeout_idx]

        # Long PnL
        price_diff_long = long_exit_price - entry_price
        gross_long = price_diff_long * usd_per_dollar_move
        net_long = gross_long - spread_cost_usd
        pnl_long_usd[i] = round(net_long, 4)
        y_long[i] = 1 if net_long > 0.0 else 0

        # Short PnL
        price_diff_short = entry_price - short_exit_price
        gross_short = price_diff_short * usd_per_dollar_move
        net_short = gross_short - spread_cost_usd
        pnl_short_usd[i] = round(net_short, 4)
        y_short[i] = 1 if net_short > 0.0 else 0

    return y_long, y_short, pnl_long_usd, pnl_short_usd


def compute_split_tp_outcomes(
    df: pd.DataFrame,
    sl_atr: float,
    tp1_atr: float,
    tp2_atr: float,
    trail_atr: float,
    be_buffer_usd: float,
    runner_horizon_bars: int,
    spread_cost_usd: float = 0.30,
    lot_total: float = 0.02,
    return_durations: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate Variant E split-lot exits (50% partial close at TP1, BE+buffer, ATR runner trail).

    Returns (pnl_long_usd, pnl_short_usd), or with hold-bar durations when return_durations=True.
    """
    n = len(df)
    pnl_long = np.zeros(n, dtype=float)
    pnl_short = np.zeros(n, dtype=float)
    hold_long = np.ones(n, dtype=int)
    hold_short = np.ones(n, dtype=int)
    if n == 0:
        if return_durations:
            return pnl_long, pnl_short, hold_long, hold_short
        return pnl_long, pnl_short

    highs = df["h"].to_numpy(dtype=float)
    lows = df["l"].to_numpy(dtype=float)
    closes = df["c"].to_numpy(dtype=float)
    atrs = df["atr_14"].to_numpy(dtype=float)
    leg1_lot = lot_total / 2.0

    for i in range(n):
        entry = closes[i]
        a = max(atrs[i], 0.5)
        if i + 1 >= n:
            continue
        end_j = min(n, i + 1 + runner_horizon_bars)
        timeout_j = end_j - 1

        # Long simulation
        sl = entry - sl_atr * a
        tp1 = entry + tp1_atr * a
        tp2 = entry + tp2_atr * a
        rem = lot_total
        tp1_done = False
        best_px = entry
        total_l = 0.0
        exit_j_l = timeout_j
        for j in range(i + 1, end_j):
            hi, lo = highs[j], lows[j]
            if lo <= sl:
                total_l += ((sl - entry) - spread_cost_usd) * 100.0 * rem
                rem = 0.0
                exit_j_l = j
                break
            if not tp1_done and hi >= tp1:
                total_l += ((tp1 - entry) - spread_cost_usd) * 100.0 * leg1_lot
                rem -= leg1_lot
                tp1_done = True
                sl = entry + be_buffer_usd
            if rem > 0.0 and hi >= tp2:
                total_l += ((tp2 - entry) - spread_cost_usd) * 100.0 * rem
                rem = 0.0
                exit_j_l = j
                break
            best_px = max(best_px, hi)
            if tp1_done and trail_atr > 0.0:
                sl = max(sl, best_px - trail_atr * a)
        if rem > 0.0:
            total_l += ((closes[timeout_j] - entry) - spread_cost_usd) * 100.0 * rem
        pnl_long[i] = round(total_l, 6)
        hold_long[i] = max(1, exit_j_l - i)

        # Short simulation
        sl_s = entry + sl_atr * a
        tp1_s = entry - tp1_atr * a
        tp2_s = entry - tp2_atr * a
        rem_s = lot_total
        tp1_done_s = False
        best_px_s = entry
        total_s = 0.0
        exit_j_s = timeout_j
        for j in range(i + 1, end_j):
            hi, lo = highs[j], lows[j]
            if hi >= sl_s:
                total_s += ((entry - sl_s) - spread_cost_usd) * 100.0 * rem_s
                rem_s = 0.0
                exit_j_s = j
                break
            if not tp1_done_s and lo <= tp1_s:
                total_s += ((entry - tp1_s) - spread_cost_usd) * 100.0 * leg1_lot
                rem_s -= leg1_lot
                tp1_done_s = True
                sl_s = entry - be_buffer_usd
            if rem_s > 0.0 and lo <= tp2_s:
                total_s += ((entry - tp2_s) - spread_cost_usd) * 100.0 * rem_s
                rem_s = 0.0
                exit_j_s = j
                break
            best_px_s = min(best_px_s, lo)
            if tp1_done_s and trail_atr > 0.0:
                sl_s = min(sl_s, best_px_s + trail_atr * a)
        if rem_s > 0.0:
            total_s += ((entry - closes[timeout_j]) - spread_cost_usd) * 100.0 * rem_s
        pnl_short[i] = round(total_s, 6)
        hold_short[i] = max(1, exit_j_s - i)

    if return_durations:
        return pnl_long, pnl_short, hold_long, hold_short
    return pnl_long, pnl_short


def simulate_oos_backtest(
    probs_long: np.ndarray,
    probs_short: np.ndarray,
    pnl_long: np.ndarray,
    pnl_short: np.ndarray,
    horizon_bars: int,
    threshold: float,
    eligible_mask: np.ndarray | None = None,
    hold_bars_long: np.ndarray | None = None,
    hold_bars_short: np.ndarray | None = None,
) -> tuple[int, float, float, float]:
    """Simulate out-of-sample backtest with sequential non-overlapping position stepping.

    Parameters
    ----------
    probs_long : np.ndarray
        Array of model long probability predictions.
    probs_short : np.ndarray
        Array of model short probability predictions.
    pnl_long : np.ndarray
        Net USD PnL array for long trades.
    pnl_short : np.ndarray
        Net USD PnL array for short trades.
    horizon_bars : int
        Holding horizon bars (used for non-overlapping position stepping).
    threshold : float
        Decision threshold for trade triggers.
    eligible_mask : np.ndarray | None
        Directional alignment or eligibility mask. Supports:
        - 2D array of shape (N, 2) where cols are [can_long, can_short]
        - 1D float array where value >= 0 means long eligible, <= 0 means short eligible
        - 1D bool array where True means bar is eligible for both sides

    Returns
    -------
    tuple[int, float, float, float]
        (trades, win_rate, profit_factor, net_pnl_usd)
    """
    n = len(probs_long)
    if n == 0:
        return 0, 0.0, 0.0, 0.0

    trade_pnls: list[float] = []
    next_free_idx = 0

    for i in range(n):
        if i < next_free_idx:
            continue

        can_long = True
        can_short = True
        if eligible_mask is not None:
            if eligible_mask.ndim == 2 and eligible_mask.shape[1] >= 2:
                can_long = bool(eligible_mask[i, 0])
                can_short = bool(eligible_mask[i, 1])
            elif np.issubdtype(eligible_mask.dtype, np.floating):
                can_long = bool(eligible_mask[i] >= 0.0)
                can_short = bool(eligible_mask[i] <= 0.0)
            else:
                can_long = bool(eligible_mask[i])
                can_short = bool(eligible_mask[i])

        pl = float(probs_long[i])
        ps = float(probs_short[i])

        signal_long = can_long and (pl >= threshold)
        signal_short = can_short and (ps >= threshold)

        if not signal_long and not signal_short:
            continue

        if signal_long and signal_short:
            take_long = pl >= ps
        elif signal_long:
            take_long = True
        else:
            take_long = False

        if take_long:
            trade_pnls.append(float(pnl_long[i]))
            step_bars = int(hold_bars_long[i]) if hold_bars_long is not None else horizon_bars
        else:
            trade_pnls.append(float(pnl_short[i]))
            step_bars = int(hold_bars_short[i]) if hold_bars_short is not None else horizon_bars

        next_free_idx = i + max(1, step_bars)

    trades = len(trade_pnls)
    if trades == 0:
        return 0, 0.0, 0.0, 0.0

    wins = [p for p in trade_pnls if p > 0.0]
    losses = [p for p in trade_pnls if p <= 0.0]

    win_rate = float(len(wins) / trades)
    net_pnl_usd = float(np.sum(trade_pnls))

    gross_profit = float(np.sum(wins)) if wins else 0.0
    gross_loss = float(np.sum([abs(p) for p in losses])) if losses else 0.0

    if gross_loss > 0.0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = 99.0 if gross_profit > 0.0 else 0.0

    return trades, round(win_rate, 4), round(profit_factor, 4), round(net_pnl_usd, 4)


def _simulate_position_with_be(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    entry_idx: int,
    is_long: bool,
    lot: float,
    sl_dist: float,
    tp1_dist: float,
    tp2_dist: float,
    trail_dist: float,
    be_buffer_usd: float,
    runner_horizon_bars: int,
    spread_cost_usd: float,
    pre_be_timeout_bars: int = 0,
) -> tuple[float, int | None, int]:
    """Simulate a single Variant E position returning (net_pnl, be_bar_idx, exit_bar_idx)."""
    n = len(closes)
    entry = float(closes[entry_idx])
    sl = entry - sl_dist if is_long else entry + sl_dist
    tp1 = entry + tp1_dist if is_long else entry - tp1_dist
    tp2 = entry + tp2_dist if is_long else entry - tp2_dist
    rem = lot
    leg1 = round(lot * 0.5, 2)
    tp1_done = False
    be_idx: int | None = None
    best_px = entry
    pnl = 0.0
    end_j = min(n, entry_idx + 1 + runner_horizon_bars)
    exit_j = max(entry_idx, end_j - 1)

    for j in range(entry_idx + 1, end_j):
        hi, lo = float(highs[j]), float(lows[j])
        if is_long:
            if lo <= sl:
                pnl += ((sl - entry) - spread_cost_usd) * 100.0 * rem
                rem = 0.0
                exit_j = j
                break
            if not tp1_done and hi >= tp1:
                pnl += ((tp1 - entry) - spread_cost_usd) * 100.0 * leg1
                rem = round(rem - leg1, 4)
                tp1_done = True
                be_idx = j
                sl = entry + be_buffer_usd
            if rem > 0.0 and hi >= tp2:
                pnl += ((tp2 - entry) - spread_cost_usd) * 100.0 * rem
                rem = 0.0
                exit_j = j
                break
            best_px = max(best_px, hi)
            if tp1_done and trail_dist > 0.0:
                sl = max(sl, best_px - trail_dist)
            if (not tp1_done) and pre_be_timeout_bars > 0 and (j - entry_idx) >= pre_be_timeout_bars:
                cl = float(closes[j])
                if cl < entry:
                    pnl += ((cl - entry) - spread_cost_usd) * 100.0 * rem
                    rem = 0.0
                    exit_j = j
                    break
        else:
            if hi >= sl:
                pnl += ((entry - sl) - spread_cost_usd) * 100.0 * rem
                rem = 0.0
                exit_j = j
                break
            if not tp1_done and lo <= tp1:
                pnl += ((entry - tp1) - spread_cost_usd) * 100.0 * leg1
                rem = round(rem - leg1, 4)
                tp1_done = True
                be_idx = j
                sl = entry - be_buffer_usd
            if rem > 0.0 and lo <= tp2:
                pnl += ((entry - tp2) - spread_cost_usd) * 100.0 * rem
                rem = 0.0
                exit_j = j
                break
            best_px = min(best_px, lo)
            if tp1_done and trail_dist > 0.0:
                sl = min(sl, best_px + trail_dist)
            if (not tp1_done) and pre_be_timeout_bars > 0 and (j - entry_idx) >= pre_be_timeout_bars:
                cl = float(closes[j])
                if cl > entry:
                    pnl += ((entry - cl) - spread_cost_usd) * 100.0 * rem
                    rem = 0.0
                    exit_j = j
                    break

    if rem > 0.0:
        exit_px = float(closes[exit_j])
        diff = (exit_px - entry) if is_long else (entry - exit_px)
        pnl += (diff - spread_cost_usd) * 100.0 * rem

    return round(pnl, 4), be_idx, exit_j


def _simulate_finalized_oos_components(
    features_df: pd.DataFrame,
    slice_obj: slice,
    probs_long: np.ndarray,
    probs_short: np.ndarray,
    mode: StrategyMode,
    base_threshold: float,
    *,
    m15_df: pd.DataFrame,
    h1_df: pd.DataFrame | None = None,
    h4_df: pd.DataFrame | None = None,
    spread_cost_usd: float = 0.30,
    require_killzone: bool = False,
    min_sl_usd: float = 0.0,
    max_sl_usd: float = 15.0,
    pre_be_timestop_minutes: int = 0,
    smc_gate_enabled: bool = True,
    use_htf_veto: bool = False,
    killzone_threshold_floor: float = 0.41,
    off_killzone_threshold_boost: float = 0.02,
    b2_layering: bool = True,
    cent_lot_min: float = 0.36,
    cent_lot_max: float = 0.50,
    fallback_lot: float = 0.02,
    tiered_min_sl_usd: float = 0.0,
    tiered_sl_prob_boost: float = 0.04,
    regime_labels: np.ndarray | None = None,
    min_prob_gap: float = 0.0,
    ny_min_prob_gap: float = 0.0,
    flash_spike_atr_mult: float = 0.0,
    loss_cooldown_minutes: int = 0,
    sleeve2_enabled: bool = False,
    sleeve2_min_prob: float = 0.40,
    sleeve2_min_gap: float = 0.03,
    h4_ranging_veto: bool = False,
    block_ny_counter_trend: bool = False,
    sleeve2_allow_layer: bool = False,
) -> tuple[int, int, float, float, float]:
    """Simulate finalized strategy and return (trades, win_count, gross_profit, gross_loss, net_pnl)."""
    start_idx = slice_obj.start or 0
    stop_idx = slice_obj.stop if slice_obj.stop is not None else len(features_df)
    n_seg = stop_idx - start_idx
    if n_seg <= 0:
        return 0, 0, 0.0, 0.0, 0.0

    spec = MODE_SPECS[mode]
    highs = features_df["h"].to_numpy(dtype=float)
    lows = features_df["l"].to_numpy(dtype=float)
    closes = features_df["c"].to_numpy(dtype=float)
    opens = features_df["o"].to_numpy(dtype=float) if "o" in features_df.columns else closes
    atrs = np.maximum(features_df["atr_14"].to_numpy(dtype=float), 0.5)
    ts_arr = features_df["t"].to_numpy(dtype=np.int64)
    use_s2 = bool(sleeve2_enabled)
    if use_s2:
        st_dir, st_line = compute_supertrend(highs, lows, closes)
        qqe_dir = compute_qqe_mod(closes)
    else:
        st_dir = np.empty(0, dtype=int)
        st_line = np.empty(0, dtype=float)
        qqe_dir = np.empty(0, dtype=int)
    htf_diff = (
        features_df["htf_ema_21_50_diff"].to_numpy(dtype=float)
        if (use_htf_veto and "htf_ema_21_50_diff" in features_df.columns)
        else None
    )

    m15_src = m15_df
    m15_times = m15_src["t"].to_numpy(dtype=np.int64)
    m15_atrs = (
        np.maximum(m15_src["atr_14"].to_numpy(dtype=float), 0.5)
        if "atr_14" in m15_src.columns
        else None
    )
    h1_times = h1_df["t"].to_numpy(dtype=np.int64) if (h1_df is not None and not h1_df.empty) else None
    use_h4_veto = bool(h4_ranging_veto and h4_df is not None and not h4_df.empty)
    h4_times = h4_df["t"].to_numpy(dtype=np.int64) if use_h4_veto else None  # type: ignore[union-attr]
    h4_bars_all = df_to_ohlcv_bars(h4_df) if use_h4_veto else []  # type: ignore[arg-type]
    h4_trend_cache: dict[int, str] = {}

    kz_base = max(float(base_threshold), float(killzone_threshold_floor))
    pre_be_timeout_bars = (
        max(1, round((pre_be_timestop_minutes * 60) / spec.bar_seconds))
        if pre_be_timestop_minutes > 0
        else 0
    )
    loss_cooldown_bars = (
        max(1, round((loss_cooldown_minutes * 60) / spec.bar_seconds))
        if loss_cooldown_minutes > 0
        else 0
    )
    prev_closes = np.concatenate([[closes[0]], closes[:-1]]) if len(closes) > 0 else closes
    tr_arr = np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - prev_closes), np.abs(lows - prev_closes)),
    )
    tr_ratio = tr_arr / atrs
    last_loss_exit_idx: dict[str, int] = {"LONG": -999999, "SHORT": -999999}
    open_positions: list[dict[str, Any]] = []
    trade_pnls: list[float] = []

    for k in range(n_seg):
        idx = start_idx + k
        still_open: list[dict[str, Any]] = []
        for p in open_positions:
            if idx >= p["exit_idx"]:
                if float(p["pnl"]) < 0.0:
                    last_loss_exit_idx[p["side"]] = max(last_loss_exit_idx[p["side"]], int(p["exit_idx"]))
            else:
                still_open.append(p)
        open_positions = still_open
        if len(open_positions) >= (4 if b2_layering else 1):
            continue
        if b2_layering and any(p["be_idx"] is None or idx < p["be_idx"] for p in open_positions):
            continue
        if flash_spike_atr_mult > 0.0 and float(tr_ratio[idx]) >= flash_spike_atr_mult:
            continue

        sl_dist = spec.sl_atr * float(atrs[idx])
        if max_sl_usd > 0.0 and sl_dist > max_sl_usd:
            continue
        tiered_boost = 0.0
        if min_sl_usd > 0.0 and sl_dist < min_sl_usd:
            tiered_enabled = 0.0 < tiered_min_sl_usd < min_sl_usd
            if not tiered_enabled or sl_dist < tiered_min_sl_usd:
                continue
            if regime_labels is not None and str(regime_labels[idx]) == "RANGING":
                continue
            tiered_boost = max(0.0, float(tiered_sl_prob_boost))

        ts = int(ts_arr[idx])
        bar_dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        sess = evaluate_session(bar_dt)
        if (require_killzone or off_killzone_threshold_boost > 0.0 or smc_gate_enabled) and not sess.market_open:
            continue
        if require_killzone and not sess.in_killzone:
            continue
        if use_h4_veto and h4_times is not None:
            h4_end = int(np.searchsorted(h4_times, ts - 14100, side="right"))
            if h4_end >= 10:
                h4_tr = h4_trend_cache.get(h4_end)
                if h4_tr is None:
                    h4_tr = analyze_timeframe_structure(
                        h4_bars_all[max(0, h4_end - 60) : h4_end], "H4"
                    ).trend
                    h4_trend_cache[h4_end] = h4_tr
                if h4_tr == "RANGING":
                    continue

        eff_th = (
            kz_base
            if sess.in_killzone or off_killzone_threshold_boost <= 0.0
            else round(min(0.95, kz_base + off_killzone_threshold_boost), 4)
        )
        if tiered_boost > 0.0:
            eff_th = round(min(0.95, eff_th + tiered_boost), 4)
        req_gap = effective_min_prob_gap(bar_dt, min_prob_gap, ny_min_prob_gap)
        pl, ps = float(probs_long[k]), float(probs_short[k])
        long_ok = pl >= eff_th and pl > ps and (pl - ps) >= req_gap
        short_ok = ps >= eff_th and ps > pl and (ps - pl) >= req_gap
        if htf_diff is not None:
            hd = float(htf_diff[idx])
            if long_ok and hd < 0.0:
                long_ok = False
            if short_ok and hd > 0.0:
                short_ok = False
        can_s2_here = bool(use_s2 and ((not open_positions) or (sleeve2_allow_layer and sess.in_killzone)))
        if not long_ok and not short_ok:
            if not can_s2_here:
                continue

        take_long = False
        side_str = "LONG"
        wp = 0.0
        eff_th_for_lot = eff_th
        smc_conf = 0.5

        if long_ok or short_ok:
            take_long = long_ok
            side_str = "LONG" if take_long else "SHORT"
            if open_positions:
                if open_positions[0]["side"] != side_str:
                    continue
                if not sess.in_killzone:
                    continue
            elif loss_cooldown_bars > 0 and (idx - last_loss_exit_idx[side_str]) < loss_cooldown_bars:
                continue

            wp, op = (pl, ps) if take_long else (ps, pl)
            if smc_gate_enabled:
                m15_end = int(np.searchsorted(m15_times, ts - 600, side="right"))
                if m15_end < 20:
                    continue
                m15_win = m15_src.iloc[max(0, m15_end - 80) : m15_end]
                atr_m15 = float(m15_atrs[m15_end - 1]) if m15_atrs is not None else None
                h1_win = None
                if h1_times is not None:
                    h1_end = int(np.searchsorted(h1_times, ts - 3300, side="right"))
                    if h1_end >= 10:
                        h1_win = h1_df.iloc[max(0, h1_end - 80) : h1_end]  # type: ignore[union-attr]
                gate = evaluate_smc_ml_gate(
                    side_str,
                    m15_win,
                    h1_win,
                    wp,
                    op,
                    atr_m15=atr_m15,
                    check_headwind=not bool(open_positions),
                )
                blocked_ny_ct = bool(
                    block_ny_counter_trend
                    and gate.path == "inst_counter"
                    and 12 <= bar_dt.hour < 19
                )
                if not gate.allowed or blocked_ny_ct or (open_positions and gate.path != "inst_trend"):
                    if not can_s2_here:
                        continue
                    long_ok = False
                    short_ok = False
                else:
                    smc_conf = gate.confluence_score
            else:
                pass

        if not long_ok and not short_ok:
            if not can_s2_here:
                continue
            m15_end = int(np.searchsorted(m15_times, ts - 600, side="right"))
            if m15_end < 20:
                continue
            m15_win = m15_src.iloc[max(0, m15_end - 80) : m15_end]
            h1_win = None
            if h1_times is not None:
                h1_end = int(np.searchsorted(h1_times, ts - 3300, side="right"))
                if h1_end >= 10:
                    h1_win = h1_df.iloc[max(0, h1_end - 80) : h1_end]  # type: ignore[union-attr]
            h1_src_bars = df_to_ohlcv_bars(h1_win if h1_win is not None else m15_win)
            if len(h1_src_bars) < 10:
                continue
            h1_trend = analyze_timeframe_structure(h1_src_bars, "H1" if h1_win is not None else "M15").trend
            s2 = evaluate_sleeve2_bar(
                idx,
                opens,
                closes,
                atrs,
                st_dir,
                st_line,
                qqe_dir,
                h1_trend,
                pl,
                ps,
                ml_min_prob=sleeve2_min_prob,
                ml_min_gap=sleeve2_min_gap,
            )
            if not s2.allowed or s2.side is None:
                continue
            side_str = s2.side
            if open_positions:
                if open_positions[0]["side"] != side_str:
                    continue
            elif loss_cooldown_bars > 0 and (idx - last_loss_exit_idx[side_str]) < loss_cooldown_bars:
                continue
            take_long = side_str == "LONG"
            wp = pl if take_long else ps
            eff_th_for_lot = kz_base
            smc_conf = s2.confluence_score

        if cent_lot_min > 0.0 and cent_lot_max >= cent_lot_min:
            ml_edge = min(1.0, max(0.0, (wp - eff_th_for_lot) / 0.15))
            scale = min(1.0, max(0.0, 0.60 * smc_conf + 0.40 * ml_edge))
            lot = round(cent_lot_min + scale * (cent_lot_max - cent_lot_min), 2)
        else:
            lot = fallback_lot

        tp1_mult = spec.tp1_atr if not open_positions else spec.layer_tp1_atr
        pnl, be_idx, exit_idx = _simulate_position_with_be(
            highs=highs,
            lows=lows,
            closes=closes,
            entry_idx=idx,
            is_long=take_long,
            lot=lot,
            sl_dist=sl_dist,
            tp1_dist=tp1_mult * float(atrs[idx]),
            tp2_dist=spec.tp2_atr * float(atrs[idx]),
            trail_dist=spec.trail_atr * float(atrs[idx]),
            be_buffer_usd=spec.be_buffer_usd,
            runner_horizon_bars=spec.runner_horizon_bars,
            spread_cost_usd=spread_cost_usd,
            pre_be_timeout_bars=pre_be_timeout_bars,
        )
        trade_pnls.append(pnl)
        open_positions.append({"side": side_str, "be_idx": be_idx, "exit_idx": exit_idx, "pnl": pnl})

    trades = len(trade_pnls)
    if trades == 0:
        return 0, 0, 0.0, 0.0, 0.0
    wins = [p for p in trade_pnls if p > 0.0]
    losses = [p for p in trade_pnls if p <= 0.0]
    net_pnl = float(np.sum(trade_pnls))
    gp = float(np.sum(wins)) if wins else 0.0
    gl = float(np.sum([abs(p) for p in losses])) if losses else 0.0
    return trades, len(wins), gp, gl, net_pnl


def simulate_finalized_oos_backtest(
    features_df: pd.DataFrame,
    slice_obj: slice,
    probs_long: np.ndarray,
    probs_short: np.ndarray,
    mode: StrategyMode,
    base_threshold: float,
    *,
    m15_df: pd.DataFrame,
    h1_df: pd.DataFrame | None = None,
    h4_df: pd.DataFrame | None = None,
    spread_cost_usd: float = 0.30,
    require_killzone: bool = False,
    min_sl_usd: float = 0.0,
    max_sl_usd: float = 15.0,
    pre_be_timestop_minutes: int = 0,
    smc_gate_enabled: bool = True,
    use_htf_veto: bool = False,
    killzone_threshold_floor: float = 0.41,
    off_killzone_threshold_boost: float = 0.02,
    b2_layering: bool = True,
    cent_lot_min: float = 0.36,
    cent_lot_max: float = 0.50,
    fallback_lot: float = 0.02,
    tiered_min_sl_usd: float = 0.0,
    tiered_sl_prob_boost: float = 0.04,
    regime_labels: np.ndarray | None = None,
    min_prob_gap: float = 0.0,
    ny_min_prob_gap: float = 0.0,
    flash_spike_atr_mult: float = 0.0,
    loss_cooldown_minutes: int = 0,
    sleeve2_enabled: bool = False,
    sleeve2_min_prob: float = 0.40,
    sleeve2_min_gap: float = 0.03,
    h4_ranging_veto: bool = False,
    block_ny_counter_trend: bool = False,
    sleeve2_allow_layer: bool = False,
) -> tuple[int, float, float, float]:
    """Simulate full finalized strategy (V3 SMC + KZ/Off-KZ threshold + Variant E + B2 Layering)."""
    trades, win_cnt, gp, gl, net_pnl = _simulate_finalized_oos_components(
        features_df,
        slice_obj,
        probs_long,
        probs_short,
        mode,
        base_threshold,
        m15_df=m15_df,
        h1_df=h1_df,
        h4_df=h4_df,
        spread_cost_usd=spread_cost_usd,
        require_killzone=require_killzone,
        min_sl_usd=min_sl_usd,
        max_sl_usd=max_sl_usd,
        pre_be_timestop_minutes=pre_be_timestop_minutes,
        smc_gate_enabled=smc_gate_enabled,
        use_htf_veto=use_htf_veto,
        killzone_threshold_floor=killzone_threshold_floor,
        off_killzone_threshold_boost=off_killzone_threshold_boost,
        b2_layering=b2_layering,
        cent_lot_min=cent_lot_min,
        cent_lot_max=cent_lot_max,
        fallback_lot=fallback_lot,
        tiered_min_sl_usd=tiered_min_sl_usd,
        tiered_sl_prob_boost=tiered_sl_prob_boost,
        regime_labels=regime_labels,
        min_prob_gap=min_prob_gap,
        ny_min_prob_gap=ny_min_prob_gap,
        flash_spike_atr_mult=flash_spike_atr_mult,
        loss_cooldown_minutes=loss_cooldown_minutes,
        sleeve2_enabled=sleeve2_enabled,
        sleeve2_min_prob=sleeve2_min_prob,
        sleeve2_min_gap=sleeve2_min_gap,
        h4_ranging_veto=h4_ranging_veto,
        block_ny_counter_trend=block_ny_counter_trend,
        sleeve2_allow_layer=sleeve2_allow_layer,
    )
    if trades == 0:
        return 0, 0.0, 0.0, 0.0
    win_rate = float(win_cnt / trades)
    pf = (gp / gl) if gl > 0.0 else (99.0 if gp > 0.0 else 0.0)
    return trades, round(win_rate, 4), round(pf, 4), round(net_pnl, 4)


def _evaluate_3fold_finalized_oos(
    features_df: pd.DataFrame,
    X_features: np.ndarray,
    X_regime: np.ndarray,
    y_l: np.ndarray,
    y_s: np.ndarray,
    mode: StrategyMode,
    embargo: int,
    *,
    killzone_threshold_cap: float,
    sim_kwargs: dict[str, Any],
    recency_decay: float = 0.0,
) -> tuple[int, float, float, float, float]:
    """Run 3-fold purged expanding walk-forward OOS validation for large datasets (>=18k bars)."""
    n = len(features_df)
    fold_bounds = [
        (int(n * 0.37), int(n * 0.50), int(n * 0.67)),
        (int(n * 0.53), int(n * 0.67), int(n * 0.83)),
        (int(n * 0.70), int(n * 0.83), n),
    ]
    tot_trades = 0
    tot_wins = 0
    tot_gp = 0.0
    tot_gl = 0.0
    tot_net = 0.0
    last_th = 0.42

    for tr_end, va_end, oo_end in fold_bounds:
        tr_sl = slice(0, tr_end)
        va_sl = slice(tr_end + embargo, va_end)
        oo_sl = slice(va_end + embargo, oo_end)

        rm = RegimeModel.fit(X_regime[tr_sl], random_state=42)
        rp, rl = rm.predict_proba_causal(X_regime)
        Xf = np.column_stack([X_features, rp])
        sw = _compute_recency_weights(tr_end, recency_decay)
        p_l_tr = float(np.average(y_l[tr_sl], weights=sw) if sw is not None else np.mean(y_l[tr_sl]))
        p_s_tr = float(np.average(y_s[tr_sl], weights=sw) if sw is not None else np.mean(y_s[tr_sl]))
        sp = 0.5 * (p_l_tr + p_s_tr)
        ml = _fit_calibrated_xgb(
            Xf[tr_sl],
            y_l[tr_sl],
            Xf[va_sl],
            y_l[va_sl],
            random_state=42,
            target_prior=sp,
            recency_decay=recency_decay,
        )
        ms = _fit_calibrated_xgb(
            Xf[tr_sl],
            y_s[tr_sl],
            Xf[va_sl],
            y_s[va_sl],
            random_state=42,
            target_prior=sp,
            recency_decay=recency_decay,
        )

        fold_kwargs = dict(sim_kwargs)
        fold_kwargs["regime_labels"] = np.asarray(rl)
        min_vt = min(12, max(3, (va_sl.stop - va_sl.start) // 100))
        fold_th = search_best_finalized_threshold(
            features_df,
            va_sl,
            ml.predict_proba(Xf[va_sl])[:, 1],
            ms.predict_proba(Xf[va_sl])[:, 1],
            mode,
            min_trades=min_vt,
            killzone_threshold_cap=killzone_threshold_cap,
            **fold_kwargs,
        )
        t_cnt, w_cnt, gp, gl, net = _simulate_finalized_oos_components(
            features_df,
            oo_sl,
            ml.predict_proba(Xf[oo_sl])[:, 1],
            ms.predict_proba(Xf[oo_sl])[:, 1],
            mode,
            fold_th,
            **fold_kwargs,
        )
        tot_trades += t_cnt
        tot_wins += w_cnt
        tot_gp += gp
        tot_gl += gl
        tot_net += net
        last_th = fold_th

    if tot_trades == 0:
        return 0, 0.0, 0.0, 0.0, last_th
    wr = round(float(tot_wins / tot_trades), 4)
    pf = round((tot_gp / tot_gl) if tot_gl > 0.0 else (99.0 if tot_gp > 0.0 else 0.0), 4)
    return tot_trades, wr, pf, round(tot_net, 4), last_th


def search_best_finalized_threshold(
    features_df: pd.DataFrame,
    val_slice: slice,
    probs_long: np.ndarray,
    probs_short: np.ndarray,
    mode: StrategyMode,
    *,
    min_trades: int = 3,
    killzone_threshold_floor: float = 0.41,
    killzone_threshold_cap: float = 0.0,
    **sim_kwargs: Any,
) -> float:
    """Search best decision threshold under finalized live strategy rules."""
    candidates = [
        th
        for th in CANDIDATE_THRESHOLDS
        if th >= killzone_threshold_floor
        and (killzone_threshold_cap <= 0.0 or th <= killzone_threshold_cap)
    ]
    if not candidates:
        candidates = [round(killzone_threshold_floor, 2)]

    best_any_score = (-1e12, 0.0, 0)
    best_any_th = candidates[0]
    best_min_score = (-1e12, 0.0, 0)
    best_min_th: float | None = None

    for th in candidates:
        trades, _, pf, net_pnl = simulate_finalized_oos_backtest(
            features_df,
            val_slice,
            probs_long,
            probs_short,
            mode,
            th,
            killzone_threshold_floor=killzone_threshold_floor,
            **sim_kwargs,
        )
        score = (net_pnl, pf, trades)
        if trades > 0 and score > best_any_score:
            best_any_score = score
            best_any_th = th
        if trades >= min_trades and score > best_min_score:
            best_min_score = score
            best_min_th = th

    return best_min_th if best_min_th is not None else best_any_th


def search_best_threshold(
    probs_long: np.ndarray,
    probs_short: np.ndarray,
    pnl_long: np.ndarray,
    pnl_short: np.ndarray,
    horizon_bars: int,
    eligible_mask: np.ndarray | None = None,
    hold_bars_long: np.ndarray | None = None,
    hold_bars_short: np.ndarray | None = None,
    min_trades: int = 0,
) -> float:
    """Search for the best decision threshold maximizing validation performance."""
    best_threshold = 0.50
    t_0, _, pf_0, pnl_0 = simulate_oos_backtest(
        probs_long,
        probs_short,
        pnl_long,
        pnl_short,
        horizon_bars,
        0.50,
        eligible_mask,
        hold_bars_long=hold_bars_long,
        hold_bars_short=hold_bars_short,
    )
    best_any_score = (pnl_0, pf_0, t_0)
    best_any_th = 0.50
    best_min_score = (-1e12, 0.0, 0)
    best_min_th: float | None = None

    for th in CANDIDATE_THRESHOLDS:
        trades, _, pf, net_pnl = simulate_oos_backtest(
            probs_long,
            probs_short,
            pnl_long,
            pnl_short,
            horizon_bars,
            th,
            eligible_mask,
            hold_bars_long=hold_bars_long,
            hold_bars_short=hold_bars_short,
        )
        score = (net_pnl, pf, trades)
        if score > best_any_score:
            best_any_score = score
            best_any_th = th
        if trades >= min_trades and score > best_min_score:
            best_min_score = score
            best_min_th = th

    return best_min_th if best_min_th is not None else best_any_th


def _fit_calibrated_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    random_state: int = 42,
    target_prior: float | None = None,
    recency_decay: float = 0.0,
) -> Any:
    """Train regularized XGBClassifier with symmetric logit-prior calibration & recency weighting."""
    unique_train = np.unique(y_train)
    if len(unique_train) < 2:
        dummy = DummyClassifier(strategy="prior")
        dummy.fit(X_train, y_train)
        return CalibratedModelWrapper(dummy, default_class=int(unique_train[0]))

    large_sample = len(X_train) >= 400
    xgb = XGBClassifier(
        n_estimators=150,
        max_depth=3,
        min_child_weight=25 if large_sample else 5,
        reg_lambda=8.0 if large_sample else 2.0,
        learning_rate=0.03 if large_sample else 0.05,
        subsample=0.75 if large_sample else 0.8,
        colsample_bytree=0.75 if large_sample else 0.8,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    sw = _compute_recency_weights(len(y_train), recency_decay)
    xgb.fit(X_train, y_train, sample_weight=sw)

    p_tr = float(
        np.clip(
            np.average(y_train, weights=sw) if sw is not None else np.mean(y_train),
            0.05,
            0.95,
        )
    )
    if target_prior is not None:
        p_tgt = float(np.clip(target_prior, 0.05, 0.95))
    elif len(y_val) > 0 and len(np.unique(y_val)) >= 2:
        p_tgt = float(np.clip(np.mean(y_val), 0.05, 0.95))
    else:
        p_tgt = p_tr

    shift = float(np.log(p_tgt / (1.0 - p_tgt)) - np.log(p_tr / (1.0 - p_tr)))
    return LogitPriorCalibratedModel(xgb, logit_shift=shift)


def _atomic_dump_joblib(obj: Any, target_path: Path) -> None:
    """Atomically save an object to disk via joblib."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_suffix(f".tmp.{os.getpid()}.{time.time_ns()}")
    try:
        joblib.dump(obj, temp_path)
        os.replace(temp_path, target_path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def _atomic_write_json(content: str, target_path: Path) -> None:
    """Atomically write text/JSON content to disk."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_suffix(f".tmp.{os.getpid()}.{time.time_ns()}")
    try:
        temp_path.write_text(content, encoding="utf-8")
        os.replace(temp_path, target_path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def train_and_validate_mode(
    mode: StrategyMode,
    df: pd.DataFrame,
    htf_df: pd.DataFrame | None,
    models_dir: Path | str,
    spread_cost_usd: float = 0.30,
    min_pf: float = 1.05,
    min_trades: int = 20,
    require_killzone: bool = False,
    min_sl_usd: float = 0.0,
    max_sl_usd: float = 0.0,
    pre_be_timestop_minutes: int = 0,
    lot_total: float = 0.02,
    h1_df: pd.DataFrame | None = None,
    h4_df: pd.DataFrame | None = None,
    smc_gate_enabled: bool = False,
    use_htf_veto: bool = False,
    killzone_threshold_floor: float = 0.0,
    killzone_threshold_cap: float = 0.0,
    off_killzone_threshold_boost: float = 0.0,
    b2_layering: bool = False,
    cent_lot_min: float = 0.0,
    cent_lot_max: float = 0.0,
    tiered_min_sl_usd: float = 0.0,
    tiered_sl_prob_boost: float = 0.04,
    min_prob_gap: float = 0.0,
    ny_min_prob_gap: float = 0.0,
    recency_decay: float = 0.0,
    flash_spike_atr_mult: float = 0.0,
    loss_cooldown_minutes: int = 0,
    sleeve2_enabled: bool = False,
    sleeve2_min_prob: float = 0.40,
    sleeve2_min_gap: float = 0.03,
    h4_ranging_veto: bool = False,
    block_ny_counter_trend: bool = False,
    sleeve2_allow_layer: bool = False,
) -> TrainedBundle:
    """Train regime & direction models, run walk-forward OOS validation, and apply gating/rollback."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    spec = MODE_SPECS[mode]

    # 1. Compute causal features, Triple-Barrier training labels, and Variant E split-TP PnL
    features_df = compute_features(df, htf_df=htf_df)
    y_l, y_s, _, _ = compute_triple_barrier_outcomes(
        features_df,
        sl_atr=spec.sl_atr,
        tp_atr=spec.tp_atr,
        horizon_bars=spec.horizon_bars,
        spread_cost_usd=spread_cost_usd,
    )
    pnl_l, pnl_s, hold_l, hold_s = compute_split_tp_outcomes(
        features_df,
        sl_atr=spec.sl_atr,
        tp1_atr=spec.tp1_atr,
        tp2_atr=spec.tp2_atr,
        trail_atr=spec.trail_atr,
        be_buffer_usd=spec.be_buffer_usd,
        runner_horizon_bars=spec.runner_horizon_bars,
        spread_cost_usd=spread_cost_usd,
        lot_total=lot_total,
        return_durations=True,
    )

    # Drop last runner_horizon_bars rows (incomplete forward horizon)
    tail_drop = max(spec.horizon_bars, spec.runner_horizon_bars)
    valid_len = len(features_df) - tail_drop
    if valid_len < 30:
        raise ValueError(
            f"Insufficient bars ({valid_len}) after dropping warmup and horizon bars."
        )

    features_df = features_df.iloc[:valid_len].reset_index(drop=True)
    y_l = y_l[:valid_len]
    y_s = y_s[:valid_len]
    pnl_l = pnl_l[:valid_len]
    pnl_s = pnl_s[:valid_len]
    hold_l = hold_l[:valid_len]
    hold_s = hold_s[:valid_len]

    # 2. Chronological split: 60% train / 20% val / 20% OOS test with purged embargo
    n = valid_len
    embargo = tail_drop
    train_end = max(10, int(n * 0.60))
    val_start = min(n - 10, train_end + embargo)
    val_end = min(n - 5, max(val_start + 5, int(n * 0.80)))
    oos_start = min(n - 2, val_end + embargo)
    oos_end = n

    train_slice = slice(0, train_end)
    val_slice = slice(val_start, val_end)
    oos_slice = slice(oos_start, oos_end)

    # 3. Fit RegimeModel on train split ONLY
    X_regime = features_df[list(REGIME_COLUMNS)].to_numpy(dtype=float)
    regime_model = RegimeModel.fit(X_regime[train_slice], random_state=42)
    regime_probs, regime_labels = regime_model.predict_proba_causal(X_regime)

    # Construct model features X_full: 41 feature cols + 3 regime prob cols = 44 columns
    X_features = features_df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    X_full = np.column_stack([X_features, regime_probs])
    full_feature_cols = list(FEATURE_COLUMNS) + ["p_trending", "p_ranging", "p_volatile"]

    # 4. Train calibrated XGBoost models with symmetric train-slice prior (prevents LONG/SHORT skew)
    tr_sw = _compute_recency_weights(train_end, recency_decay)
    sym_prior = 0.5 * (
        float(np.average(y_l[train_slice], weights=tr_sw) if tr_sw is not None else np.mean(y_l[train_slice]))
        + float(np.average(y_s[train_slice], weights=tr_sw) if tr_sw is not None else np.mean(y_s[train_slice]))
    )
    model_long = _fit_calibrated_xgb(
        X_full[train_slice],
        y_l[train_slice],
        X_full[val_slice],
        y_l[val_slice],
        random_state=42,
        target_prior=sym_prior,
        recency_decay=recency_decay,
    )
    model_short = _fit_calibrated_xgb(
        X_full[train_slice],
        y_s[train_slice],
        X_full[val_slice],
        y_s[val_slice],
        random_state=42,
        target_prior=sym_prior,
        recency_decay=recency_decay,
    )

    # Construct live execution eligibility mask (KillZone, max SL volatility cap, and M5 HTF alignment)
    eligible_mask: np.ndarray | None = None
    bar_ok = np.ones(valid_len, dtype=bool)
    if (max_sl_usd > 0.0 or min_sl_usd > 0.0) and "atr_14" in features_df.columns:
        atr_vals = np.maximum(features_df["atr_14"].to_numpy(dtype=float), 0.5)
        if max_sl_usd > 0.0:
            bar_ok &= (spec.sl_atr * atr_vals) <= max_sl_usd
        eff_min_sl = tiered_min_sl_usd if (0.0 < tiered_min_sl_usd < min_sl_usd) else min_sl_usd
        if eff_min_sl > 0.0:
            bar_ok &= (spec.sl_atr * atr_vals) >= eff_min_sl
    if require_killzone and "t" in features_df.columns:
        ts_vals = features_df["t"].to_numpy(dtype=int)
        kz_flags = np.array(
            [evaluate_session(datetime.fromtimestamp(int(ts), tz=timezone.utc)).in_killzone for ts in ts_vals],
            dtype=bool,
        )
        bar_ok &= kz_flags

    if use_htf_veto and "htf_ema_21_50_diff" in features_df.columns:
        htf_diff = features_df["htf_ema_21_50_diff"].to_numpy(dtype=float)
        eligible_mask = np.column_stack([(htf_diff >= 0.0) & bar_ok, (htf_diff <= 0.0) & bar_ok])
    elif not np.all(bar_ok):
        eligible_mask = bar_ok

    # 5. Search best threshold & evaluate OOS using finalized strategy rules when enabled
    probs_val_l = model_long.predict_proba(X_full[val_slice])[:, 1]
    probs_val_s = model_short.predict_proba(X_full[val_slice])[:, 1]
    probs_oos_l = model_long.predict_proba(X_full[oos_slice])[:, 1]
    probs_oos_s = model_short.predict_proba(X_full[oos_slice])[:, 1]
    min_val_trades = min(12, max(3, len(pnl_l[val_slice]) // 100))

    use_finalized = bool(
        smc_gate_enabled
        or b2_layering
        or killzone_threshold_floor > 0.0
        or off_killzone_threshold_boost > 0.0
    )
    if use_finalized and valid_len >= 18000:
        m15_src = htf_df if htf_df is not None else df
        sim_kwargs_3f: dict[str, Any] = {
            "m15_df": m15_src,
            "h1_df": h1_df,
            "h4_df": h4_df,
            "spread_cost_usd": spread_cost_usd,
            "require_killzone": require_killzone,
            "min_sl_usd": min_sl_usd,
            "max_sl_usd": max_sl_usd,
            "pre_be_timestop_minutes": pre_be_timestop_minutes,
            "smc_gate_enabled": smc_gate_enabled,
            "use_htf_veto": use_htf_veto,
            "killzone_threshold_floor": killzone_threshold_floor,
            "off_killzone_threshold_boost": off_killzone_threshold_boost,
            "b2_layering": b2_layering,
            "cent_lot_min": cent_lot_min,
            "cent_lot_max": cent_lot_max,
            "fallback_lot": lot_total,
            "tiered_min_sl_usd": tiered_min_sl_usd,
            "tiered_sl_prob_boost": tiered_sl_prob_boost,
            "regime_labels": np.asarray(regime_labels),
            "min_prob_gap": min_prob_gap,
            "ny_min_prob_gap": ny_min_prob_gap,
            "flash_spike_atr_mult": flash_spike_atr_mult,
            "loss_cooldown_minutes": loss_cooldown_minutes,
            "sleeve2_enabled": sleeve2_enabled,
            "sleeve2_min_prob": sleeve2_min_prob,
            "sleeve2_min_gap": sleeve2_min_gap,
            "h4_ranging_veto": h4_ranging_veto,
            "block_ny_counter_trend": block_ny_counter_trend,
            "sleeve2_allow_layer": sleeve2_allow_layer,
        }
        oos_trades, oos_wr, oos_pf, oos_net_pnl, best_th = _evaluate_3fold_finalized_oos(
            features_df,
            X_features,
            X_regime,
            y_l,
            y_s,
            mode,
            embargo,
            killzone_threshold_cap=killzone_threshold_cap,
            sim_kwargs=sim_kwargs_3f,
            recency_decay=recency_decay,
        )
        # Fit production models on all n closed bars (no held-out Platt slice needed)
        fin_tr = slice(0, n)
        regime_model = RegimeModel.fit(X_regime[fin_tr], random_state=42)
        fin_rp, _ = regime_model.predict_proba_causal(X_regime)
        X_fin = np.column_stack([X_features, fin_rp])
        fin_sw = _compute_recency_weights(n, recency_decay)
        fin_prior = 0.5 * (
            float(np.average(y_l[fin_tr], weights=fin_sw) if fin_sw is not None else np.mean(y_l[fin_tr]))
            + float(np.average(y_s[fin_tr], weights=fin_sw) if fin_sw is not None else np.mean(y_s[fin_tr]))
        )
        model_long = _fit_calibrated_xgb(
            X_fin[fin_tr],
            y_l[fin_tr],
            X_fin[-10:],
            y_l[-10:],
            random_state=42,
            target_prior=fin_prior,
            recency_decay=recency_decay,
        )
        model_short = _fit_calibrated_xgb(
            X_fin[fin_tr],
            y_s[fin_tr],
            X_fin[-10:],
            y_s[-10:],
            random_state=42,
            target_prior=fin_prior,
            recency_decay=recency_decay,
        )
    elif use_finalized:
        m15_src = htf_df if htf_df is not None else df
        sim_kwargs: dict[str, Any] = {
            "m15_df": m15_src,
            "h1_df": h1_df,
            "h4_df": h4_df,
            "spread_cost_usd": spread_cost_usd,
            "require_killzone": require_killzone,
            "min_sl_usd": min_sl_usd,
            "max_sl_usd": max_sl_usd,
            "pre_be_timestop_minutes": pre_be_timestop_minutes,
            "smc_gate_enabled": smc_gate_enabled,
            "use_htf_veto": use_htf_veto,
            "killzone_threshold_floor": killzone_threshold_floor,
            "off_killzone_threshold_boost": off_killzone_threshold_boost,
            "b2_layering": b2_layering,
            "cent_lot_min": cent_lot_min,
            "cent_lot_max": cent_lot_max,
            "fallback_lot": lot_total,
            "tiered_min_sl_usd": tiered_min_sl_usd,
            "tiered_sl_prob_boost": tiered_sl_prob_boost,
            "regime_labels": np.asarray(regime_labels),
            "min_prob_gap": min_prob_gap,
            "ny_min_prob_gap": ny_min_prob_gap,
            "flash_spike_atr_mult": flash_spike_atr_mult,
            "loss_cooldown_minutes": loss_cooldown_minutes,
            "sleeve2_enabled": sleeve2_enabled,
            "sleeve2_min_prob": sleeve2_min_prob,
            "sleeve2_min_gap": sleeve2_min_gap,
            "h4_ranging_veto": h4_ranging_veto,
            "block_ny_counter_trend": block_ny_counter_trend,
            "sleeve2_allow_layer": sleeve2_allow_layer,
        }
        best_th = search_best_finalized_threshold(
            features_df,
            val_slice,
            probs_val_l,
            probs_val_s,
            mode,
            min_trades=min_val_trades,
            killzone_threshold_cap=killzone_threshold_cap,
            **sim_kwargs,
        )
        oos_trades, oos_wr, oos_pf, oos_net_pnl = simulate_finalized_oos_backtest(
            features_df,
            oos_slice,
            probs_oos_l,
            probs_oos_s,
            mode,
            best_th,
            **sim_kwargs,
        )
    else:
        val_mask = eligible_mask[val_slice] if eligible_mask is not None else None
        best_th = search_best_threshold(
            probs_val_l,
            probs_val_s,
            pnl_l[val_slice],
            pnl_s[val_slice],
            spec.runner_horizon_bars,
            eligible_mask=val_mask,
            hold_bars_long=hold_l[val_slice],
            hold_bars_short=hold_s[val_slice],
            min_trades=min_val_trades,
        )

        oos_mask = eligible_mask[oos_slice] if eligible_mask is not None else None
        oos_trades, oos_wr, oos_pf, oos_net_pnl = simulate_oos_backtest(
            probs_oos_l,
            probs_oos_s,
            pnl_l[oos_slice],
            pnl_s[oos_slice],
            spec.runner_horizon_bars,
            best_th,
            eligible_mask=oos_mask,
            hold_bars_long=hold_l[oos_slice],
            hold_bars_short=hold_s[oos_slice],
        )

    # 6. Quality gating & automated rollback
    passed = bool((oos_pf >= min_pf) and (oos_trades >= min_trades))
    fail_reasons: list[str] = []
    if not passed:
        if oos_pf < min_pf:
            fail_reasons.append(f"OOS profit factor {oos_pf:.2f} < {min_pf:.2f}")
        if oos_trades < min_trades:
            fail_reasons.append(f"OOS trade count {oos_trades} < {min_trades}")
    fail_reason = "; ".join(fail_reasons)

    metrics = MlMetricsSummary(
        mode=mode,
        trained_at_unix=int(time.time()),
        oos_trades=oos_trades,
        oos_win_rate=oos_wr,
        oos_profit_factor=oos_pf,
        oos_net_pnl_usd=oos_net_pnl,
        chosen_threshold=best_th,
        verified_for_live=passed,
        fail_reason=fail_reason,
    )

    bundle = TrainedBundle(
        mode=mode,
        feature_cols=full_feature_cols,
        regime_model=regime_model,
        xgb_long=model_long,
        xgb_short=model_short,
        threshold=best_th,
        metrics=metrics,
    )

    bundle_path = models_dir / f"{mode.lower()}_bundle.joblib"
    metrics_path = models_dir / f"{mode.lower()}_metrics.json"

    prior_bundle = load_bundle(mode, models_dir)
    prior_verified = (
        prior_bundle is not None and prior_bundle.metrics.verified_for_live is True
    )

    if passed:
        _atomic_dump_joblib(bundle, bundle_path)
        _atomic_write_json(bundle.metrics.model_dump_json(indent=2), metrics_path)
        logger.info(
            f"Successfully saved verified {mode} bundle (PF={oos_pf:.2f}, trades={oos_trades})."
        )
    else:
        if prior_verified:
            logger.warning(
                f"Retrained {mode} failed gate ({fail_reason}); preserving prior verified bundle on disk."
            )
            # Write rejected metrics sidecar without modifying verified .joblib bundle
            _atomic_write_json(
                bundle.metrics.model_dump_json(indent=2),
                models_dir / f"{mode.lower()}_rejected_metrics.json",
            )
        else:
            _atomic_dump_joblib(bundle, bundle_path)
            _atomic_write_json(bundle.metrics.model_dump_json(indent=2), metrics_path)
            logger.warning(
                f"Saved unverified {mode} bundle ({fail_reason}); no prior verified bundle existed."
            )

    return bundle


def load_bundle(mode: StrategyMode, models_dir: Path | str) -> TrainedBundle | None:
    """Load a trained model bundle from disk if available."""
    models_dir = Path(models_dir)
    bundle_path = models_dir / f"{mode.lower()}_bundle.joblib"
    if not bundle_path.is_file():
        return None
    try:
        bundle = joblib.load(bundle_path)
        if isinstance(bundle, TrainedBundle):
            return bundle
        return None
    except Exception as e:
        logger.warning(f"Failed to load bundle from {bundle_path}: {e}")
        return None
