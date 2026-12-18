"""Sleeve 2 Trend-Continuation Momentum Engine (Supertrend 20/3.8 + QQE MOD + H1 + ML)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Sleeve2Result:
    """Outcome of a Sleeve 2 momentum continuation evaluation on a closed M5 bar."""

    allowed: bool
    side: Literal["LONG", "SHORT"] | None
    reason: str
    confluence_score: float = 0.50


def compute_supertrend(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    period: int = 20,
    mult: float = 3.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal Supertrend direction (+1/-1) and trailing line using Wilder ATR."""
    n = len(closes)
    if n == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=float)

    prev_c = np.concatenate([[closes[0]], closes[:-1]])
    tr = np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)),
    )
    atr = pd.Series(tr, dtype=float).ewm(alpha=1.0 / max(1, period), adjust=False).mean().to_numpy(dtype=float)
    hl2 = 0.5 * (highs + lows)
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr

    st_dir = np.ones(n, dtype=int)
    st_line = np.zeros(n, dtype=float)
    f_up = upper.copy()
    f_lo = lower.copy()
    st_line[0] = f_lo[0]

    for i in range(1, n):
        f_up[i] = upper[i] if (upper[i] < f_up[i - 1] or closes[i - 1] > f_up[i - 1]) else f_up[i - 1]
        f_lo[i] = lower[i] if (lower[i] > f_lo[i - 1] or closes[i - 1] < f_lo[i - 1]) else f_lo[i - 1]
        if st_dir[i - 1] == 1:
            if closes[i] < f_lo[i]:
                st_dir[i] = -1
                st_line[i] = f_up[i]
            else:
                st_dir[i] = 1
                st_line[i] = f_lo[i]
        else:
            if closes[i] > f_up[i]:
                st_dir[i] = 1
                st_line[i] = f_lo[i]
            else:
                st_dir[i] = -1
                st_line[i] = f_up[i]

    return st_dir, st_line


def compute_qqe_mod(
    closes: np.ndarray,
    rsi_len: int = 6,
    smooth: int = 5,
    dar_mult: float = 3.0,
    bb_len: int = 50,
    bb_mult: float = 0.35,
    thresh: float = 3.0,
) -> np.ndarray:
    """Compute causal QQE MOD directional histogram state (+1 bull, -1 bear, 0 gray chop)."""
    n = len(closes)
    if n == 0:
        return np.empty(0, dtype=int)

    s = pd.Series(closes, dtype=float)
    delta = s.diff().fillna(0.0)
    up = delta.clip(lower=0.0).ewm(alpha=1.0 / max(1, rsi_len), adjust=False).mean()
    dn = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / max(1, rsi_len), adjust=False).mean()
    rs = up / dn.replace(0.0, np.nan)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)
    rsi_ma = rsi.ewm(span=max(1, smooth), adjust=False).mean()

    atr_rsi = rsi_ma.diff().abs().fillna(0.0)
    wilder_period = max(2, rsi_len * 2 - 1)
    ma_atr = atr_rsi.ewm(span=wilder_period, adjust=False).mean()
    dar = ma_atr.ewm(span=wilder_period, adjust=False).mean() * dar_mult

    rma = rsi_ma.to_numpy(dtype=float)
    d1 = dar.to_numpy(dtype=float)

    lb = np.zeros(n, dtype=float)
    sb = np.zeros(n, dtype=float)
    q1 = np.zeros(n, dtype=float)
    trend = np.ones(n, dtype=int)

    for i in range(1, n):
        nlb = rma[i] - d1[i]
        nsb = rma[i] + d1[i]
        lb[i] = max(nlb, lb[i - 1]) if (rma[i - 1] > lb[i - 1] and rma[i] > lb[i - 1]) else nlb
        sb[i] = min(nsb, sb[i - 1]) if (rma[i - 1] < sb[i - 1] and rma[i] < sb[i - 1]) else nsb
        if rma[i] > sb[i - 1]:
            trend[i] = 1
        elif rma[i] < lb[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]
        q1[i] = lb[i] if trend[i] == 1 else sb[i]

    q1_s = pd.Series(q1 - 50.0, dtype=float)
    bb_basis = q1_s.rolling(bb_len, min_periods=min(10, bb_len)).mean().fillna(0.0).to_numpy(dtype=float)
    bb_std = q1_s.rolling(bb_len, min_periods=min(10, bb_len)).std().fillna(0.0).to_numpy(dtype=float)

    val = rma - 50.0
    qqe_dir = np.zeros(n, dtype=int)
    qqe_dir[(val > bb_basis + bb_mult * bb_std) & (val > thresh)] = 1
    qqe_dir[(val < bb_basis - bb_mult * bb_std) & (val < -thresh)] = -1
    return qqe_dir


def evaluate_sleeve2_bar(
    idx: int,
    opens: np.ndarray,
    closes: np.ndarray,
    atrs: np.ndarray,
    st_dir: np.ndarray,
    st_line: np.ndarray,
    qqe_dir: np.ndarray,
    h1_trend: str,
    prob_long: float,
    prob_short: float,
    *,
    ml_min_prob: float = 0.40,
    ml_min_gap: float = 0.03,
    max_st_atr_dist: float = 4.0,
) -> Sleeve2Result:
    """Evaluate Sleeve 2 (fresh QQE flip + Supertrend + H1 trend + light ML agreement)."""
    if idx < 1 or idx >= len(closes):
        return Sleeve2Result(allowed=False, side=None, reason="S2: insufficient bars")

    sd = int(st_dir[idx])
    qd = int(qqe_dir[idx])
    qd_prev = int(qqe_dir[idx - 1])
    if qd == 0 or qd != sd or qd_prev == sd:
        return Sleeve2Result(allowed=False, side=None, reason="S2: no fresh QQE+ST flip")

    side: Literal["LONG", "SHORT"] = "LONG" if sd == 1 else "SHORT"
    if side == "LONG" and closes[idx] <= opens[idx]:
        return Sleeve2Result(allowed=False, side=None, reason="S2: candle body not bullish")
    if side == "SHORT" and closes[idx] >= opens[idx]:
        return Sleeve2Result(allowed=False, side=None, reason="S2: candle body not bearish")

    atr_val = max(float(atrs[idx]), 0.5)
    dist_st = abs(float(closes[idx]) - float(st_line[idx])) / atr_val
    if dist_st > max_st_atr_dist:
        return Sleeve2Result(allowed=False, side=None, reason=f"S2: extended {dist_st:.1f}x > {max_st_atr_dist:.1f}x ST")

    want_h1 = "BULLISH" if side == "LONG" else "BEARISH"
    if h1_trend != want_h1:
        return Sleeve2Result(allowed=False, side=None, reason=f"S2: H1={h1_trend} != {want_h1}")

    wp, op = (prob_long, prob_short) if side == "LONG" else (prob_short, prob_long)
    gap = wp - op
    if wp < ml_min_prob or gap < ml_min_gap:
        return Sleeve2Result(
            allowed=False,
            side=None,
            reason=f"S2: ML P={wp:.2f} gap={gap:.2f} < {ml_min_prob:.2f}/{ml_min_gap:.2f}",
        )

    return Sleeve2Result(
        allowed=True,
        side=side,
        reason=f"S2-Mom [ST20/3.8+QQE+H1={h1_trend}]",
        confluence_score=0.50,
    )
