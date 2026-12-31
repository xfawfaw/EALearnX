"""Isolated 17-month offline benchmark for TRUE-SCALP with-trend M5 micro-pullback strategies.

Strict true-scalp profile (NOT intraday):
- Holding cap: max_hold <= 45 min (6 bars=30m for QUICK_1.2R, 9 bars=45m for FIX_1.5R / SPLIT_TRAIL)
- Tight SL band: strictly [$2.00, $6.00] (setups requiring wider stops are REJECTED, never shrunk)
- Single position at a time (zero layering / pyramiding)
- Zero modifications to live INTRADAY_MODE, journal.db, runtime_state.json, or models/.

Uses cached Phase 2 deep MT5 XAUUSDm datasets (~100k M5 bars, 2025-07-25 -> 2026-12-22).
Outputs structured results to data/research/phase2/m5_pullback_scalp_results.json.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.research_scalping import (  # noqa: E402
    CostScenario,
    RESEARCH_DIR,
    SYMBOL,
    SignalCandidate,
    TradeRecord,
    _pf_and_wr,
    build_htf_features,
    fetch_or_load_cftc_cot,
    prepare_base_dataframe,
)
from scripts.research_scalping_phase2 import (  # noqa: E402
    M5_PHASE1_START,
    PHASE2_COSTS,
    PHASE2_DIR,
    simulate_500k_cent_vs_standard,
)

SCALP_MIN_SL = 2.00
SCALP_MAX_SL = 6.00
LOSS_COOLDOWN_BARS = 2  # 10 min cool-down after a scalp loss
N_BLOCKS = 8
OUTPUT_JSON = PHASE2_DIR / "m5_pullback_scalp_results.json"

ExitProfile = Literal["QUICK_1.2R", "FIX_1.5R", "SPLIT_TRAIL"]
EXIT_PROFILES: tuple[ExitProfile, ...] = ("QUICK_1.2R", "FIX_1.5R", "SPLIT_TRAIL")


def load_cached_phase2_data() -> tuple[dict[str, pd.DataFrame], dict[str, Any], pd.DataFrame]:
    """Load cached Phase 2 deep CSVs, symbol specs, and CFTC COT (fail fast if missing)."""
    specs_path = RESEARCH_DIR / "symbol_specs.json"
    if not specs_path.exists():
        raise FileNotFoundError(f"Missing cached specs: {specs_path}")
    specs = json.loads(specs_path.read_text(encoding="utf-8"))
    dfs: dict[str, pd.DataFrame] = {}
    for tf in ("M5", "M15", "H1"):
        p = PHASE2_DIR / f"{SYMBOL}_{tf}_deep.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing cached Phase 2 dataset: {p}")
        dfs[tf] = pd.read_csv(p)
    cot_df = fetch_or_load_cftc_cot(refresh=False)
    return dfs, specs, cot_df


def build_m15_trend_feature(m15_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal M15 trend via EMA9 vs EMA21 stamped at M15 bar close_time."""
    m15 = m15_df.copy().sort_values("close_time").reset_index(drop=True)
    c = m15["close"].astype(float)
    e9 = c.ewm(span=9, adjust=False).mean()
    e21 = c.ewm(span=21, adjust=False).mean()
    m15["m15_trend"] = np.where(e9 > e21, "BULLISH", np.where(e9 < e21, "BEARISH", "RANGING"))
    return m15[["close_time", "m15_trend"]].copy()


def _strict_scalp_sl(
    side: Literal["LONG", "SHORT"],
    entry: float,
    raw_sl: float,
) -> tuple[float, float] | None:
    """Validate strict scalp stop [$2.00, $6.00]; reject wider setups instead of shrinking."""
    dist = (entry - raw_sl) if side == "LONG" else (raw_sl - entry)
    if dist <= 0.0 or dist > SCALP_MAX_SL:
        return None
    dist = max(SCALP_MIN_SL, dist)
    sl_p = (entry - dist) if side == "LONG" else (entry + dist)
    return round(sl_p, 3), round(dist, 3)


def _cand(
    i: int,
    side: Literal["LONG", "SHORT"],
    entry_type: Literal["LIMIT", "MARKET"],
    entry: float,
    sl_p: float,
    sl_d: float,
    ttl: int,
    tag: str,
    df_cols: dict[str, np.ndarray],
) -> SignalCandidate:
    return SignalCandidate(
        bar_idx=i,
        side=side,
        entry_type=entry_type,
        entry_price=round(entry, 3),
        sl_price=sl_p,
        tp_price=round(entry + sl_d * 1.5 if side == "LONG" else entry - sl_d * 1.5, 3),
        sl_dist=sl_d,
        rr=1.5,
        ttl_bars=ttl,
        max_hold_bars=9,
        tag=tag,
        in_kz=bool(df_cols["in_kz"][i]),
        h1_trend=str(df_cols["h1_tr"][i]),
        h1_pd=float(df_cols["h1_pd"][i]),
        cot_mm_net=float(df_cols["cot_net"][i]),
        cot_mm_wow=float(df_cols["cot_wow"][i]),
        cot_mm_z52=float(df_cols["cot_z"][i]),
    )


def _cols(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "o": df["open"].to_numpy(float),
        "h": df["high"].to_numpy(float),
        "l": df["low"].to_numpy(float),
        "c": df["close"].to_numpy(float),
        "atr": df["atr"].to_numpy(float),
        "atr_rank": df["atr_pct_rank"].to_numpy(float),
        "rvol": df["rvol"].to_numpy(float),
        "ema9": df["ema9"].to_numpy(float),
        "ema21": df["ema21"].to_numpy(float),
        "loc_sh": df["loc_sh"].to_numpy(float),
        "loc_sl": df["loc_sl"].to_numpy(float),
        "in_kz": df["in_scalp_kz"].to_numpy(bool),
        "hr": df["utc_hour"].to_numpy(int),
        "mn": df["utc_min"].to_numpy(int),
        "wd": df["utc_weekday"].to_numpy(int),
        "h1_tr": df["h1_trend"].to_numpy(),
        "m15_tr": df["m15_trend"].to_numpy(),
        "h1_pd": df["h1_pd"].to_numpy(float),
        "cot_net": df["mm_net"].to_numpy(float),
        "cot_wow": df["mm_wow_delta"].to_numpy(float),
        "cot_z": df["mm_z52"].to_numpy(float),
    }


def gen_s1_impulse_fvg_pb(df: pd.DataFrame) -> list[SignalCandidate]:
    """S1: Kill-Zone + H1&M15 trend + ATR rank [0.20,0.85] -> displacement FVG -> limit at 70% near-edge."""
    d = _cols(df)
    n = len(df)
    sigs: list[SignalCandidate] = []
    for i in range(20, n - 2):
        if not d["in_kz"][i]:
            continue
        ar = d["atr_rank"][i]
        if ar < 0.20 or ar > 0.85 or d["rvol"][i] < 1.1:
            continue
        h1t, m15t = d["h1_tr"][i], d["m15_tr"][i]
        if h1t != m15t or h1t not in ("BULLISH", "BEARISH"):
            continue

        atr = max(d["atr"][i], 0.5)
        o, h, lo, c = d["o"][i], d["h"][i], d["l"][i], d["c"][i]
        rng = max(h - lo, 1e-6)
        body = abs(c - o)
        if body / rng < 0.55 or rng < 1.0 * atr:
            continue

        if h1t == "BULLISH" and c > o:
            gap = lo - d["h"][i - 2]
            if gap >= 0.35:
                gap_lo, gap_hi = d["h"][i - 2], lo
                entry = gap_lo + 0.70 * gap
                res = _strict_scalp_sl("LONG", entry, gap_lo - 0.25)
                if res is not None and entry < c:
                    sigs.append(_cand(i, "LONG", "LIMIT", entry, res[0], res[1], 2, "S1_FVG_PB", d))
        elif h1t == "BEARISH" and c < o:
            gap = d["l"][i - 2] - h
            if gap >= 0.35:
                gap_lo, gap_hi = h, d["l"][i - 2]
                entry = gap_hi - 0.70 * gap
                res = _strict_scalp_sl("SHORT", entry, gap_hi + 0.25)
                if res is not None and entry > c:
                    sigs.append(_cand(i, "SHORT", "LIMIT", entry, res[0], res[1], 2, "S1_FVG_PB", d))
    return sigs


def gen_s2_micro_bos_50retest(df: pd.DataFrame) -> list[SignalCandidate]:
    """S2: Kill-Zone + H1&M15 trend + ATR rank [0.20,0.85] -> M5 micro BOS -> limit at 50% candle body."""
    d = _cols(df)
    n = len(df)
    sigs: list[SignalCandidate] = []
    for i in range(20, n - 2):
        if not d["in_kz"][i]:
            continue
        ar = d["atr_rank"][i]
        if ar < 0.20 or ar > 0.85:
            continue
        h1t, m15t = d["h1_tr"][i], d["m15_tr"][i]
        if h1t != m15t or h1t not in ("BULLISH", "BEARISH"):
            continue

        atr = max(d["atr"][i], 0.5)
        o, h, lo, c = d["o"][i], d["h"][i], d["l"][i], d["c"][i]
        rng = max(h - lo, 1e-6)
        body = abs(c - o)
        if body / rng < 0.60 or rng < 0.9 * atr or rng > 2.2 * atr:
            continue

        if h1t == "BULLISH" and c > o and not np.isnan(d["loc_sh"][i]):
            if c > d["loc_sh"][i] and d["c"][i - 1] <= d["loc_sh"][i]:
                entry = 0.5 * (o + c)
                res = _strict_scalp_sl("LONG", entry, lo - 0.25)
                if res is not None:
                    sigs.append(_cand(i, "LONG", "LIMIT", entry, res[0], res[1], 2, "S2_BOS_50", d))
        elif h1t == "BEARISH" and c < o and not np.isnan(d["loc_sl"][i]):
            if c < d["loc_sl"][i] and d["c"][i - 1] >= d["loc_sl"][i]:
                entry = 0.5 * (o + c)
                res = _strict_scalp_sl("SHORT", entry, h + 0.25)
                if res is not None:
                    sigs.append(_cand(i, "SHORT", "LIMIT", entry, res[0], res[1], 2, "S2_BOS_50", d))
    return sigs


def gen_s3_ema_rejection(df: pd.DataFrame, entry_type: Literal["LIMIT", "MARKET"]) -> list[SignalCandidate]:
    """S3: Kill-Zone + H1&M15 trend + M5 EMA9/21 ribbon pullback rejection (LIMIT 35% vs MARKET)."""
    d = _cols(df)
    n = len(df)
    sigs: list[SignalCandidate] = []
    tag = "S3_EMA_LIM" if entry_type == "LIMIT" else "S3_EMA_MKT"
    for i in range(25, n - 2):
        if not d["in_kz"][i]:
            continue
        h1t, m15t = d["h1_tr"][i], d["m15_tr"][i]
        if h1t != m15t or h1t not in ("BULLISH", "BEARISH"):
            continue

        atr = max(d["atr"][i], 0.5)
        e9, e21 = d["ema9"][i], d["ema21"][i]
        if abs(e9 - e21) < 0.25 * atr:
            continue

        o, h, lo, c = d["o"][i], d["h"][i], d["l"][i], d["c"][i]
        rng = max(h - lo, 1e-6)
        lo_wick = min(o, c) - lo
        hi_wick = h - max(o, c)

        if h1t == "BULLISH" and e9 > e21:
            pulled_into = (lo <= e9) and (lo >= e21 - 0.15 * atr)
            close_pos = (c - lo) / rng
            if pulled_into and c > e9 and close_pos >= 0.65 and lo_wick / rng >= 0.30:
                entry = (c - 0.35 * rng) if entry_type == "LIMIT" else c
                res = _strict_scalp_sl("LONG", entry, lo - 0.25)
                if res is not None:
                    sigs.append(_cand(i, "LONG", entry_type, entry, res[0], res[1], 2 if entry_type == "LIMIT" else 1, tag, d))
        elif h1t == "BEARISH" and e9 < e21:
            pulled_into = (h >= e9) and (h <= e21 + 0.15 * atr)
            close_pos = (h - c) / rng
            if pulled_into and c < e9 and close_pos >= 0.65 and hi_wick / rng >= 0.30:
                entry = (c + 0.35 * rng) if entry_type == "LIMIT" else c
                res = _strict_scalp_sl("SHORT", entry, h + 0.25)
                if res is not None:
                    sigs.append(_cand(i, "SHORT", entry_type, entry, res[0], res[1], 2 if entry_type == "LIMIT" else 1, tag, d))
    return sigs


def gen_s4_open_drive_pb(df: pd.DataFrame) -> list[SignalCandidate]:
    """S4: London Open (07:00-08:30) / NY Open (12:00-13:30) + M15 trend -> 6-bar break -> limit retest."""
    d = _cols(df)
    n = len(df)
    box_hi = pd.Series(d["h"]).shift(1).rolling(6).max().to_numpy(float)
    box_lo = pd.Series(d["l"]).shift(1).rolling(6).min().to_numpy(float)
    sigs: list[SignalCandidate] = []
    for i in range(20, n - 2):
        wd = int(d["wd"][i])
        if wd >= 5:
            continue
        hm = int(d["hr"][i]) * 60 + int(d["mn"][i])
        in_open = (420 <= hm < 510) or (720 <= hm < 810)
        if not in_open:
            continue
        m15t = d["m15_tr"][i]
        if m15t not in ("BULLISH", "BEARISH") or d["rvol"][i] < 1.2:
            continue
        if np.isnan(box_hi[i]) or np.isnan(box_lo[i]):
            continue

        atr = max(d["atr"][i], 0.5)
        o, h, lo, c = d["o"][i], d["h"][i], d["l"][i], d["c"][i]
        rng = max(h - lo, 1e-6)
        body = abs(c - o)
        if body / rng < 0.60 or rng < 1.1 * atr:
            continue

        if m15t == "BULLISH" and c > o and c > box_hi[i]:
            entry = float(box_hi[i])
            res = _strict_scalp_sl("LONG", entry, lo - 0.25)
            if res is not None and entry < c:
                sigs.append(_cand(i, "LONG", "LIMIT", entry, res[0], res[1], 3, "S4_OPEN_DRV", d))
        elif m15t == "BEARISH" and c < o and c < box_lo[i]:
            entry = float(box_lo[i])
            res = _strict_scalp_sl("SHORT", entry, h + 0.25)
            if res is not None and entry > c:
                sigs.append(_cand(i, "SHORT", "LIMIT", entry, res[0], res[1], 3, "S4_OPEN_DRV", d))
    return sigs


def simulate_scalp(
    df: pd.DataFrame,
    signals: list[SignalCandidate],
    cost: CostScenario,
    exit_profile: ExitProfile,
    idr_per_usd: float,
) -> tuple[list[TradeRecord], dict[str, Any]]:
    """Exact MT5 Bid-OHLC execution for QUICK_1.2R, FIX_1.5R, and SPLIT_TRAIL true-scalp profiles."""
    opens = df["open"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    closes = df["close"].to_numpy(float)
    atrs = df["atr"].to_numpy(float)
    times = df["close_time"].to_numpy(np.int64)
    n = len(df)
    block_size = max(1, n // N_BLOCKS)

    if exit_profile == "QUICK_1.2R":
        max_hold, fixed_rr = 6, 1.2
    elif exit_profile == "FIX_1.5R":
        max_hold, fixed_rr = 9, 1.5
    else:
        max_hold, fixed_rr = 9, 1.5

    trades: list[TradeRecord] = []
    busy_until_bar = -1
    limit_attempts = 0
    limit_fills = 0

    for s in signals:
        if s.bar_idx <= busy_until_bar or s.bar_idx + 1 >= n:
            continue

        fill_bar = -1
        if s.entry_type == "MARKET":
            fill_bar = s.bar_idx + 1
            slip = cost.market_slip_usd
            entry_fill = (opens[fill_bar] + cost.spread_usd + slip) if s.side == "LONG" else (opens[fill_bar] - slip)
            cost_usd = cost.spread_usd + slip
        else:
            limit_attempts += 1
            slip = cost.limit_slip_usd
            end_ttl = min(n - 1, s.bar_idx + s.ttl_bars)
            for k in range(s.bar_idx + 1, end_ttl + 1):
                if s.side == "LONG" and lows[k] <= s.entry_price - cost.spread_usd:
                    fill_bar = k
                    break
                if s.side == "SHORT" and highs[k] >= s.entry_price + 0.01:
                    fill_bar = k
                    break
            if fill_bar == -1:
                continue
            limit_fills += 1
            entry_fill = (s.entry_price + slip) if s.side == "LONG" else (s.entry_price - slip)
            cost_usd = cost.spread_usd + slip

        end_hold = min(n - 1, fill_bar + max_hold)
        exit_bar = -1
        exit_reason = "TIME"
        exit_price = closes[end_hold] if s.side == "LONG" else (closes[end_hold] + cost.spread_usd)

        if exit_profile != "SPLIT_TRAIL":
            if s.side == "LONG":
                sl_p = entry_fill - s.sl_dist
                tp_p = entry_fill + s.sl_dist * fixed_rr
            else:
                sl_p = entry_fill + s.sl_dist
                tp_p = entry_fill - s.sl_dist * fixed_rr

            for k in range(fill_bar, end_hold + 1):
                if s.side == "LONG":
                    sl_hit = lows[k] <= sl_p
                    tp_hit = highs[k] >= tp_p
                else:
                    sl_hit = (highs[k] + cost.spread_usd) >= sl_p
                    tp_hit = (lows[k] + cost.spread_usd) <= tp_p
                if k == fill_bar:
                    if sl_hit:
                        exit_bar, exit_reason, exit_price = k, "SL", sl_p
                        break
                    continue
                if sl_hit:
                    exit_bar, exit_reason, exit_price = k, "SL", sl_p
                    break
                if tp_hit:
                    exit_bar, exit_reason, exit_price = k, "TP", tp_p
                    break

            if exit_bar == -1:
                exit_bar = end_hold
                exit_reason = "TIME"
                exit_price = closes[exit_bar] if s.side == "LONG" else (closes[exit_bar] + cost.spread_usd)
            net_usd = (exit_price - entry_fill) if s.side == "LONG" else (entry_fill - exit_price)
        else:
            # SPLIT_TRAIL: 50% @ 1.0R -> BE+$0.20 -> ratchet runner SL by 0.75*ATR on favorable bar close
            be_buf = 0.20
            if s.side == "LONG":
                sl_p = entry_fill - s.sl_dist
                tp1_p = entry_fill + s.sl_dist * 1.0
                runner_sl = entry_fill + be_buf
            else:
                sl_p = entry_fill + s.sl_dist
                tp1_p = entry_fill - s.sl_dist * 1.0
                runner_sl = entry_fill - be_buf

            tp1_done = False
            half1 = 0.0
            half2 = 0.0
            for k in range(fill_bar, end_hold + 1):
                if s.side == "LONG":
                    sl_hit = lows[k] <= (runner_sl if tp1_done else sl_p)
                    tp1_hit = (not tp1_done) and (highs[k] >= tp1_p)
                else:
                    sl_hit = (highs[k] + cost.spread_usd) >= (runner_sl if tp1_done else sl_p)
                    tp1_hit = (not tp1_done) and ((lows[k] + cost.spread_usd) <= tp1_p)

                if k == fill_bar:
                    if sl_hit:
                        half1 = half2 = -0.5 * s.sl_dist
                        exit_bar, exit_reason = k, "SL"
                        break
                    continue

                if not tp1_done:
                    if sl_hit:
                        half1 = half2 = -0.5 * s.sl_dist
                        exit_bar, exit_reason = k, "SL"
                        break
                    if tp1_hit:
                        tp1_done = True
                        half1 = 0.5 * s.sl_dist
                        # Tight ratchet from bar close without allowing immediate same-bar stop-out ambiguity
                        trail_d = 0.75 * max(atrs[k], 0.5)
                        if s.side == "LONG":
                            runner_sl = max(runner_sl, closes[k] - trail_d)
                        else:
                            runner_sl = min(runner_sl, (closes[k] + cost.spread_usd) + trail_d)
                        continue
                else:
                    if sl_hit:
                        half2 = 0.5 * ((runner_sl - entry_fill) if s.side == "LONG" else (entry_fill - runner_sl))
                        exit_bar, exit_reason = k, "TP1+TRAIL"
                        break
                    trail_d = 0.75 * max(atrs[k], 0.5)
                    if s.side == "LONG":
                        runner_sl = max(runner_sl, closes[k] - trail_d)
                    else:
                        runner_sl = min(runner_sl, (closes[k] + cost.spread_usd) + trail_d)

            if exit_bar == -1:
                exit_bar = end_hold
                ex_px = closes[exit_bar] if s.side == "LONG" else (closes[exit_bar] + cost.spread_usd)
                rem = (ex_px - entry_fill) if s.side == "LONG" else (entry_fill - ex_px)
                if not tp1_done:
                    half1 = half2 = 0.5 * rem
                    exit_reason = "TIME"
                else:
                    half2 = 0.5 * rem
                    exit_reason = "TP1+TIME"

            net_usd = half1 + half2
            exit_price = entry_fill + net_usd if s.side == "LONG" else entry_fill - net_usd

        b_idx = min(N_BLOCKS - 1, s.bar_idx // block_size)
        trades.append(
            TradeRecord(
                sig_bar=s.bar_idx,
                fill_bar=fill_bar,
                exit_bar=exit_bar,
                open_time=int(times[fill_bar]),
                exit_time=int(times[exit_bar]),
                side=s.side,
                entry_type=s.entry_type,
                entry_price=round(entry_fill, 3),
                sl_price=round(sl_p, 3),
                tp_price=round(entry_fill + s.sl_dist * fixed_rr if s.side == "LONG" else entry_fill - s.sl_dist * fixed_rr, 3),
                sl_dist=s.sl_dist,
                exit_reason=exit_reason,
                gross_usd=round(net_usd + cost_usd, 4),
                cost_usd=round(cost_usd, 4),
                net_usd=round(net_usd, 4),
                net_idr=round(net_usd * idr_per_usd, 2),
                tag=s.tag,
                in_kz=s.in_kz,
                block_idx=b_idx,
            )
        )
        busy_until_bar = exit_bar + (LOSS_COOLDOWN_BARS if net_usd < 0 else 0)

    metrics = _compute_scalp_metrics(df, trades, limit_attempts, limit_fills, len(signals))
    return trades, metrics


def _compute_scalp_metrics(
    df: pd.DataFrame,
    trades: list[TradeRecord],
    limit_attempts: int,
    limit_fills: int,
    raw_signals: int,
) -> dict[str, Any]:
    pnls = [t.net_usd for t in trades]
    wr, pf, net_usd = _pf_and_wr(pnls)
    rmults = [t.net_usd / max(0.1, t.sl_dist) for t in trades]
    holds_min = [max(0.0, (t.exit_bar - t.fill_bar) * 5.0) for t in trades]
    span_days = max(1.0, (int(df["close_time"].iloc[-1]) - int(df["open_time"].iloc[0])) / 86400.0)
    fill_rate = (limit_fills / limit_attempts * 100.0) if limit_attempts > 0 else 100.0

    blocks: list[dict[str, Any]] = []
    pos_blocks = 0
    for b in range(N_BLOCKS):
        bp = [t.net_usd for t in trades if t.block_idx == b]
        b_wr, b_pf, b_net = _pf_and_wr(bp)
        if b_net > 0 and bp:
            pos_blocks += 1
        blocks.append({"block": b + 1, "n": len(bp), "wr": round(b_wr * 100.0, 1), "pf": round(b_pf, 2), "net_usd": round(b_net, 2)})

    long_t = [t.net_usd for t in trades if t.side == "LONG"]
    short_t = [t.net_usd for t in trades if t.side == "SHORT"]
    _, l_pf, l_net = _pf_and_wr(long_t)
    _, s_pf, s_net = _pf_and_wr(short_t)

    prior_t = [t.net_usd for t in trades if t.open_time < M5_PHASE1_START]
    rec_t = [t.net_usd for t in trades if t.open_time >= M5_PHASE1_START]
    _, p_pf, p_net = _pf_and_wr(prior_t)
    _, r_pf, r_net = _pf_and_wr(rec_t)

    hours = df["utc_hour"].to_numpy(int)
    lon_t = [t.net_usd for t in trades if 7 <= hours[t.sig_bar] < 11]
    ny_t = [t.net_usd for t in trades if 12 <= hours[t.sig_bar] < 16]
    _, lon_pf, lon_net = _pf_and_wr(lon_t)
    _, ny_pf, ny_net = _pf_and_wr(ny_t)

    exits = pd.Series([t.exit_reason for t in trades]).value_counts().to_dict() if trades else {}
    return {
        "raw_signals": raw_signals,
        "fill_rate_pct": round(fill_rate, 1),
        "n": len(trades),
        "trades_per_day": round(len(trades) / span_days, 2),
        "wr_pct": round(wr * 100.0, 1),
        "pf": round(pf, 2),
        "mean_r": round(float(np.mean(rmults)), 3) if rmults else 0.0,
        "sum_r": round(float(np.sum(rmults)), 2) if rmults else 0.0,
        "exp_usd": round(net_usd / len(trades), 3) if trades else 0.0,
        "net_usd": round(net_usd, 2),
        "avg_sl_usd": round(float(np.mean([t.sl_dist for t in trades])), 2) if trades else 0.0,
        "max_sl_usd": round(float(np.max([t.sl_dist for t in trades])), 2) if trades else 0.0,
        "median_hold_min": round(float(np.median(holds_min)), 1) if holds_min else 0.0,
        "mean_hold_min": round(float(np.mean(holds_min)), 1) if holds_min else 0.0,
        "pos_blocks": pos_blocks,
        "total_blocks": N_BLOCKS,
        "blocks": blocks,
        "long": {"n": len(long_t), "pf": round(l_pf, 2), "net_usd": round(l_net, 2)},
        "short": {"n": len(short_t), "pf": round(s_pf, 2), "net_usd": round(s_net, 2)},
        "prior_oos": {"n": len(prior_t), "pf": round(p_pf, 2), "net_usd": round(p_net, 2)},
        "recent_p1": {"n": len(rec_t), "pf": round(r_pf, 2), "net_usd": round(r_net, 2)},
        "london": {"n": len(lon_t), "pf": round(lon_pf, 2), "net_usd": round(lon_net, 2)},
        "ny": {"n": len(ny_t), "pf": round(ny_pf, 2), "net_usd": round(ny_net, 2)},
        "exits": {str(k): int(v) for k, v in exits.items()},
    }


def evaluate_true_scalp_gate(real_m: dict[str, Any], bear_m: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "n_ge_200": bool(real_m["n"] >= 200),
        "realistic_pf_ge_1.35": bool(real_m["pf"] >= 1.35),
        "mean_r_ge_0.15": bool(real_m["mean_r"] >= 0.15),
        "bear_pf_ge_1.20": bool(bear_m["pf"] >= 1.20),
        "long_pf_ge_1.15": bool(real_m["long"]["pf"] >= 1.15),
        "short_pf_ge_1.15": bool(real_m["short"]["pf"] >= 1.15),
        "blocks_ge_6_of_8": bool(real_m["pos_blocks"] >= 6),
        "median_hold_le_30m": bool(real_m["median_hold_min"] <= 30.0),
    }
    return {"passed": bool(all(checks.values())), "checks": checks}


def main() -> int:
    dfs, specs, cot_df = load_cached_phase2_data()
    idr_per_usd = float(specs["idr_per_1usd_001lot"])
    margin_std_idr = float(specs["margin_001lot_idr"])

    h1_feat, m15_swings = build_htf_features(dfs["H1"], dfs["M15"])
    m15_trend = build_m15_trend_feature(dfs["M15"])
    base_df = prepare_base_dataframe(dfs["M5"], h1_feat, m15_swings, cot_df, "M5")
    base_df = pd.merge_asof(base_df, m15_trend.sort_values("close_time"), on="close_time", direction="backward")
    base_df["m15_trend"] = base_df["m15_trend"].fillna("RANGING")

    d0 = datetime.fromtimestamp(int(base_df["open_time"].iloc[0]), tz=timezone.utc).strftime("%Y-%m-%d")
    d1 = datetime.fromtimestamp(int(base_df["open_time"].iloc[-1]), tz=timezone.utc).strftime("%Y-%m-%d")
    print(f"=== M5 True-Scalp With-Trend Pullback Benchmark | {len(base_df):,} bars ({d0} -> {d1}) ===")
    print(f"Profile: SL strictly [${SCALP_MIN_SL:.2f}, ${SCALP_MAX_SL:.2f}] | max_hold 30m-45m | single pos | zero layering")

    strategies: list[tuple[str, list[SignalCandidate]]] = [
        ("S1_IMPULSE_FVG_PB", gen_s1_impulse_fvg_pb(base_df)),
        ("S2_MICRO_BOS_50RETEST", gen_s2_micro_bos_50retest(base_df)),
        ("S3_EMA_REJ_LIMIT", gen_s3_ema_rejection(base_df, "LIMIT")),
        ("S3_EMA_REJ_MARKET", gen_s3_ema_rejection(base_df, "MARKET")),
        ("S4_OPEN_DRIVE_PB", gen_s4_open_drive_pb(base_df)),
    ]

    results: dict[str, Any] = {"dataset": {"bars": len(base_df), "start": d0, "end": d1}, "variants": {}, "top3_capital": {}}
    ranking_pool: list[tuple[str, dict[str, Any], dict[str, Any], list[TradeRecord], list[TradeRecord]]] = []

    print("\n--- REALISTIC COST SUMMARY ($0.30 spread + $0.05 lim / $0.20 mkt slip) ---")
    print(f"{'Variant':<34} | {'n':>4} {'fill':>4} {'t/d':>4} | {'WR':>5} {'PF':>4} {'meanR':>6} {'Net$':>7} | {'SL$':>4} {'medM':>4} | {'Blk':>3} | {'L_PF':>4} {'S_PF':>4} | {'Zero':>4} {'Base':>4} {'Bear':>4} | Gate")
    print("-" * 140)

    for s_name, sigs in strategies:
        for ex in EXIT_PROFILES:
            v_name = f"{s_name}__{ex}"
            cost_map: dict[str, dict[str, Any]] = {}
            tr_cent: list[TradeRecord] = []
            tr_bear: list[TradeRecord] = []
            for cost in PHASE2_COSTS:
                tr, m = simulate_scalp(base_df, sigs, cost, ex, idr_per_usd)
                cost_map[cost.name] = m
                if cost.name == "CentRealistic":
                    tr_cent = tr
                elif cost.name == "BearStress":
                    tr_bear = tr

            rm = cost_map["Realistic"]
            bm = cost_map["BearStress"]
            gate = evaluate_true_scalp_gate(rm, bm)
            results["variants"][v_name] = {"costs": cost_map, "gate": gate}
            if rm["n"] >= 100:
                ranking_pool.append((v_name, rm, bm, tr_cent, tr_bear))

            g_txt = "PASS" if gate["passed"] else f"FAIL({sum(gate['checks'].values())}/8)"
            print(
                f"{v_name:<34} | {rm['n']:>4d} {rm['fill_rate_pct']:>3.0f}% {rm['trades_per_day']:>4.1f} | "
                f"{rm['wr_pct']:>4.1f}% {rm['pf']:>4.2f} {rm['mean_r']:>+6.3f} {rm['net_usd']:>+7.1f} | "
                f"{rm['avg_sl_usd']:>4.2f} {rm['median_hold_min']:>4.0f} | {rm['pos_blocks']}/{N_BLOCKS} | "
                f"{rm['long']['pf']:>4.2f} {rm['short']['pf']:>4.2f} | "
                f"{cost_map['ZeroCost']['pf']:>4.2f} {cost_map['Base']['pf']:>4.2f} {bm['pf']:>4.2f} | {g_txt}"
            )

    ranking_pool.sort(key=lambda x: (x[1]["pf"], x[1]["mean_r"]), reverse=True)
    top3 = ranking_pool[:3]
    print(f"\n=== TOP 3 DISSECTIONS & 500,000 IDR CENT vs STANDARD MONTE CARLO ===")
    for v_name, rm, bm, tr_cent, tr_bear in top3:
        bs = " | ".join(f"B{b['block']}:n={b['n']},PF={b['pf']:.2f}" for b in rm["blocks"])
        print(f"\n* {v_name}")
        print(f"  Split   : PRIOR PF={rm['prior_oos']['pf']:.2f} (n={rm['prior_oos']['n']}, ${rm['prior_oos']['net_usd']:+.1f}) || RECENT PF={rm['recent_p1']['pf']:.2f} (n={rm['recent_p1']['n']}, ${rm['recent_p1']['net_usd']:+.1f})")
        print(f"  Dir     : LONG PF={rm['long']['pf']:.2f} (n={rm['long']['n']}, ${rm['long']['net_usd']:+.1f}) || SHORT PF={rm['short']['pf']:.2f} (n={rm['short']['n']}, ${rm['short']['net_usd']:+.1f})")
        print(f"  Session : LONDON PF={rm['london']['pf']:.2f} (n={rm['london']['n']}, ${rm['london']['net_usd']:+.1f}) || NY PF={rm['ny']['pf']:.2f} (n={rm['ny']['n']}, ${rm['ny']['net_usd']:+.1f})")
        print(f"  Hold    : median={rm['median_hold_min']:.1f}m mean={rm['mean_hold_min']:.1f}m | avgSL=${rm['avg_sl_usd']:.2f} maxSL=${rm['max_sl_usd']:.2f} | exits={rm['exits']}")
        print(f"  Blocks  : {bs}")
        cap_cent = simulate_500k_cent_vs_standard(tr_cent, idr_per_usd, margin_std_idr, risk_pct=0.02)
        cap_bear = simulate_500k_cent_vs_standard(tr_bear, idr_per_usd, margin_std_idr, risk_pct=0.02)
        results["top3_capital"][v_name] = {"CentRealistic": cap_cent, "BearStress": cap_bear}
        if not cap_cent.get("insufficient_trades"):
            c, s = cap_cent["cent_2pct"], cap_cent["std_fixed_001"]
            print(f"  500k IDR (CentReal): CENT 2% Final={c['final_idr_hist']:>9,.0f} DD={c['max_dd_pct_hist']:>4.1f}% Wipe={c['mc_p_wipeout_pct']:>4.1f}% lot={c['avg_cent_lot']:.2f} | STD 0.01 Final={s['final_idr_hist']:>10,.0f} DD={s['max_dd_pct_hist']:>5.1f}% Wipe={s['mc_p_wipeout_pct']:>4.1f}%")
            cb = cap_bear["cent_2pct"]
            print(f"  500k IDR (BearStrs): CENT 2% Final={cb['final_idr_hist']:>9,.0f} DD={cb['max_dd_pct_hist']:>4.1f}% Wipe={cb['mc_p_wipeout_pct']:>4.1f}% lot={cb['avg_cent_lot']:.2f}")

    OUTPUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON results to: {OUTPUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
