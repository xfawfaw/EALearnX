"""Phase 2 Out-of-Sample Validation & Falsification Suite for Precision Gold Scalping.

Paginates deep Exness MT5 XAUUSDm history (100k M1 bars ~3.4 mo, 100k M5 bars ~17 mo)
and splits strictly into Unseen Prior OOS vs Phase 1 Window using FROZEN Phase 1 rules
imported directly from scripts/research_scalping.py (zero rule drift).

Also evaluates:
- Diagnostic dissection: A_IFVG vs A_MSS_FVG, LONG vs SHORT, London vs NY, COT flow OOS
- Split-TP (50% @ 1.0R -> BE+$0.20 -> 2.5R runner) vs fixed RR exit
- 500,000 IDR account Monte Carlo: Exness Cent (XAUUSDc, dynamic 2% risk) vs Standard (XAUUSDm, fixed 0.01)

NEVER modifies live INTRADAY_MODE, journal.db, runtime_state.json, or models/.
All outputs saved under data/research/phase2/.
"""

from __future__ import annotations

import argparse
import json
import math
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
    INITIAL_EQUITY_IDR,
    RESEARCH_DIR,
    SYMBOL,
    TF_SECONDS,
    TradeRecord,
    _pf_and_wr,
    build_htf_features,
    fetch_or_load_cftc_cot,
    fetch_or_load_mt5_data,
    generate_model_a_sweep_mss_ifvg,
    generate_model_c_squeeze_bo_retest,
    generate_model_d_l4_control,
    prepare_base_dataframe,
    simulate_signals,
    SignalCandidate,
)

PHASE2_DIR = RESEARCH_DIR / "phase2"

PHASE2_COSTS: tuple[CostScenario, ...] = (
    CostScenario("ZeroCost", spread_usd=0.00, limit_slip_usd=0.00, market_slip_usd=0.00),
    CostScenario("Base", spread_usd=0.20, limit_slip_usd=0.00, market_slip_usd=0.10),
    CostScenario("Realistic", spread_usd=0.30, limit_slip_usd=0.05, market_slip_usd=0.20),
    CostScenario("CentRealistic", spread_usd=0.35, limit_slip_usd=0.05, market_slip_usd=0.20),
    CostScenario("BearStress", spread_usd=0.45, limit_slip_usd=0.10, market_slip_usd=0.30),
)

PHASE2_FETCH_TARGETS: dict[str, int] = {
    "M1": 100000,
    "M5": 100000,
    "M15": 100000,
    "H1": 60000,
}

# Frozen Phase 1 start timestamps (UTC)
M1_PHASE1_START = int(datetime(2026, 11, 2, 0, 0, tzinfo=timezone.utc).timestamp())
M5_PHASE1_START = int(datetime(2026, 4, 10, 0, 0, tzinfo=timezone.utc).timestamp())


def fetch_or_load_deep_mt5(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Paginate copy_rates_from_pos in 50k-bar chunks to fetch maximum MT5 closed-bar history."""
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    need_fetch = refresh or any(not (PHASE2_DIR / f"{SYMBOL}_{tf}_deep.csv").exists() for tf in PHASE2_FETCH_TARGETS)

    dfs: dict[str, pd.DataFrame] = {}
    if not need_fetch:
        for tf in PHASE2_FETCH_TARGETS:
            dfs[tf] = pd.read_csv(PHASE2_DIR / f"{SYMBOL}_{tf}_deep.csv")
        return dfs

    import MetaTrader5 as mt5

    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        mt5.symbol_select(SYMBOL, True)
        tf_map = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "H1": mt5.TIMEFRAME_H1,
        }
        import time
        for tf, target in PHASE2_FETCH_TARGETS.items():
            chunks: list[pd.DataFrame] = []
            pos = 1
            remaining = target
            while remaining > 0:
                batch = min(50000, remaining)
                rates = None
                for attempt in range(3):
                    rates = mt5.copy_rates_from_pos(SYMBOL, tf_map[tf], pos, batch)
                    if rates is not None and len(rates) > 0:
                        break
                    if attempt < 2:
                        time.sleep(1.0)
                if rates is None or len(rates) == 0:
                    if pos == 1:
                        raise RuntimeError(f"MT5 returned zero bars for {SYMBOL} {tf}: {mt5.last_error()}")
                    break
                cdf = pd.DataFrame(rates)
                cdf = cdf.rename(columns={"time": "open_time", "tick_volume": "volume"})
                cdf = cdf[["open_time", "open", "high", "low", "close", "volume", "spread"]].copy()
                chunks.append(cdf)
                got = len(cdf)
                if got < batch:
                    break
                pos += got
                remaining -= got

            if not chunks:
                raise RuntimeError(f"MT5 returned zero bars for {SYMBOL} {tf}")
            df = pd.concat(chunks, ignore_index=True)
            df["open_time"] = df["open_time"].astype(np.int64)
            df["close_time"] = df["open_time"] + TF_SECONDS[tf]
            df = df.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)
            df.to_csv(PHASE2_DIR / f"{SYMBOL}_{tf}_deep.csv", index=False)
            dfs[tf] = df
    finally:
        mt5.shutdown()
    return dfs


def _summarize_trades(trades: list[TradeRecord], label: str = "") -> dict[str, Any]:
    pnls = [t.net_usd for t in trades]
    wr, pf, net_usd = _pf_and_wr(pnls)
    exp = (net_usd / len(trades)) if trades else 0.0
    avg_sl = (sum(t.sl_dist for t in trades) / len(trades)) if trades else 0.0
    return {
        "label": label,
        "n": len(trades),
        "wr_pct": round(wr * 100.0, 1),
        "pf": round(pf, 2),
        "exp_usd": round(exp, 3),
        "net_usd": round(net_usd, 2),
        "avg_sl_usd": round(avg_sl, 2),
    }


def _split_prior_vs_p1(trades: list[TradeRecord], split_ts: int) -> dict[str, Any]:
    prior = [t for t in trades if t.open_time < split_ts]
    p1 = [t for t in trades if t.open_time >= split_ts]
    return {
        "prior_unseen_oos": _summarize_trades(prior, "Prior_Unseen_OOS"),
        "phase1_window": _summarize_trades(p1, "Phase1_Window"),
        "full": _summarize_trades(trades, "Full"),
    }


def simulate_signals_split_tp(
    df: pd.DataFrame,
    signals: list[SignalCandidate],
    cost: CostScenario,
    idr_per_usd: float,
    n_blocks: int,
    tp1_r: float = 1.0,
    tp2_r: float = 2.5,
    be_buffer_usd: float = 0.20,
    loss_cooldown_bars: int = 3,
    filter_kz: bool = False,
    filter_h1: Literal["NONE", "TREND", "PD"] = "NONE",
    filter_cot: Literal["NONE", "FLOW"] = "NONE",
) -> tuple[list[TradeRecord], dict[str, Any]]:
    """Simulate 50% TP1 at tp1_r -> move remaining 50% SL to BE+be_buffer -> TP2 at tp2_r."""
    opens = df["open"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    closes = df["close"].to_numpy(float)
    times = df["close_time"].to_numpy(np.int64)
    n = len(df)
    block_size = max(1, n // n_blocks)

    filtered: list[SignalCandidate] = []
    for s in signals:
        if filter_kz and not s.in_kz:
            continue
        if filter_h1 == "TREND":
            want = "BULLISH" if s.side == "LONG" else "BEARISH"
            if s.h1_trend != want:
                continue
        elif filter_h1 == "PD":
            if s.side == "LONG" and s.h1_pd > 0.65:
                continue
            if s.side == "SHORT" and s.h1_pd < 0.35:
                continue
        if filter_cot == "FLOW":
            if s.side == "LONG" and s.cot_mm_wow <= 0:
                continue
            if s.side == "SHORT" and s.cot_mm_wow >= 0:
                continue
        filtered.append(s)

    trades: list[TradeRecord] = []
    busy_until_bar = -1
    limit_attempts = 0
    limit_fills = 0

    for s in filtered:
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

        if s.side == "LONG":
            sl_p = entry_fill - s.sl_dist
            tp1_p = entry_fill + s.sl_dist * tp1_r
            tp2_p = entry_fill + s.sl_dist * tp2_r
            be_p = entry_fill + be_buffer_usd
        else:
            sl_p = entry_fill + s.sl_dist
            tp1_p = entry_fill - s.sl_dist * tp1_r
            tp2_p = entry_fill - s.sl_dist * tp2_r
            be_p = entry_fill - be_buffer_usd

        tp1_done = False
        half1_net = 0.0
        half2_net = 0.0
        exit_bar = -1
        exit_reason = "TIME"
        end_hold = min(n - 1, fill_bar + s.max_hold_bars)

        for k in range(fill_bar, end_hold + 1):
            if s.side == "LONG":
                sl_hit = lows[k] <= (be_p if tp1_done else sl_p)
                tp1_hit = (not tp1_done) and (highs[k] >= tp1_p)
                tp2_hit = tp1_done and (highs[k] >= tp2_p)
            else:
                sl_hit = (highs[k] + cost.spread_usd) >= (be_p if tp1_done else sl_p)
                tp1_hit = (not tp1_done) and ((lows[k] + cost.spread_usd) <= tp1_p)
                tp2_hit = tp1_done and ((lows[k] + cost.spread_usd) <= tp2_p)

            if k == fill_bar:
                if sl_hit:
                    net_full = -s.sl_dist
                    half1_net = 0.5 * net_full
                    half2_net = 0.5 * net_full
                    exit_bar, exit_reason = k, "SL"
                    break
                continue

            if not tp1_done:
                if sl_hit:
                    net_full = -s.sl_dist
                    half1_net = 0.5 * net_full
                    half2_net = 0.5 * net_full
                    exit_bar, exit_reason = k, "SL"
                    break
                if tp1_hit:
                    tp1_done = True
                    half1_net = 0.5 * (s.sl_dist * tp1_r)
                    # Conservative: do not also take TP2 on the exact same bar TP1 hit
                    continue
            else:
                if sl_hit:
                    half2_net = 0.5 * be_buffer_usd
                    exit_bar, exit_reason = k, "TP1+BE"
                    break
                if tp2_hit:
                    half2_net = 0.5 * (s.sl_dist * tp2_r)
                    exit_bar, exit_reason = k, "TP1+TP2"
                    break

        if exit_bar == -1:
            exit_bar = end_hold
            exit_px = closes[exit_bar] if s.side == "LONG" else (closes[exit_bar] + cost.spread_usd)
            rem_net = (exit_px - entry_fill) if s.side == "LONG" else (entry_fill - exit_px)
            if not tp1_done:
                half1_net = 0.5 * rem_net
                half2_net = 0.5 * rem_net
                exit_reason = "TIME"
            else:
                half2_net = 0.5 * rem_net
                exit_reason = "TP1+TIME"

        net_usd = half1_net + half2_net
        gross_usd = net_usd + cost_usd
        b_idx = min(n_blocks - 1, s.bar_idx // block_size)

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
                tp_price=round(tp2_p, 3),
                sl_dist=s.sl_dist,
                exit_reason=exit_reason,
                gross_usd=round(gross_usd, 4),
                cost_usd=round(cost_usd, 4),
                net_usd=round(net_usd, 4),
                net_idr=round(net_usd * idr_per_usd, 2),
                tag=s.tag,
                in_kz=s.in_kz,
                block_idx=b_idx,
            )
        )
        busy_until_bar = exit_bar + (loss_cooldown_bars if net_usd < 0 else 0)

    summary = _summarize_trades(trades, "SPLIT_TP")
    summary["fill_rate_pct"] = round(limit_fills / limit_attempts * 100.0, 1) if limit_attempts else 100.0
    exits = pd.Series([t.exit_reason for t in trades]).value_counts().to_dict() if trades else {}
    summary["exits"] = {str(k): int(v) for k, v in exits.items()}
    return trades, summary


def simulate_500k_cent_vs_standard(
    trades: list[TradeRecord],
    idr_per_1usd_std_001: float,
    margin_std_001_idr: float,
    risk_pct: float = 0.02,
    n_runs: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare 500k IDR on Exness Cent (XAUUSDc, dynamic 2% risk) vs Standard (XAUUSDm, fixed 0.01 lot).

    Units:
      - Standard 0.01 lot = 1 oz = idr_per_1usd_std_001 (~18,369.19 IDR / $1.00)
      - Cent 0.01 lot     = 0.01 oz = idr_per_1usd_std_001 / 100 (~183.69 IDR / $1.00)
    """
    if len(trades) < 5:
        return {"insufficient_trades": True, "n": len(trades)}

    # Historical sequence check — Cent dynamic 2% risk
    eq_c = INITIAL_EQUITY_IDR
    peak_c = INITIAL_EQUITY_IDR
    mdd_c = 0.0
    cent_lots: list[float] = []
    for t in trades:
        risk_idr = eq_c * risk_pct
        risk_per_1_cent_lot = max(1.0, t.sl_dist * idr_per_1usd_std_001)
        lot = math.floor((risk_idr / risk_per_1_cent_lot) * 100.0) / 100.0
        lot = max(0.01, min(5.00, lot))
        cent_lots.append(lot)
        eq_c += t.net_usd * lot * idr_per_1usd_std_001
        eq_c = max(0.0, eq_c)
        peak_c = max(peak_c, eq_c)
        if peak_c > 0:
            mdd_c = max(mdd_c, (peak_c - eq_c) / peak_c * 100.0)

    # Historical sequence check — Standard fixed 0.01 lot
    eq_s = INITIAL_EQUITY_IDR
    peak_s = INITIAL_EQUITY_IDR
    mdd_s = 0.0
    for t in trades:
        eq_s += t.net_usd * idr_per_1usd_std_001
        peak_s = max(peak_s, eq_s)
        if peak_s > 0:
            mdd_s = max(mdd_s, (peak_s - eq_s) / peak_s * 100.0)

    # Bootstrap Monte Carlo (1,000 runs) using normalized R-multiples for Cent and IDR PnL for Standard
    r_mults = np.array([t.net_usd / max(0.1, t.sl_dist) for t in trades], dtype=float)
    idr_std = np.array([t.net_usd * idr_per_1usd_std_001 for t in trades], dtype=float)
    m = len(trades)
    rng = np.random.default_rng(seed)
    cent_margin_floor = margin_std_001_idr / 10.0  # conservative 0.10 cent lot margin floor (~3,308 IDR)

    c_finals = np.empty(n_runs)
    c_mdds = np.empty(n_runs)
    c_dd30 = c_dd50 = c_wipe = 0

    s_finals = np.empty(n_runs)
    s_mdds = np.empty(n_runs)
    s_dd30 = s_dd50 = s_wipe = 0

    for r in range(n_runs):
        idx = rng.integers(0, m, size=m)
        # Cent dynamic 2% compounding curve (multiplicative per R)
        eq_arr = np.empty(m + 1)
        eq_arr[0] = INITIAL_EQUITY_IDR
        cur = INITIAL_EQUITY_IDR
        for j, k in enumerate(idx):
            cur = max(0.0, cur * (1.0 + risk_pct * r_mults[k]))
            eq_arr[j + 1] = cur
        pk = np.maximum.accumulate(eq_arr)
        dd_arr = np.where(pk > 0, (pk - eq_arr) / pk * 100.0, 100.0)
        cmdd = float(np.max(dd_arr))
        c_mdds[r] = cmdd
        c_finals[r] = cur
        if cmdd >= 30.0:
            c_dd30 += 1
        if cmdd >= 50.0:
            c_dd50 += 1
        if float(np.min(eq_arr)) <= cent_margin_floor:
            c_wipe += 1

        # Standard fixed 0.01 lot additive curve
        s_eq = INITIAL_EQUITY_IDR + np.cumsum(idr_std[idx])
        s_full = np.concatenate([[INITIAL_EQUITY_IDR], s_eq])
        spk = np.maximum.accumulate(s_full)
        sdd = float(np.max(np.where(spk > 0, (spk - s_full) / spk * 100.0, 100.0)))
        s_mdds[r] = sdd
        s_finals[r] = float(s_eq[-1])
        if sdd >= 30.0:
            s_dd30 += 1
        if sdd >= 50.0:
            s_dd50 += 1
        if float(np.min(s_eq)) <= margin_std_001_idr:
            s_wipe += 1

    return {
        "n": len(trades),
        "cent_2pct": {
            "final_idr_hist": round(eq_c, 0),
            "max_dd_pct_hist": round(mdd_c, 1),
            "avg_cent_lot": round(float(np.mean(cent_lots)), 2),
            "mc_median_final_idr": round(float(np.median(c_finals)), 0),
            "mc_p05_final_idr": round(float(np.percentile(c_finals, 5)), 0),
            "mc_median_dd_pct": round(float(np.median(c_mdds)), 1),
            "mc_p_dd30_pct": round(c_dd30 / n_runs * 100.0, 1),
            "mc_p_dd50_pct": round(c_dd50 / n_runs * 100.0, 1),
            "mc_p_wipeout_pct": round(c_wipe / n_runs * 100.0, 1),
        },
        "std_fixed_001": {
            "final_idr_hist": round(eq_s, 0),
            "max_dd_pct_hist": round(mdd_s, 1),
            "mc_median_final_idr": round(float(np.median(s_finals)), 0),
            "mc_p05_final_idr": round(float(np.percentile(s_finals, 5)), 0),
            "mc_median_dd_pct": round(float(np.median(s_mdds)), 1),
            "mc_p_dd30_pct": round(s_dd30 / n_runs * 100.0, 1),
            "mc_p_dd50_pct": round(s_dd50 / n_runs * 100.0, 1),
            "mc_p_wipeout_pct": round(s_wipe / n_runs * 100.0, 1),
        },
    }


def dissect_trades(
    trades: list[TradeRecord],
    df: pd.DataFrame,
    split_ts: int | None = None,
) -> dict[str, Any]:
    """Dissect trade set by setup tag, direction, KZ session, and causal COT alignment."""
    hours = df["utc_hour"].to_numpy(int)
    cot_wow = df["mm_wow_delta"].to_numpy(float)
    cot_net = df["mm_net"].to_numpy(float)

    by_tag = {
        "A_IFVG": _summarize_trades([t for t in trades if t.tag == "A_IFVG"], "A_IFVG"),
        "A_MSS_FVG": _summarize_trades([t for t in trades if t.tag == "A_MSS_FVG"], "A_MSS_FVG"),
    }
    by_side = {
        "LONG": _summarize_trades([t for t in trades if t.side == "LONG"], "LONG"),
        "SHORT": _summarize_trades([t for t in trades if t.side == "SHORT"], "SHORT"),
    }
    by_session = {
        "LONDON_07_11": _summarize_trades([t for t in trades if 7 <= hours[t.sig_bar] < 11], "LONDON_07_11"),
        "NY_12_16": _summarize_trades([t for t in trades if 12 <= hours[t.sig_bar] < 16], "NY_12_16"),
    }

    def _cot_group(subset: list[TradeRecord]) -> dict[str, Any]:
        aligned_wow = [t for t in subset if (t.side == "LONG" and cot_wow[t.sig_bar] > 0) or (t.side == "SHORT" and cot_wow[t.sig_bar] < 0)]
        opposed_wow = [t for t in subset if (t.side == "LONG" and cot_wow[t.sig_bar] < 0) or (t.side == "SHORT" and cot_wow[t.sig_bar] > 0)]
        aligned_net = [t for t in subset if (t.side == "LONG" and cot_net[t.sig_bar] > 0) or (t.side == "SHORT" and cot_net[t.sig_bar] < 0)]
        opposed_net = [t for t in subset if (t.side == "LONG" and cot_net[t.sig_bar] < 0) or (t.side == "SHORT" and cot_net[t.sig_bar] > 0)]
        return {
            "wow_aligned": _summarize_trades(aligned_wow, "wow_aligned"),
            "wow_opposed": _summarize_trades(opposed_wow, "wow_opposed"),
            "net_aligned": _summarize_trades(aligned_net, "net_aligned"),
            "net_opposed": _summarize_trades(opposed_net, "net_opposed"),
        }

    out: dict[str, Any] = {
        "by_tag": by_tag,
        "by_side": by_side,
        "by_session": by_session,
        "by_cot_full": _cot_group(trades),
    }
    if split_ts is not None:
        out["by_cot_prior_oos"] = _cot_group([t for t in trades if t.open_time < split_ts])
        out["by_cot_phase1"] = _cot_group([t for t in trades if t.open_time >= split_ts])
        out["by_side_prior_oos"] = {
            "LONG": _summarize_trades([t for t in trades if t.open_time < split_ts and t.side == "LONG"], "LONG"),
            "SHORT": _summarize_trades([t for t in trades if t.open_time < split_ts and t.side == "SHORT"], "SHORT"),
        }
        out["by_side_phase1"] = {
            "LONG": _summarize_trades([t for t in trades if t.open_time >= split_ts and t.side == "LONG"], "LONG"),
            "SHORT": _summarize_trades([t for t in trades if t.open_time >= split_ts and t.side == "SHORT"], "SHORT"),
        }
    return out


def _fmt_sum(s: dict[str, Any]) -> str:
    return f"n={s['n']:>3d} WR={s['wr_pct']:>4.1f}% PF={s['pf']:>4.2f} Exp=${s['exp_usd']:>+6.2f} Net=${s['net_usd']:>+7.2f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 deep OOS validation for precision scalping.")
    parser.add_argument("--refresh", action="store_true", help="Re-fetch paginated MT5 bars.")
    args = parser.parse_args()

    print("=== Phase 2: Fetching / Loading Deep MT5 XAUUSDm History ===")
    _, specs = fetch_or_load_mt5_data(refresh=False)
    cot_df = fetch_or_load_cftc_cot(refresh=False)
    dfs = fetch_or_load_deep_mt5(refresh=args.refresh)
    idr_per_usd = float(specs["idr_per_1usd_001lot"])
    margin_std_idr = float(specs["margin_001lot_idr"])

    for tf, df in dfs.items():
        d0 = datetime.fromtimestamp(int(df["open_time"].iloc[0]), tz=timezone.utc).strftime("%Y-%m-%d")
        d1 = datetime.fromtimestamp(int(df["open_time"].iloc[-1]), tz=timezone.utc).strftime("%Y-%m-%d")
        print(f"  {tf:<4}: {len(df):>6,} bars ({d0} -> {d1})")

    h1_feat, m15_feat = build_htf_features(dfs["H1"], dfs["M15"])
    realistic = next(c for c in PHASE2_COSTS if c.name == "Realistic")
    cent_real = next(c for c in PHASE2_COSTS if c.name == "CentRealistic")
    bear = next(c for c in PHASE2_COSTS if c.name == "BearStress")

    results: dict[str, Any] = {"specs": specs, "datasets": {}, "m1": {}, "m5": {}}
    for tf, df in dfs.items():
        results["datasets"][tf] = {
            "bars": int(len(df)),
            "start": datetime.fromtimestamp(int(df["open_time"].iloc[0]), tz=timezone.utc).strftime("%Y-%m-%d"),
            "end": datetime.fromtimestamp(int(df["open_time"].iloc[-1]), tz=timezone.utc).strftime("%Y-%m-%d"),
        }

    # ========================== M1 DEEP VALIDATION ==========================
    m1_df = prepare_base_dataframe(dfs["M1"], h1_feat, m15_feat, cot_df, "M1")
    print(f"\n{'=' * 125}")
    print("M1 DEEP OOS VALIDATION | Split: Prior Unseen (<2026-11-02) vs Phase 1 (>=2026-11-02) | 6 Blocks")
    print(f"{'=' * 125}")

    m1_a15 = generate_model_a_sweep_mss_ifvg(m1_df, "M1", rr=1.5)
    m1_c15 = generate_model_c_squeeze_bo_retest(m1_df, "M1", rr=1.5)
    m1_d15 = generate_model_d_l4_control(m1_df, "M1", rr=1.5)

    m1_variants: list[tuple[str, list[SignalCandidate], Literal["NONE", "TREND", "PD"], Literal["NONE", "FLOW"]]] = [
        ("A_IFVG_1.5R_KZ", m1_a15, "NONE", "NONE"),
        ("A_IFVG_1.5R_KZ_H1Trend", m1_a15, "TREND", "NONE"),
        ("A_IFVG_1.5R_KZ_COT_Flow", m1_a15, "NONE", "FLOW"),
        ("C_SQZ_1.5R_KZ", m1_c15, "NONE", "NONE"),
        ("C_SQZ_1.5R_KZ_H1Trend", m1_c15, "TREND", "NONE"),
        ("D_L4_CTRL_1.5R_KZ", m1_d15, "NONE", "NONE"),
    ]

    m1_out: dict[str, Any] = {"costs": {}, "dissections": {}, "split_tp": {}, "capital_cmp": {}}
    for vname, sigs, f_h1, f_cot in m1_variants:
        print(f"\n[M1 :: {vname}]")
        v_costs: dict[str, Any] = {}
        for cost in PHASE2_COSTS:
            tr, met = simulate_signals(
                m1_df, sigs, cost=cost, idr_per_usd=idr_per_usd, margin_idr=margin_std_idr,
                n_blocks=6, loss_cooldown_bars=3, filter_kz=True, filter_h1=f_h1, filter_cot=f_cot,
            )
            sp = _split_prior_vs_p1(tr, M1_PHASE1_START)
            v_costs[cost.name] = {"metrics": met, "split": sp}
            print(
                f"  {cost.name:<13} | FULL: {_fmt_sum(sp['full'])} (Blk {met['pos_blocks']}/6) | "
                f"PRIOR: PF={sp['prior_unseen_oos']['pf']:>4.2f} (n={sp['prior_unseen_oos']['n']:>3d}) | "
                f"P1: PF={sp['phase1_window']['pf']:>4.2f} (n={sp['phase1_window']['n']:>3d})"
            )
            if cost.name == "Realistic" and vname in ("A_IFVG_1.5R_KZ", "A_IFVG_1.5R_KZ_H1Trend"):
                m1_out["dissections"][vname] = dissect_trades(tr, m1_df, M1_PHASE1_START)
                bs = " | ".join(f"B{b['block']}:n={b['n']},PF={b['pf']}" for b in met["blocks"])
                print(f"    Blocks (Real): {bs}")
            if cost.name == "CentRealistic" and vname in ("A_IFVG_1.5R_KZ", "A_IFVG_1.5R_KZ_H1Trend"):
                m1_out["capital_cmp"][f"{vname}_CentReal"] = simulate_500k_cent_vs_standard(tr, idr_per_usd, margin_std_idr, risk_pct=0.02)
            if cost.name == "BearStress" and vname in ("A_IFVG_1.5R_KZ", "A_IFVG_1.5R_KZ_H1Trend"):
                m1_out["capital_cmp"][f"{vname}_BearStress"] = simulate_500k_cent_vs_standard(tr, idr_per_usd, margin_std_idr, risk_pct=0.02)
        m1_out["costs"][vname] = v_costs

    # Split-TP test on M1 A_1.5R_KZ & +H1Trend
    for vname, f_h1 in (("A_IFVG_1.5R_KZ", "NONE"), ("A_IFVG_1.5R_KZ_H1Trend", "TREND")):
        tr_sp, sum_sp = simulate_signals_split_tp(
            m1_df, m1_a15, cost=realistic, idr_per_usd=idr_per_usd, n_blocks=6,
            filter_kz=True, filter_h1=f_h1,  # type: ignore[arg-type]
        )
        m1_out["split_tp"][vname] = {"summary": sum_sp, "split": _split_prior_vs_p1(tr_sp, M1_PHASE1_START)}
        print(f"  [M1 Split-TP 1.0R/BE/2.5R :: {vname}] {_fmt_sum(sum_sp)} | exits={sum_sp['exits']}")

    results["m1"] = m1_out

    # ========================== M5 DEEP VALIDATION ==========================
    m5_df = prepare_base_dataframe(dfs["M5"], h1_feat, m15_feat, cot_df, "M5")
    print(f"\n{'=' * 125}")
    print("M5 DEEP OOS VALIDATION (~17 mo) | Split: Prior Unseen (<2026-04-10) vs Phase 1 (>=2026-04-10) | 8 Blocks")
    print(f"{'=' * 125}")

    m5_a20 = generate_model_a_sweep_mss_ifvg(m5_df, "M5", rr=2.0)
    m5_a15 = generate_model_a_sweep_mss_ifvg(m5_df, "M5", rr=1.5)
    m5_d15 = generate_model_d_l4_control(m5_df, "M5", rr=1.5)

    m5_variants: list[tuple[str, list[SignalCandidate], Literal["NONE", "TREND", "PD"], Literal["NONE", "FLOW"]]] = [
        ("A_IFVG_2.0R_KZ", m5_a20, "NONE", "NONE"),
        ("A_IFVG_2.0R_KZ_COT_Flow", m5_a20, "NONE", "FLOW"),
        ("A_IFVG_2.0R_KZ_H1PD", m5_a20, "PD", "NONE"),
        ("A_IFVG_2.0R_KZ_H1Trend", m5_a20, "TREND", "NONE"),
        ("A_IFVG_1.5R_KZ", m5_a15, "NONE", "NONE"),
        ("A_IFVG_1.5R_KZ_COT_Flow", m5_a15, "NONE", "FLOW"),
        ("D_L4_CTRL_1.5R_KZ", m5_d15, "NONE", "NONE"),
    ]

    m5_out: dict[str, Any] = {"costs": {}, "dissections": {}, "split_tp": {}, "capital_cmp": {}}
    for vname, sigs, f_h1, f_cot in m5_variants:
        print(f"\n[M5 :: {vname}]")
        v_costs = {}
        for cost in PHASE2_COSTS:
            tr, met = simulate_signals(
                m5_df, sigs, cost=cost, idr_per_usd=idr_per_usd, margin_idr=margin_std_idr,
                n_blocks=8, loss_cooldown_bars=3, filter_kz=True, filter_h1=f_h1, filter_cot=f_cot,
            )
            sp = _split_prior_vs_p1(tr, M5_PHASE1_START)
            v_costs[cost.name] = {"metrics": met, "split": sp}
            print(
                f"  {cost.name:<13} | FULL: {_fmt_sum(sp['full'])} (Blk {met['pos_blocks']}/8) | "
                f"PRIOR: PF={sp['prior_unseen_oos']['pf']:>4.2f} (n={sp['prior_unseen_oos']['n']:>3d}) | "
                f"P1: PF={sp['phase1_window']['pf']:>4.2f} (n={sp['phase1_window']['n']:>3d})"
            )
            if cost.name == "Realistic" and vname in ("A_IFVG_2.0R_KZ", "A_IFVG_2.0R_KZ_COT_Flow"):
                m5_out["dissections"][vname] = dissect_trades(tr, m5_df, M5_PHASE1_START)
                bs = " | ".join(f"B{b['block']}:n={b['n']},PF={b['pf']}" for b in met["blocks"])
                print(f"    Blocks (Real): {bs}")
            if cost.name == "CentRealistic" and vname in ("A_IFVG_2.0R_KZ", "A_IFVG_2.0R_KZ_COT_Flow"):
                m5_out["capital_cmp"][f"{vname}_CentReal"] = simulate_500k_cent_vs_standard(tr, idr_per_usd, margin_std_idr, risk_pct=0.02)
            if cost.name == "BearStress" and vname in ("A_IFVG_2.0R_KZ", "A_IFVG_2.0R_KZ_COT_Flow"):
                m5_out["capital_cmp"][f"{vname}_BearStress"] = simulate_500k_cent_vs_standard(tr, idr_per_usd, margin_std_idr, risk_pct=0.02)
        m5_out["costs"][vname] = v_costs

    # Split-TP test on M5 A_2.0R_KZ & +COT_Flow
    for vname, f_cot in (("A_IFVG_2.0R_KZ", "NONE"), ("A_IFVG_2.0R_KZ_COT_Flow", "FLOW")):
        tr_sp, sum_sp = simulate_signals_split_tp(
            m5_df, m5_a20, cost=realistic, idr_per_usd=idr_per_usd, n_blocks=8,
            filter_kz=True, filter_cot=f_cot,  # type: ignore[arg-type]
        )
        m5_out["split_tp"][vname] = {"summary": sum_sp, "split": _split_prior_vs_p1(tr_sp, M5_PHASE1_START)}
        print(f"  [M5 Split-TP 1.0R/BE/2.5R :: {vname}] {_fmt_sum(sum_sp)} | exits={sum_sp['exits']}")

    results["m5"] = m5_out

    # Print Diagnostic Dissections cleanly
    print(f"\n{'=' * 125}")
    print("DIAGNOSTIC DISSECTIONS (Realistic Cost: $0.30 spread + $0.05 limit slip)")
    print(f"{'=' * 125}")
    for tf_label, dmap in (("M1", m1_out["dissections"]), ("M5", m5_out["dissections"])):
        for vname, dd in dmap.items():
            print(f"\n* {tf_label} {vname}")
            for grp in ("by_tag", "by_side", "by_session", "by_cot_full"):
                parts = " || ".join(f"{k}: {_fmt_sum(v)}" for k, v in dd[grp].items())
                print(f"  {grp:<14}: {parts}")
            if "by_cot_prior_oos" in dd:
                p_parts = " || ".join(f"{k}: {_fmt_sum(v)}" for k, v in dd["by_cot_prior_oos"].items() if "wow" in k)
                q_parts = " || ".join(f"{k}: {_fmt_sum(v)}" for k, v in dd["by_cot_phase1"].items() if "wow" in k)
                print(f"  cot_prior_oos : {p_parts}")
                print(f"  cot_phase1    : {q_parts}")
            if "by_side_prior_oos" in dd:
                sp_l = " || ".join(f"{k}: {_fmt_sum(v)}" for k, v in dd["by_side_prior_oos"].items())
                sp_p = " || ".join(f"{k}: {_fmt_sum(v)}" for k, v in dd["by_side_phase1"].items())
                print(f"  side_prior_oos: {sp_l}")
                print(f"  side_phase1   : {sp_p}")

    # Print 500k IDR Cent vs Standard Comparison
    print(f"\n{'=' * 125}")
    print("500,000 IDR SURVIVAL: Exness Cent (XAUUSDc, Dynamic 2% Risk) vs Standard (XAUUSDm, Fixed 0.01)")
    print(f"{'=' * 125}")
    for tf_label, cmap in (("M1", m1_out["capital_cmp"]), ("M5", m5_out["capital_cmp"])):
        for key, cv in cmap.items():
            if cv.get("insufficient_trades"):
                print(f"  {tf_label} {key}: insufficient trades ({cv['n']})")
                continue
            c = cv["cent_2pct"]
            s = cv["std_fixed_001"]
            print(
                f"  {tf_label} {key:<34} (n={cv['n']:>3d}) | "
                f"CENT 2%: Final={c['final_idr_hist']:>9,.0f} DD={c['max_dd_pct_hist']:>4.1f}% MC_DD30={c['mc_p_dd30_pct']:>4.1f}% MC_DD50={c['mc_p_dd50_pct']:>4.1f}% Wipe={c['mc_p_wipeout_pct']:>4.1f}% avgLot={c['avg_cent_lot']:.2f} | "
                f"STD 0.01: Final={s['final_idr_hist']:>10,.0f} DD={s['max_dd_pct_hist']:>5.1f}% Wipe={s['mc_p_wipeout_pct']:>4.1f}%"
            )

    out_path = PHASE2_DIR / "phase2_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 structured results to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
