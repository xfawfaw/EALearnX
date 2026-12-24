"""Isolated zero-lookahead offline precision scalping research suite.

Evaluates M1, M3, and M5 precision scalping models on Exness Standard XAUUSDm
(500,000 IDR account, $0.20 base spread) with strictly causal multi-timeframe
features and causal CFTC Disaggregated Gold (GC=088691) COT ablation.

NEVER modifies live INTRADAY_MODE files, journal.db, runtime_state.json, or models/.
All cached datasets and structured results are written under data/research/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.src.sessions import evaluate_session  # noqa: E402

RESEARCH_DIR = PROJECT_ROOT / "data" / "research"
CFTC_API_URL = (
    "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"
    "?cftc_contract_market_code=088691"
    "&$order=report_date_as_yyyy_mm_dd%20DESC&$limit=260"
)
SYMBOL = "XAUUSDm"
INITIAL_EQUITY_IDR = 500_000.0
FIXED_LOT = 0.01

TF_SECONDS: dict[str, int] = {
    "M1": 60,
    "M3": 180,
    "M5": 300,
    "M15": 900,
    "H1": 3600,
    "H4": 14400,
}

TF_FETCH_BARS: dict[str, int] = {
    "M1": 50000,
    "M3": 50000,
    "M5": 50000,
    "M15": 25000,
    "H1": 10000,
    "H4": 3000,
}


@dataclass(frozen=True)
class CostScenario:
    name: str
    spread_usd: float
    limit_slip_usd: float
    market_slip_usd: float


COST_SCENARIOS: tuple[CostScenario, ...] = (
    CostScenario("ZeroCost", spread_usd=0.00, limit_slip_usd=0.00, market_slip_usd=0.00),
    CostScenario("Base", spread_usd=0.20, limit_slip_usd=0.00, market_slip_usd=0.10),
    CostScenario("Realistic", spread_usd=0.30, limit_slip_usd=0.05, market_slip_usd=0.20),
    CostScenario("BearStress", spread_usd=0.45, limit_slip_usd=0.10, market_slip_usd=0.30),
)


@dataclass(frozen=True)
class SignalCandidate:
    bar_idx: int
    side: Literal["LONG", "SHORT"]
    entry_type: Literal["LIMIT", "MARKET"]
    entry_price: float
    sl_price: float
    tp_price: float
    sl_dist: float
    rr: float
    ttl_bars: int
    max_hold_bars: int
    tag: str
    in_kz: bool
    h1_trend: str
    h1_pd: float
    cot_mm_net: float
    cot_mm_wow: float
    cot_mm_z52: float


@dataclass
class TradeRecord:
    sig_bar: int
    fill_bar: int
    exit_bar: int
    open_time: int
    exit_time: int
    side: str
    entry_type: str
    entry_price: float
    sl_price: float
    tp_price: float
    sl_dist: float
    exit_reason: str  # TP, SL, TIME
    gross_usd: float
    cost_usd: float
    net_usd: float
    net_idr: float
    tag: str
    in_kz: bool
    block_idx: int


def fetch_or_load_mt5_data(refresh: bool = False) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Fetch closed MT5 bars (shift=1) and live XAUUSDm IDR symbol economics, cached in data/research/."""
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    specs_path = RESEARCH_DIR / "symbol_specs.json"
    dfs: dict[str, pd.DataFrame] = {}

    need_fetch = refresh or not specs_path.exists()
    for tf in TF_FETCH_BARS:
        if not (RESEARCH_DIR / f"{SYMBOL}_{tf}.csv").exists():
            need_fetch = True

    if not need_fetch:
        specs = json.loads(specs_path.read_text(encoding="utf-8"))
        for tf in TF_FETCH_BARS:
            dfs[tf] = pd.read_csv(RESEARCH_DIR / f"{SYMBOL}_{tf}.csv")
        return dfs, specs

    import MetaTrader5 as mt5

    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        mt5.symbol_select(SYMBOL, True)
        acc = mt5.account_info()
        info = mt5.symbol_info(SYMBOL)
        if info is None:
            raise RuntimeError(f"symbol_info({SYMBOL}) returned None")

        margin_001 = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, SYMBOL, FIXED_LOT, info.ask)
        pnl_1usd_001 = mt5.order_calc_profit(mt5.ORDER_TYPE_BUY, SYMBOL, FIXED_LOT, info.ask, info.ask + 1.0)
        if margin_001 is None or pnl_1usd_001 is None:
            raise RuntimeError("order_calc_margin / order_calc_profit returned None")

        specs = {
            "account_login": int(acc.login) if acc else 0,
            "account_server": str(acc.server) if acc else "",
            "account_currency": str(acc.currency) if acc else "IDR",
            "account_balance": float(acc.balance) if acc else INITIAL_EQUITY_IDR,
            "account_leverage": int(acc.leverage) if acc else 2000,
            "symbol": SYMBOL,
            "digits": int(info.digits),
            "point": float(info.point),
            "spread_pts": int(info.spread),
            "spread_usd": float(info.spread * info.point),
            "contract_size": float(info.trade_contract_size),
            "volume_min": float(info.volume_min),
            "volume_step": float(info.volume_step),
            "bid": float(info.bid),
            "ask": float(info.ask),
            "tick_size": float(info.trade_tick_size),
            "tick_value_idr": float(info.trade_tick_value),
            "margin_001lot_idr": float(margin_001),
            "margin_001lot_hmr_200_idr": float(margin_001 * (acc.leverage / 200.0)) if acc else float(margin_001 * 10.0),
            "idr_per_1usd_001lot": float(pnl_1usd_001),
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        specs_path.write_text(json.dumps(specs, indent=2), encoding="utf-8")

        tf_map = {
            "M1": mt5.TIMEFRAME_M1,
            "M3": mt5.TIMEFRAME_M3,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
        }
        for tf, n_bars in TF_FETCH_BARS.items():
            rates = mt5.copy_rates_from_pos(SYMBOL, tf_map[tf], 1, n_bars)
            if rates is None or len(rates) == 0:
                raise RuntimeError(f"MT5 returned no bars for {SYMBOL} {tf}: {mt5.last_error()}")
            df = pd.DataFrame(rates)
            df = df.rename(columns={"time": "open_time", "tick_volume": "volume"})
            df = df[["open_time", "open", "high", "low", "close", "volume", "spread"]].copy()
            df["open_time"] = df["open_time"].astype(np.int64)
            df["close_time"] = df["open_time"] + TF_SECONDS[tf]
            df = df.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)
            df.to_csv(RESEARCH_DIR / f"{SYMBOL}_{tf}.csv", index=False)
            dfs[tf] = df
    finally:
        mt5.shutdown()

    return dfs, specs


def _next_friday_release_utc(report_dt: datetime) -> int:
    """Map CFTC report date (typically Tuesday) to its public Friday 20:30 UTC release timestamp."""
    d = report_dt.date()
    days_to_fri = (4 - d.weekday()) % 7
    if days_to_fri == 0:
        days_to_fri = 7
    fri = d + timedelta(days=days_to_fri)
    rel = datetime(fri.year, fri.month, fri.day, 20, 30, 0, tzinfo=timezone.utc)
    return int(rel.timestamp())


def fetch_or_load_cftc_cot(refresh: bool = False) -> pd.DataFrame:
    """Fetch & parse 260 weeks of CFTC Disaggregated Gold (088691) with causal Friday 20:30 UTC release times."""
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RESEARCH_DIR / "cftc_gold_disagg.json"
    if refresh or not cache_path.exists():
        req = urllib.request.Request(CFTC_API_URL, headers={"User-Agent": "EA-LearningX-Research/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw_text = resp.read().decode("utf-8")
        cache_path.write_text(raw_text, encoding="utf-8")
        raw = json.loads(raw_text)
    else:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))

    if not raw:
        raise RuntimeError("CFTC Disaggregated Gold response is empty")

    rows: list[dict[str, Any]] = []
    for r in raw:
        dt_str = str(r.get("report_date_as_yyyy_mm_dd", ""))[:10]
        if not dt_str:
            continue
        rep_dt = datetime.strptime(dt_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        mm_long = float(r.get("m_money_positions_long_all", 0.0))
        mm_short = float(r.get("m_money_positions_short_all", 0.0))
        swap_long = float(r.get("swap_positions_long_all", 0.0))
        swap_short = float(r.get("swap__positions_short_all", 0.0))
        prod_long = float(r.get("prod_merc_positions_long", 0.0))
        prod_short = float(r.get("prod_merc_positions_short", 0.0))
        oi = float(r.get("open_interest_all", 0.0))
        rows.append(
            {
                "report_date": dt_str,
                "report_weekday": rep_dt.strftime("%a"),
                "release_utc": _next_friday_release_utc(rep_dt),
                "mm_long": mm_long,
                "mm_short": mm_short,
                "mm_net": mm_long - mm_short,
                "swap_net": swap_long - swap_short,
                "prod_net": prod_long - prod_short,
                "open_interest": oi,
            }
        )

    cot_df = pd.DataFrame(rows).sort_values("release_utc").drop_duplicates("release_utc").reset_index(drop=True)
    cot_df["mm_wow_delta"] = cot_df["mm_net"].diff().fillna(0.0)
    # Causal rolling 52-week z-score (strictly past & current released reports)
    roll_mean = cot_df["mm_net"].rolling(52, min_periods=20).mean()
    roll_std = cot_df["mm_net"].rolling(52, min_periods=20).std().replace(0.0, np.nan)
    cot_df["mm_z52"] = ((cot_df["mm_net"] - roll_mean) / roll_std).fillna(0.0)
    return cot_df


def compute_atr_series(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    prev_c = np.concatenate([[closes[0]], closes[:-1]])
    tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)))
    return pd.Series(tr, dtype=float).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=float)


def compute_causal_swings(highs: np.ndarray, lows: np.ndarray, lookback: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Return last confirmed causal swing high and swing low arrays.

    A fractal swing at index s is ONLY revealed at bar t >= s + lookback (zero lookahead).
    """
    n = len(highs)
    last_sh = np.full(n, np.nan, dtype=float)
    last_sl = np.full(n, np.nan, dtype=float)
    cur_sh = np.nan
    cur_sl = np.nan

    for t in range(n):
        s = t - lookback
        if s >= lookback:
            hi_s = highs[s]
            lo_s = lows[s]
            is_sh = True
            is_sl = True
            for j in range(s - lookback, s):
                if hi_s < highs[j]:
                    is_sh = False
                if lo_s > lows[j]:
                    is_sl = False
            for j in range(s + 1, s + lookback + 1):
                if hi_s <= highs[j]:
                    is_sh = False
                if lo_s >= lows[j]:
                    is_sl = False
            if is_sh:
                cur_sh = hi_s
            if is_sl:
                cur_sl = lo_s
        last_sh[t] = cur_sh
        last_sl[t] = cur_sl
    return last_sh, last_sl


def build_htf_features(h1_df: pd.DataFrame, m15_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly causal H1 trend/P-D and M15 confirmed swings indexed by bar close_time."""
    h1 = h1_df.copy().sort_values("close_time").reset_index(drop=True)
    h1_c = h1["close"]
    h1_ema21 = h1_c.ewm(span=21, adjust=False).mean()
    h1_ema50 = h1_c.ewm(span=50, adjust=False).mean()
    h1_hi48 = h1["high"].rolling(48, min_periods=12).max()
    h1_lo48 = h1["low"].rolling(48, min_periods=12).min()
    span = (h1_hi48 - h1_lo48).replace(0.0, np.nan)
    h1["h1_pd"] = ((h1_c - h1_lo48) / span).fillna(0.5).clip(0.0, 1.0)

    # Causal H1 BOS confirmation on fractal swings (lookback=2)
    h1_sh, h1_sl = compute_causal_swings(h1["high"].to_numpy(float), h1["low"].to_numpy(float), lookback=2)
    h1_bos_dir = np.zeros(len(h1), dtype=int)
    cur_bos = 0
    for i in range(1, len(h1)):
        if not np.isnan(h1_sh[i]) and h1["close"].iat[i] > h1_sh[i]:
            cur_bos = 1
        elif not np.isnan(h1_sl[i]) and h1["close"].iat[i] < h1_sl[i]:
            cur_bos = -1
        h1_bos_dir[i] = cur_bos

    trend = []
    e21 = h1_ema21.to_numpy(float)
    e50 = h1_ema50.to_numpy(float)
    cls = h1_c.to_numpy(float)
    for i in range(len(h1)):
        if e21[i] > e50[i] and (cls[i] > e21[i] or h1_bos_dir[i] == 1):
            trend.append("BULLISH")
        elif e21[i] < e50[i] and (cls[i] < e21[i] or h1_bos_dir[i] == -1):
            trend.append("BEARISH")
        else:
            trend.append("RANGING")
    h1["h1_trend"] = trend
    h1_out = h1[["close_time", "h1_trend", "h1_pd"]].copy()

    m15 = m15_df.copy().sort_values("close_time").reset_index(drop=True)
    m15_sh, m15_sl = compute_causal_swings(m15["high"].to_numpy(float), m15["low"].to_numpy(float), lookback=2)
    m15["m15_sh"] = m15_sh
    m15["m15_sl"] = m15_sl
    m15_out = m15[["close_time", "m15_sh", "m15_sl"]].copy()
    return h1_out, m15_out


def prepare_base_dataframe(
    df: pd.DataFrame,
    h1_feat: pd.DataFrame,
    m15_feat: pd.DataFrame,
    cot_df: pd.DataFrame,
    tf: str,
) -> pd.DataFrame:
    """Attach strictly causal indicators, session ranges, HTF context, and CFTC COT features."""
    base = df.copy().sort_values("close_time").reset_index(drop=True)
    base["atr"] = compute_atr_series(base, period=14)
    # Causal rolling percentile rank of ATR over last 100 bars
    atr_s = pd.Series(base["atr"], dtype=float)
    base["atr_pct_rank"] = atr_s.rolling(100, min_periods=20).rank(pct=True).fillna(0.5).to_numpy(float)
    vol_ma = base["volume"].rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    base["rvol"] = (base["volume"] / vol_ma).fillna(1.0).clip(0.0, 10.0)

    # Local causal swings (lookback=2) for MSS detection
    sh, sl = compute_causal_swings(base["high"].to_numpy(float), base["low"].to_numpy(float), lookback=2)
    base["loc_sh"] = sh
    base["loc_sl"] = sl

    # L4 Control indicator stack: EMA9, EMA21, MACD(12,26,9), RSI(14)
    c_s = base["close"].astype(float)
    base["ema9"] = c_s.ewm(span=9, adjust=False).mean()
    base["ema21"] = c_s.ewm(span=21, adjust=False).mean()
    ema12 = c_s.ewm(span=12, adjust=False).mean()
    ema26 = c_s.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    base["macd_hist"] = macd - macd_sig
    delta = c_s.diff().fillna(0.0)
    up = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    dn = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = up / dn.replace(0.0, np.nan)
    base["rsi14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # UTC calendar & causal session markers (evaluated at bar close time)
    ts_utc = pd.to_datetime(base["close_time"], unit="s", utc=True)
    base["utc_date"] = ts_utc.dt.strftime("%Y-%m-%d").to_numpy()
    base["utc_hour"] = ts_utc.dt.hour.to_numpy(dtype=int)
    base["utc_min"] = ts_utc.dt.minute.to_numpy(dtype=int)
    base["utc_weekday"] = ts_utc.dt.day_of_week.to_numpy(dtype=int)

    # Reuse python.src.sessions.evaluate_session for exact parity with live bot
    sess_names: list[str] = []
    in_kz_list: list[bool] = []
    cache: dict[tuple[int, int, bool], tuple[str, bool]] = {}
    for wd, hr, mn in zip(base["utc_weekday"], base["utc_hour"], base["utc_min"]):
        key = (int(wd), int(hr), int(mn) >= 55)
        cached = cache.get(key)
        if cached is None:
            dt = datetime(2026, 11, 2 + int(wd), int(hr), 56 if int(mn) >= 55 else 0, tzinfo=timezone.utc)
            st = evaluate_session(dt)
            cached = (st.session_name, bool(st.in_killzone))
            cache[key] = cached
        sess_names.append(cached[0])
        in_kz_list.append(cached[1])
    base["session_name"] = sess_names
    base["in_kz"] = in_kz_list
    # Strict London (07-11) & NY Prime (12-16) scalp KZ
    base["in_scalp_kz"] = (
        ((base["utc_hour"] >= 7) & (base["utc_hour"] < 11))
        | ((base["utc_hour"] >= 12) & (base["utc_hour"] < 16))
    ) & (base["utc_weekday"] < 5) & ~((base["utc_weekday"] == 4) & (base["utc_hour"] >= 15))

    # Causal Asia H/L (00:00-06:59 UTC locked at 07:00 UTC) and PDH/PDL (previous UTC day)
    n = len(base)
    asia_hi = np.full(n, np.nan, dtype=float)
    asia_lo = np.full(n, np.nan, dtype=float)
    pdh = np.full(n, np.nan, dtype=float)
    pdl = np.full(n, np.nan, dtype=float)

    highs = base["high"].to_numpy(float)
    lows = base["low"].to_numpy(float)
    dates = base["utc_date"].to_numpy()
    hours = base["utc_hour"].to_numpy(int)

    cur_date = ""
    cur_day_hi = -np.inf
    cur_day_lo = np.inf
    prev_day_hi = np.nan
    prev_day_lo = np.nan
    cur_asia_hi = -np.inf
    cur_asia_lo = np.inf
    locked_asia_hi = np.nan
    locked_asia_lo = np.nan

    for i in range(n):
        d = dates[i]
        hr = hours[i]
        if d != cur_date:
            if cur_date != "":
                prev_day_hi = cur_day_hi
                prev_day_lo = cur_day_lo
            cur_date = d
            cur_day_hi = highs[i]
            cur_day_lo = lows[i]
            cur_asia_hi = -np.inf
            cur_asia_lo = np.inf
            locked_asia_hi = np.nan
            locked_asia_lo = np.nan
        else:
            if highs[i] > cur_day_hi:
                cur_day_hi = highs[i]
            if lows[i] < cur_day_lo:
                cur_day_lo = lows[i]

        if hr < 7:
            if highs[i] > cur_asia_hi:
                cur_asia_hi = highs[i]
            if lows[i] < cur_asia_lo:
                cur_asia_lo = lows[i]
        else:
            if np.isfinite(cur_asia_hi) and np.isnan(locked_asia_hi):
                locked_asia_hi = cur_asia_hi
                locked_asia_lo = cur_asia_lo

        asia_hi[i] = locked_asia_hi
        asia_lo[i] = locked_asia_lo
        pdh[i] = prev_day_hi
        pdl[i] = prev_day_lo

    base["asia_hi"] = asia_hi
    base["asia_lo"] = asia_lo
    base["pdh"] = pdh
    base["pdl"] = pdl

    # Causal backward merge_asof for H1, M15, and CFTC COT (bar close_time >= HTF close / release_utc)
    base = pd.merge_asof(
        base,
        h1_feat.sort_values("close_time"),
        on="close_time",
        direction="backward",
    )
    base = pd.merge_asof(
        base,
        m15_feat.sort_values("close_time"),
        on="close_time",
        direction="backward",
    )
    base = pd.merge_asof(
        base,
        cot_df[["release_utc", "mm_net", "mm_wow_delta", "mm_z52", "swap_net"]].sort_values("release_utc"),
        left_on="close_time",
        right_on="release_utc",
        direction="backward",
    )
    base["h1_trend"] = base["h1_trend"].fillna("RANGING")
    base["h1_pd"] = base["h1_pd"].fillna(0.5)
    base["mm_net"] = base["mm_net"].fillna(0.0)
    base["mm_wow_delta"] = base["mm_wow_delta"].fillna(0.0)
    base["mm_z52"] = base["mm_z52"].fillna(0.0)
    base["swap_net"] = base["swap_net"].fillna(0.0)
    return base


def _sl_bounds(tf: str, atr: float) -> tuple[float, float]:
    """Return ATR-grounded structural SL bounds (min_sl, max_sl) in USD for each timeframe."""
    if tf == "M1":
        return max(1.80, 1.0 * atr), max(5.00, 2.5 * atr)
    if tf == "M3":
        return max(2.50, 1.0 * atr), max(9.00, 2.5 * atr)
    return max(3.50, 1.0 * atr), max(12.00, 2.5 * atr)


def _clamp_sl(
    side: Literal["LONG", "SHORT"],
    entry: float,
    raw_sl: float,
    min_sl: float,
    max_sl: float,
) -> tuple[float, float] | None:
    """Validate and clamp SL distance strictly inside [min_sl, max_sl]."""
    dist = (entry - raw_sl) if side == "LONG" else (raw_sl - entry)
    if dist <= 0.0 or dist > max_sl * 1.15:
        # Reject absurdly wide structural stops instead of shrinking stop inside invalidation
        return None
    dist = max(min_sl, min(max_sl, dist))
    sl = (entry - dist) if side == "LONG" else (entry + dist)
    return round(sl, 3), round(dist, 3)


def generate_model_a_sweep_mss_ifvg(
    df: pd.DataFrame,
    tf: str,
    rr: float = 1.5,
    end_offset: int = 2,
) -> list[SignalCandidate]:
    """Model A: Causal ERL Sweep -> Displacement MSS or IFVG -> Passive Limit Retest at 50% FVG/IFVG."""
    ttl = 5 if tf == "M1" else 3
    max_hold = 20

    opens = df["open"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    closes = df["close"].to_numpy(float)
    atrs = df["atr"].to_numpy(float)
    loc_sh = df["loc_sh"].to_numpy(float)
    loc_sl = df["loc_sl"].to_numpy(float)
    asia_hi = df["asia_hi"].to_numpy(float)
    asia_lo = df["asia_lo"].to_numpy(float)
    pdh = df["pdh"].to_numpy(float)
    pdl = df["pdl"].to_numpy(float)
    m15_sh = df["m15_sh"].to_numpy(float)
    m15_sl = df["m15_sl"].to_numpy(float)
    in_kz = df["in_scalp_kz"].to_numpy(bool)
    h1_tr = df["h1_trend"].to_numpy()
    h1_pd = df["h1_pd"].to_numpy(float)
    cot_net = df["mm_net"].to_numpy(float)
    cot_wow = df["mm_wow_delta"].to_numpy(float)
    cot_z = df["mm_z52"].to_numpy(float)

    # Track recent active local FVGs causally: tuples (direction, low, high, created_bar)
    active_bull_fvgs: list[tuple[float, float, int]] = []
    active_bear_fvgs: list[tuple[float, float, int]] = []

    last_bull_sweep_bar = -999
    last_bull_sweep_low = np.nan
    last_bear_sweep_bar = -999
    last_bear_sweep_high = np.nan

    signals: list[SignalCandidate] = []
    n = len(df)
    min_fvg_usd = 0.25 if tf == "M1" else 0.40

    for i in range(5, n - end_offset):
        atr = max(atrs[i], 0.5)
        min_sl, max_sl = _sl_bounds(tf, atr)
        c_open, c_high, c_low, c_close = opens[i], highs[i], lows[i], closes[i]
        rng = max(c_high - c_low, 1e-6)
        body = abs(c_close - c_open)

        # 1) Detect causal ERL sweep on bar i
        ssl_levels = [x for x in (asia_lo[i], pdl[i], m15_sl[i]) if not np.isnan(x)]
        bsl_levels = [x for x in (asia_hi[i], pdh[i], m15_sh[i]) if not np.isnan(x)]

        for lvl in ssl_levels:
            if c_low < lvl and c_close > lvl:
                last_bull_sweep_bar = i
                last_bull_sweep_low = c_low
                break
        for lvl in bsl_levels:
            if c_high > lvl and c_close < lvl:
                last_bear_sweep_bar = i
                last_bear_sweep_high = c_high
                break

        # 2) Check displacement + IFVG (closing through opposing active FVG) BEFORE adding new FVGs
        is_disp_bull = (c_close > c_open) and (body / rng >= 0.55) and (rng >= 1.1 * atr)
        is_disp_bear = (c_close < c_open) and (body / rng >= 0.55) and (rng >= 1.1 * atr)

        inverted_bull_zone: tuple[float, float] | None = None
        if is_disp_bull:
            still_bear: list[tuple[float, float, int]] = []
            for glow, ghigh, cb in active_bear_fvgs:
                if i - cb > 30:
                    continue
                if c_close > ghigh:
                    inverted_bull_zone = (glow, ghigh)
                else:
                    still_bear.append((glow, ghigh, cb))
            active_bear_fvgs = still_bear
        else:
            active_bear_fvgs = [(gl, gh, cb) for (gl, gh, cb) in active_bear_fvgs if i - cb <= 30 and c_close <= gh]

        inverted_bear_zone: tuple[float, float] | None = None
        if is_disp_bear:
            still_bull: list[tuple[float, float, int]] = []
            for glow, ghigh, cb in active_bull_fvgs:
                if i - cb > 30:
                    continue
                if c_close < glow:
                    inverted_bear_zone = (glow, ghigh)
                else:
                    still_bull.append((glow, ghigh, cb))
            active_bull_fvgs = still_bull
        else:
            active_bull_fvgs = [(gl, gh, cb) for (gl, gh, cb) in active_bull_fvgs if i - cb <= 30 and c_close >= gl]

        # 3) Check newly formed local 3-candle FVG ending on bar i
        new_bull_fvg: tuple[float, float] | None = None
        new_bear_fvg: tuple[float, float] | None = None
        if lows[i] - highs[i - 2] >= min_fvg_usd:
            new_bull_fvg = (highs[i - 2], lows[i])
            active_bull_fvgs.append((highs[i - 2], lows[i], i))
        if lows[i - 2] - highs[i] >= min_fvg_usd:
            new_bear_fvg = (highs[i], lows[i - 2])
            active_bear_fvgs.append((highs[i], lows[i - 2], i))

        # Keep active lists bounded
        if len(active_bull_fvgs) > 12:
            active_bull_fvgs = active_bull_fvgs[-12:]
        if len(active_bear_fvgs) > 12:
            active_bear_fvgs = active_bear_fvgs[-12:]

        # 4) Trigger Bullish Sweep -> MSS / IFVG -> BUY_LIMIT at 50% zone
        if is_disp_bull and (i - last_bull_sweep_bar <= 6) and not np.isnan(last_bull_sweep_low):
            mss_up = (not np.isnan(loc_sh[i])) and (c_close > loc_sh[i])
            zone = inverted_bull_zone or (new_bull_fvg if mss_up else None)
            if zone is not None:
                entry = round(0.5 * (zone[0] + zone[1]), 3)
                if entry < c_close - 0.10:
                    raw_sl = min(last_bull_sweep_low - 0.30, zone[0] - 0.30)
                    clamped = _clamp_sl("LONG", entry, raw_sl, min_sl, max_sl)
                    if clamped is not None:
                        sl_p, sl_d = clamped
                        tp_p = round(entry + sl_d * rr, 3)
                        signals.append(
                            SignalCandidate(
                                bar_idx=i,
                                side="LONG",
                                entry_type="LIMIT",
                                entry_price=entry,
                                sl_price=sl_p,
                                tp_price=tp_p,
                                sl_dist=sl_d,
                                rr=rr,
                                ttl_bars=ttl,
                                max_hold_bars=max_hold,
                                tag="A_IFVG" if inverted_bull_zone is not None else "A_MSS_FVG",
                                in_kz=bool(in_kz[i]),
                                h1_trend=str(h1_tr[i]),
                                h1_pd=float(h1_pd[i]),
                                cot_mm_net=float(cot_net[i]),
                                cot_mm_wow=float(cot_wow[i]),
                                cot_mm_z52=float(cot_z[i]),
                            )
                        )
                        last_bull_sweep_bar = -999

        # 5) Trigger Bearish Sweep -> MSS / IFVG -> SELL_LIMIT at 50% zone
        if is_disp_bear and (i - last_bear_sweep_bar <= 6) and not np.isnan(last_bear_sweep_high):
            mss_dn = (not np.isnan(loc_sl[i])) and (c_close < loc_sl[i])
            zone = inverted_bear_zone or (new_bear_fvg if mss_dn else None)
            if zone is not None:
                entry = round(0.5 * (zone[0] + zone[1]), 3)
                if entry > c_close + 0.10:
                    raw_sl = max(last_bear_sweep_high + 0.30, zone[1] + 0.30)
                    clamped = _clamp_sl("SHORT", entry, raw_sl, min_sl, max_sl)
                    if clamped is not None:
                        sl_p, sl_d = clamped
                        tp_p = round(entry - sl_d * rr, 3)
                        signals.append(
                            SignalCandidate(
                                bar_idx=i,
                                side="SHORT",
                                entry_type="LIMIT",
                                entry_price=entry,
                                sl_price=sl_p,
                                tp_price=tp_p,
                                sl_dist=sl_d,
                                rr=rr,
                                ttl_bars=ttl,
                                max_hold_bars=max_hold,
                                tag="A_IFVG" if inverted_bear_zone is not None else "A_MSS_FVG",
                                in_kz=bool(in_kz[i]),
                                h1_trend=str(h1_tr[i]),
                                h1_pd=float(h1_pd[i]),
                                cot_mm_net=float(cot_net[i]),
                                cot_mm_wow=float(cot_wow[i]),
                                cot_mm_z52=float(cot_z[i]),
                            )
                        )
                        last_bear_sweep_bar = -999

    return signals


def generate_model_b_session_raid(
    df: pd.DataFrame,
    tf: str,
    entry_type: Literal["LIMIT", "MARKET"] = "LIMIT",
    rr: float = 1.5,
) -> list[SignalCandidate]:
    """Model B: London (07-10:30) / NY (12-15:30) wick raid of Asia H/L or PDH/PDL closing back inside."""
    ttl = 5 if tf == "M1" else 3
    max_hold = 20

    opens = df["open"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    closes = df["close"].to_numpy(float)
    atrs = df["atr"].to_numpy(float)
    asia_hi = df["asia_hi"].to_numpy(float)
    asia_lo = df["asia_lo"].to_numpy(float)
    pdh = df["pdh"].to_numpy(float)
    pdl = df["pdl"].to_numpy(float)
    hours = df["utc_hour"].to_numpy(int)
    mins = df["utc_min"].to_numpy(int)
    wds = df["utc_weekday"].to_numpy(int)
    in_kz = df["in_scalp_kz"].to_numpy(bool)
    h1_tr = df["h1_trend"].to_numpy()
    h1_pd = df["h1_pd"].to_numpy(float)
    cot_net = df["mm_net"].to_numpy(float)
    cot_wow = df["mm_wow_delta"].to_numpy(float)
    cot_z = df["mm_z52"].to_numpy(float)

    signals: list[SignalCandidate] = []
    n = len(df)
    for i in range(5, n - 2):
        wd = wds[i]
        hm = hours[i] * 60 + mins[i]
        in_raid_win = (wd < 5) and ((420 <= hm < 630) or (720 <= hm < 930)) and not (wd == 4 and hm >= 900)
        if not in_raid_win:
            continue

        atr = max(atrs[i], 0.5)
        min_sl, max_sl = _sl_bounds(tf, atr)
        o, h, lo, c = opens[i], highs[i], lows[i], closes[i]
        rng = max(h - lo, 1e-6)
        lo_wick = min(o, c) - lo
        hi_wick = h - max(o, c)

        # Bullish raid below Asia Low or PDL
        ssl_lvls = [x for x in (asia_lo[i], pdl[i]) if not np.isnan(x)]
        for lvl in ssl_lvls:
            if (lvl - lo >= 0.20 * atr) and (c > lvl) and (lo_wick / rng >= 0.35):
                entry = round(0.5 * (lo + min(o, c)), 3) if entry_type == "LIMIT" else round(c, 3)
                raw_sl = lo - 0.30
                clamped = _clamp_sl("LONG", entry, raw_sl, min_sl, max_sl)
                if clamped is not None:
                    sl_p, sl_d = clamped
                    tp_p = round(entry + sl_d * rr, 3)
                    signals.append(
                        SignalCandidate(
                            bar_idx=i,
                            side="LONG",
                            entry_type=entry_type,
                            entry_price=entry,
                            sl_price=sl_p,
                            tp_price=tp_p,
                            sl_dist=sl_d,
                            rr=rr,
                            ttl_bars=ttl,
                            max_hold_bars=max_hold,
                            tag=f"B_RAID_{entry_type[0]}",
                            in_kz=bool(in_kz[i]),
                            h1_trend=str(h1_tr[i]),
                            h1_pd=float(h1_pd[i]),
                            cot_mm_net=float(cot_net[i]),
                            cot_mm_wow=float(cot_wow[i]),
                            cot_mm_z52=float(cot_z[i]),
                        )
                    )
                break

        # Bearish raid above Asia High or PDH
        bsl_lvls = [x for x in (asia_hi[i], pdh[i]) if not np.isnan(x)]
        for lvl in bsl_lvls:
            if (h - lvl >= 0.20 * atr) and (c < lvl) and (hi_wick / rng >= 0.35):
                entry = round(0.5 * (h + max(o, c)), 3) if entry_type == "LIMIT" else round(c, 3)
                raw_sl = h + 0.30
                clamped = _clamp_sl("SHORT", entry, raw_sl, min_sl, max_sl)
                if clamped is not None:
                    sl_p, sl_d = clamped
                    tp_p = round(entry - sl_d * rr, 3)
                    signals.append(
                        SignalCandidate(
                            bar_idx=i,
                            side="SHORT",
                            entry_type=entry_type,
                            entry_price=entry,
                            sl_price=sl_p,
                            tp_price=tp_p,
                            sl_dist=sl_d,
                            rr=rr,
                            ttl_bars=ttl,
                            max_hold_bars=max_hold,
                            tag=f"B_RAID_{entry_type[0]}",
                            in_kz=bool(in_kz[i]),
                            h1_trend=str(h1_tr[i]),
                            h1_pd=float(h1_pd[i]),
                            cot_mm_net=float(cot_net[i]),
                            cot_mm_wow=float(cot_wow[i]),
                            cot_mm_z52=float(cot_z[i]),
                        )
                    )
                break

    return signals


def generate_model_c_squeeze_bo_retest(
    df: pd.DataFrame,
    tf: str,
    rr: float = 1.5,
) -> list[SignalCandidate]:
    """Model C: H1-aligned volatility squeeze breakout -> passive limit retest of breakout edge / FVG."""
    ttl = 5 if tf == "M1" else 3
    max_hold = 20

    opens = df["open"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    closes = df["close"].to_numpy(float)
    atrs = df["atr"].to_numpy(float)
    atr_rank = df["atr_pct_rank"].to_numpy(float)
    rvol = df["rvol"].to_numpy(float)
    in_kz = df["in_scalp_kz"].to_numpy(bool)
    h1_tr = df["h1_trend"].to_numpy()
    h1_pd = df["h1_pd"].to_numpy(float)
    cot_net = df["mm_net"].to_numpy(float)
    cot_wow = df["mm_wow_delta"].to_numpy(float)
    cot_z = df["mm_z52"].to_numpy(float)

    box_hi = pd.Series(highs).shift(1).rolling(12).max().to_numpy(float)
    box_lo = pd.Series(lows).shift(1).rolling(12).min().to_numpy(float)
    prev_atr_rank = pd.Series(atr_rank).shift(1).rolling(5).min().to_numpy(float)

    signals: list[SignalCandidate] = []
    n = len(df)
    for i in range(20, n - 2):
        if np.isnan(box_hi[i]) or np.isnan(prev_atr_rank[i]) or prev_atr_rank[i] > 0.35:
            continue
        atr = max(atrs[i], 0.5)
        min_sl, max_sl = _sl_bounds(tf, atr)
        o, h, lo, c = opens[i], highs[i], lows[i], closes[i]
        rng = max(h - lo, 1e-6)
        body = abs(c - o)
        if body / rng < 0.60 or rng < 1.3 * atr or rvol[i] < 1.2:
            continue

        mid_box = 0.5 * (box_hi[i] + box_lo[i])
        # Bullish breakout
        if c > o and c > box_hi[i]:
            # Retest limit at breakout box top (or FVG edge if created)
            entry = round(box_hi[i], 3)
            raw_sl = min(lo - 0.30, mid_box)
            clamped = _clamp_sl("LONG", entry, raw_sl, min_sl, max_sl)
            if clamped is not None:
                sl_p, sl_d = clamped
                tp_p = round(entry + sl_d * rr, 3)
                signals.append(
                    SignalCandidate(
                        bar_idx=i,
                        side="LONG",
                        entry_type="LIMIT",
                        entry_price=entry,
                        sl_price=sl_p,
                        tp_price=tp_p,
                        sl_dist=sl_d,
                        rr=rr,
                        ttl_bars=ttl,
                        max_hold_bars=max_hold,
                        tag="C_SQZ_BO",
                        in_kz=bool(in_kz[i]),
                        h1_trend=str(h1_tr[i]),
                        h1_pd=float(h1_pd[i]),
                        cot_mm_net=float(cot_net[i]),
                        cot_mm_wow=float(cot_wow[i]),
                        cot_mm_z52=float(cot_z[i]),
                    )
                )
        # Bearish breakout
        elif c < o and c < box_lo[i]:
            entry = round(box_lo[i], 3)
            raw_sl = max(h + 0.30, mid_box)
            clamped = _clamp_sl("SHORT", entry, raw_sl, min_sl, max_sl)
            if clamped is not None:
                sl_p, sl_d = clamped
                tp_p = round(entry - sl_d * rr, 3)
                signals.append(
                    SignalCandidate(
                        bar_idx=i,
                        side="SHORT",
                        entry_type="LIMIT",
                        entry_price=entry,
                        sl_price=sl_p,
                        tp_price=tp_p,
                        sl_dist=sl_d,
                        rr=rr,
                        ttl_bars=ttl,
                        max_hold_bars=max_hold,
                        tag="C_SQZ_BO",
                        in_kz=bool(in_kz[i]),
                        h1_trend=str(h1_tr[i]),
                        h1_pd=float(h1_pd[i]),
                        cot_mm_net=float(cot_net[i]),
                        cot_mm_wow=float(cot_wow[i]),
                        cot_mm_z52=float(cot_z[i]),
                    )
                )

    return signals


def generate_model_d_l4_control(
    df: pd.DataFrame,
    tf: str,
    rr: float = 1.5,
) -> list[SignalCandidate]:
    """Model D (Null Control): Roadmap L4 multi-indicator stack (EMA9/21 + MACD hist flip + RSI14, market entry)."""
    max_hold = 20

    closes = df["close"].to_numpy(float)
    atrs = df["atr"].to_numpy(float)
    ema9 = df["ema9"].to_numpy(float)
    ema21 = df["ema21"].to_numpy(float)
    macd_h = df["macd_hist"].to_numpy(float)
    rsi = df["rsi14"].to_numpy(float)
    in_kz = df["in_scalp_kz"].to_numpy(bool)
    h1_tr = df["h1_trend"].to_numpy()
    h1_pd = df["h1_pd"].to_numpy(float)
    cot_net = df["mm_net"].to_numpy(float)
    cot_wow = df["mm_wow_delta"].to_numpy(float)
    cot_z = df["mm_z52"].to_numpy(float)

    signals: list[SignalCandidate] = []
    n = len(df)
    for i in range(30, n - 2):
        atr = max(atrs[i], 0.5)
        min_sl, max_sl = _sl_bounds(tf, atr)
        sl_d = max(min_sl, min(max_sl, 1.2 * atr))
        entry = round(closes[i], 3)

        if ema9[i] > ema21[i] and macd_h[i] > 0.0 and macd_h[i - 1] <= 0.0 and 50.0 < rsi[i] < 72.0:
            signals.append(
                SignalCandidate(
                    bar_idx=i,
                    side="LONG",
                    entry_type="MARKET",
                    entry_price=entry,
                    sl_price=round(entry - sl_d, 3),
                    tp_price=round(entry + sl_d * rr, 3),
                    sl_dist=round(sl_d, 3),
                    rr=rr,
                    ttl_bars=1,
                    max_hold_bars=max_hold,
                    tag="D_L4_CTRL",
                    in_kz=bool(in_kz[i]),
                    h1_trend=str(h1_tr[i]),
                    h1_pd=float(h1_pd[i]),
                    cot_mm_net=float(cot_net[i]),
                    cot_mm_wow=float(cot_wow[i]),
                    cot_mm_z52=float(cot_z[i]),
                )
            )
        elif ema9[i] < ema21[i] and macd_h[i] < 0.0 and macd_h[i - 1] >= 0.0 and 28.0 < rsi[i] < 50.0:
            signals.append(
                SignalCandidate(
                    bar_idx=i,
                    side="SHORT",
                    entry_type="MARKET",
                    entry_price=entry,
                    sl_price=round(entry + sl_d, 3),
                    tp_price=round(entry - sl_d * rr, 3),
                    sl_dist=round(sl_d, 3),
                    rr=rr,
                    ttl_bars=1,
                    max_hold_bars=max_hold,
                    tag="D_L4_CTRL",
                    in_kz=bool(in_kz[i]),
                    h1_trend=str(h1_tr[i]),
                    h1_pd=float(h1_pd[i]),
                    cot_mm_net=float(cot_net[i]),
                    cot_mm_wow=float(cot_wow[i]),
                    cot_mm_z52=float(cot_z[i]),
                )
            )

    return signals


def simulate_signals(
    df: pd.DataFrame,
    signals: list[SignalCandidate],
    cost: CostScenario,
    idr_per_usd: float,
    margin_idr: float,
    n_blocks: int,
    loss_cooldown_bars: int = 3,
    filter_kz: bool = False,
    filter_h1: Literal["NONE", "TREND", "PD"] = "NONE",
    filter_cot: Literal["NONE", "FLOW", "CROWD_VETO"] = "NONE",
) -> tuple[list[TradeRecord], dict[str, Any]]:
    """Simulate sequential non-overlapping fills with conservative tie-breaking and trade-through limit fills."""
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
        elif filter_cot == "CROWD_VETO":
            if s.side == "LONG" and s.cot_mm_z52 > 1.75:
                continue
            if s.side == "SHORT" and s.cot_mm_z52 < -1.75:
                continue
        filtered.append(s)

    trades: list[TradeRecord] = []
    busy_until_bar = -1
    limit_attempts = 0
    limit_fills = 0

    for s in filtered:
        if s.bar_idx <= busy_until_bar:
            continue
        if s.bar_idx + 1 >= n:
            continue

        fill_bar = -1
        entry_fill = s.entry_price
        sl_p = s.sl_price
        tp_p = s.tp_price

        # Exact MT5 Bid-OHLC Bid/Ask execution (zero spread double-counting)
        if s.entry_type == "MARKET":
            fill_bar = s.bar_idx + 1
            slip = cost.market_slip_usd
            if s.side == "LONG":
                entry_fill = opens[fill_bar] + cost.spread_usd + slip
                sl_p = entry_fill - s.sl_dist
                tp_p = entry_fill + s.sl_dist * s.rr
            else:
                entry_fill = opens[fill_bar] - slip
                sl_p = entry_fill + s.sl_dist
                tp_p = entry_fill - s.sl_dist * s.rr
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
            if s.side == "LONG":
                entry_fill = s.entry_price + slip
                sl_p = entry_fill - s.sl_dist
                tp_p = entry_fill + s.sl_dist * s.rr
            else:
                entry_fill = s.entry_price - slip
                sl_p = entry_fill + s.sl_dist
                tp_p = entry_fill - s.sl_dist * s.rr
            cost_usd = cost.spread_usd + slip

        # Walk forward conservatively on exact exit side:
        # LONG exits on Bid (lows/highs/closes); SHORT exits on Ask (lows/highs/closes + spread).
        # On fill_bar check SL only (skip ambiguous same-bar TP).
        exit_bar = -1
        exit_reason = "TIME"
        end_hold = min(n - 1, fill_bar + s.max_hold_bars)
        exit_price = closes[end_hold] if s.side == "LONG" else (closes[end_hold] + cost.spread_usd)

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
                # Conservative tie-break: if both SL and TP hit same bar, count as SL
                exit_bar, exit_reason, exit_price = k, "SL", sl_p
                break
            if tp_hit:
                exit_bar, exit_reason, exit_price = k, "TP", tp_p
                break

        if exit_bar == -1:
            exit_bar = end_hold
            exit_reason = "TIME"
            exit_price = closes[exit_bar] if s.side == "LONG" else (closes[exit_bar] + cost.spread_usd)

        # net_usd already includes exact Bid/Ask spread + slip (never double-subtract cost_usd)
        net_usd = (exit_price - entry_fill) if s.side == "LONG" else (entry_fill - exit_price)
        gross_usd = net_usd + cost_usd
        net_idr = net_usd * idr_per_usd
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
                tp_price=round(tp_p, 3),
                sl_dist=s.sl_dist,
                exit_reason=exit_reason,
                gross_usd=round(gross_usd, 4),
                cost_usd=round(cost_usd, 4),
                net_usd=round(net_usd, 4),
                net_idr=round(net_idr, 2),
                tag=s.tag,
                in_kz=s.in_kz,
                block_idx=b_idx,
            )
        )
        busy_until_bar = exit_bar + (loss_cooldown_bars if net_usd < 0 else 0)

    metrics = compute_metrics(
        trades=trades,
        n_blocks=n_blocks,
        idr_per_usd=idr_per_usd,
        margin_idr=margin_idr,
        limit_attempts=limit_attempts,
        limit_fills=limit_fills,
        raw_signals=len(filtered),
    )
    return trades, metrics


def _pf_and_wr(pnls: list[float]) -> tuple[float, float, float]:
    if not pnls:
        return 0.0, 0.0, 0.0
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = (gp / gl) if gl > 0 else (99.9 if gp > 0 else 0.0)
    wr = len(wins) / len(pnls)
    return wr, pf, sum(pnls)


def monte_carlo_500k_idr(
    pnls_idr: list[float],
    margin_idr: float,
    n_runs: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """1,000-run bootstrap Monte Carlo on 500,000 IDR fixed-0.01-lot equity curve."""
    if len(pnls_idr) < 5:
        return {
            "p_dd_50pct": 0.0,
            "p_wipeout_margin": 0.0,
            "median_final_idr": INITIAL_EQUITY_IDR,
            "p05_final_idr": INITIAL_EQUITY_IDR,
            "median_max_dd_pct": 0.0,
        }
    rng = np.random.default_rng(seed)
    arr = np.asarray(pnls_idr, dtype=float)
    m = len(arr)
    dd_50 = 0
    wipe = 0
    finals = np.empty(n_runs, dtype=float)
    max_dds = np.empty(n_runs, dtype=float)

    for r in range(n_runs):
        sample = rng.choice(arr, size=m, replace=True)
        eq = INITIAL_EQUITY_IDR + np.cumsum(sample)
        eq_full = np.concatenate([[INITIAL_EQUITY_IDR], eq])
        peaks = np.maximum.accumulate(eq_full)
        dd_pct = np.where(peaks > 0, (peaks - eq_full) / peaks * 100.0, 100.0)
        mdd = float(np.max(dd_pct))
        max_dds[r] = mdd
        finals[r] = float(eq[-1])
        if mdd >= 50.0:
            dd_50 += 1
        if float(np.min(eq)) <= margin_idr:
            wipe += 1

    return {
        "p_dd_50pct": round(dd_50 / n_runs * 100.0, 1),
        "p_wipeout_margin": round(wipe / n_runs * 100.0, 1),
        "median_final_idr": round(float(np.median(finals)), 0),
        "p05_final_idr": round(float(np.percentile(finals, 5)), 0),
        "median_max_dd_pct": round(float(np.median(max_dds)), 1),
    }


def compute_metrics(
    trades: list[TradeRecord],
    n_blocks: int,
    idr_per_usd: float,
    margin_idr: float,
    limit_attempts: int,
    limit_fills: int,
    raw_signals: int,
) -> dict[str, Any]:
    pnls_usd = [t.net_usd for t in trades]
    pnls_idr = [t.net_idr for t in trades]
    wr, pf, net_usd = _pf_and_wr(pnls_usd)
    net_idr = sum(pnls_idr)
    fill_rate = (limit_fills / limit_attempts * 100.0) if limit_attempts > 0 else 100.0

    # Equity curve, max drawdown, max consecutive losses
    eq = INITIAL_EQUITY_IDR
    peak = INITIAL_EQUITY_IDR
    max_dd_idr = 0.0
    max_dd_pct = 0.0
    consec_loss = 0
    max_consec_loss = 0
    worst_sl_usd = 0.0
    for t in trades:
        eq += t.net_idr
        if eq > peak:
            peak = eq
        dd = peak - eq
        if dd > max_dd_idr:
            max_dd_idr = dd
        dd_p = (dd / peak * 100.0) if peak > 0 else 100.0
        if dd_p > max_dd_pct:
            max_dd_pct = dd_p
        if t.net_usd < 0:
            consec_loss += 1
            max_consec_loss = max(max_consec_loss, consec_loss)
        else:
            consec_loss = 0
        worst_sl_usd = max(worst_sl_usd, t.sl_dist)

    avg_sl_usd = (sum(t.sl_dist for t in trades) / len(trades)) if trades else 0.0
    worst_risk_pct = (worst_sl_usd * idr_per_usd / INITIAL_EQUITY_IDR * 100.0) if trades else 0.0
    rec_cap_2pct = (worst_sl_usd * idr_per_usd / 0.02) if trades else 0.0
    rec_cap_5pct = (worst_sl_usd * idr_per_usd / 0.05) if trades else 0.0
    exp_usd = (net_usd / len(trades)) if trades else 0.0

    blocks: list[dict[str, Any]] = []
    pos_blocks = 0
    for b in range(n_blocks):
        bp = [t.net_usd for t in trades if t.block_idx == b]
        b_wr, b_pf, b_net = _pf_and_wr(bp)
        if b_net > 0 and bp:
            pos_blocks += 1
        blocks.append(
            {
                "block": b + 1,
                "n": len(bp),
                "wr": round(b_wr * 100.0, 1),
                "pf": round(b_pf, 2),
                "net_usd": round(b_net, 2),
            }
        )

    mc = monte_carlo_500k_idr(pnls_idr, margin_idr=margin_idr)
    return {
        "n_raw_signals": raw_signals,
        "limit_attempts": limit_attempts,
        "limit_fills": limit_fills,
        "fill_rate_pct": round(fill_rate, 1),
        "n": len(trades),
        "wr_pct": round(wr * 100.0, 1),
        "pf": round(pf, 2),
        "exp_usd": round(exp_usd, 3),
        "net_usd": round(net_usd, 2),
        "net_idr": round(net_idr, 0),
        "final_idr": round(INITIAL_EQUITY_IDR + net_idr, 0),
        "max_dd_idr": round(max_dd_idr, 0),
        "max_dd_pct": round(max_dd_pct, 1),
        "max_consec_loss": max_consec_loss,
        "avg_sl_usd": round(avg_sl_usd, 2),
        "worst_sl_usd": round(worst_sl_usd, 2),
        "worst_risk_pct_500k": round(worst_risk_pct, 1),
        "rec_cap_2pct_idr": round(rec_cap_2pct, 0),
        "rec_cap_5pct_idr": round(rec_cap_5pct, 0),
        "pos_blocks": pos_blocks,
        "total_blocks": n_blocks,
        "blocks": blocks,
        "mc": mc,
    }


def print_row(label: str, m: dict[str, Any]) -> None:
    print(
        f"{label:<28} | n={m['n']:>4d} (fill {m['fill_rate_pct']:>4.0f}%) | "
        f"WR={m['wr_pct']:>4.1f}% | PF={m['pf']:>4.2f} | "
        f"Exp=${m['exp_usd']:>+6.2f} | Net=${m['net_usd']:>+7.2f} ({m['net_idr']:>+10,.0f} IDR) | "
        f"DD={m['max_dd_pct']:>5.1f}% | Blk={m['pos_blocks']}/{m['total_blocks']} | "
        f"MC_Wipe={m['mc']['p_wipeout_margin']:>4.1f}%"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline zero-lookahead precision scalping research suite.")
    parser.add_argument("--refresh", action="store_true", help="Re-fetch MT5 bars and CFTC COT data.")
    args = parser.parse_args()

    print("=== Fetching / Loading MT5 XAUUSDm & CFTC Disaggregated Gold (088691) ===")
    dfs, specs = fetch_or_load_mt5_data(refresh=args.refresh)
    cot_df = fetch_or_load_cftc_cot(refresh=args.refresh)
    idr_per_usd = float(specs["idr_per_1usd_001lot"])
    margin_idr = float(specs["margin_001lot_idr"])
    print(
        f"Account: {specs['account_server']} ({specs['account_currency']}) | "
        f"Symbol: {specs['symbol']} | Live Spread: ${specs['spread_usd']:.3f} | "
        f"0.01 lot Margin: {margin_idr:,.0f} IDR (HMR 1:200: {specs['margin_001lot_hmr_200_idr']:,.0f} IDR) | "
        f"$1.00/0.01 lot = {idr_per_usd:,.2f} IDR"
    )
    print(
        f"CFTC COT: {len(cot_df)} weekly reports ({cot_df['report_date'].iloc[0]} -> {cot_df['report_date'].iloc[-1]}) | "
        f"Latest MM net={cot_df['mm_net'].iloc[-1]:+,.0f} (z52={cot_df['mm_z52'].iloc[-1]:+.2f}, WoW={cot_df['mm_wow_delta'].iloc[-1]:+,.0f}) | "
        f"Report weekdays: {cot_df['report_weekday'].value_counts().to_dict()}"
    )

    h1_feat, m15_feat = build_htf_features(dfs["H1"], dfs["M15"])

    results: dict[str, Any] = {
        "specs": specs,
        "cot_summary": {
            "count": int(len(cot_df)),
            "start_date": str(cot_df["report_date"].iloc[0]),
            "end_date": str(cot_df["report_date"].iloc[-1]),
            "latest_mm_net": float(cot_df["mm_net"].iloc[-1]),
            "latest_mm_z52": float(cot_df["mm_z52"].iloc[-1]),
            "latest_mm_wow": float(cot_df["mm_wow_delta"].iloc[-1]),
            "latest_swap_net": float(cot_df["swap_net"].iloc[-1]),
            "weekday_counts": {str(k): int(v) for k, v in cot_df["report_weekday"].value_counts().to_dict().items()},
        },
        "timeframes": {},
    }

    for tf, n_blocks in (("M1", 3), ("M3", 4), ("M5", 4)):
        base_df = prepare_base_dataframe(dfs[tf], h1_feat, m15_feat, cot_df, tf)
        t0 = datetime.fromtimestamp(int(base_df["open_time"].iloc[0]), tz=timezone.utc).strftime("%Y-%m-%d")
        t1 = datetime.fromtimestamp(int(base_df["open_time"].iloc[-1]), tz=timezone.utc).strftime("%Y-%m-%d")
        print(f"\n{'=' * 130}")
        print(f"TIMEFRAME: {tf} | Bars: {len(base_df):,} ({t0} -> {t1}) | Blocks: {n_blocks}")
        print(f"{'=' * 130}")

        # Generate raw candidate signal sets (unfiltered by KZ/H1/COT except B's built-in session raid window)
        model_defs: list[tuple[str, list[SignalCandidate], bool]] = [
            ("A_SWEEP_MSS_IFVG_1.5R", generate_model_a_sweep_mss_ifvg(base_df, tf, rr=1.5), True),
            ("A_SWEEP_MSS_IFVG_2.0R", generate_model_a_sweep_mss_ifvg(base_df, tf, rr=2.0), True),
            ("B_RAID_LIMIT_1.5R", generate_model_b_session_raid(base_df, tf, entry_type="LIMIT", rr=1.5), False),
            ("B_RAID_LIMIT_2.0R", generate_model_b_session_raid(base_df, tf, entry_type="LIMIT", rr=2.0), False),
            ("B_RAID_MARKET_1.5R", generate_model_b_session_raid(base_df, tf, entry_type="MARKET", rr=1.5), False),
            ("C_SQUEEZE_BO_1.5R", generate_model_c_squeeze_bo_retest(base_df, tf, rr=1.5), True),
            ("C_SQUEEZE_BO_2.0R", generate_model_c_squeeze_bo_retest(base_df, tf, rr=2.0), True),
            ("D_L4_CTRL_MKT_1.5R", generate_model_d_l4_control(base_df, tf, rr=1.5), True),
        ]

        tf_res: dict[str, Any] = {"range": f"{t0} -> {t1}", "bars": int(len(base_df)), "n_blocks": n_blocks, "models": {}, "ablations": {}}

        for cost in COST_SCENARIOS:
            print(f"\n--- Cost Scenario: {cost.name} (spread=${cost.spread_usd:.2f}, lim_slip=${cost.limit_slip_usd:.2f}, mkt_slip=${cost.market_slip_usd:.2f}) ---")
            for m_name, sigs, apply_kz_default in model_defs:
                _, metrics = simulate_signals(
                    base_df,
                    sigs,
                    cost=cost,
                    idr_per_usd=idr_per_usd,
                    margin_idr=margin_idr,
                    n_blocks=n_blocks,
                    loss_cooldown_bars=3,
                    filter_kz=apply_kz_default,
                    filter_h1="NONE",
                    filter_cot="NONE",
                )
                # Override margin_idr accurately in mc recalculation note (already uses exact live 33060.97)
                tf_res["models"].setdefault(m_name, {})[cost.name] = metrics
                print_row(m_name, metrics)

        # Pick top 2 structural models (A/B/C) by Realistic PF (requiring n >= 15 if possible)
        struct_names = [m_name for m_name, _, _ in model_defs if not m_name.startswith("D_")]
        ranked = sorted(
            struct_names,
            key=lambda mn: (
                1 if tf_res["models"][mn]["Realistic"]["n"] >= 15 else 0,
                tf_res["models"][mn]["Realistic"]["pf"],
                tf_res["models"][mn]["Realistic"]["net_usd"],
            ),
            reverse=True,
        )[:2]

        # Run full Ablation on top 2 structural models under Realistic cost scenario
        realistic = next(c for c in COST_SCENARIOS if c.name == "Realistic")
        sig_map = {m_name: sigs for m_name, sigs, _ in model_defs}
        print(f"\n--- Ablation Matrix (Realistic Cost) on Top 2 Structural Models for {tf}: {ranked} ---")
        for m_name in ranked:
            sigs = sig_map[m_name]
            ab_res: dict[str, Any] = {}
            print(f"\n  [Ablation: {m_name}]")
            combos = [
                ("1_Raw_NoKZ", False, "NONE", "NONE"),
                ("2_Plus_KZ", True, "NONE", "NONE"),
                ("3_KZ_H1Trend", True, "TREND", "NONE"),
                ("4_KZ_H1PD", True, "PD", "NONE"),
                ("5_KZ_COT_Flow", True, "NONE", "FLOW"),
                ("6_KZ_COT_CrowdVeto", True, "NONE", "CROWD_VETO"),
                ("7_KZ_H1PD_COT_CrowdVeto", True, "PD", "CROWD_VETO"),
                ("8_KZ_H1Trend_COT_Flow", True, "TREND", "FLOW"),
            ]
            for c_label, f_kz, f_h1, f_cot in combos:
                _, metrics = simulate_signals(
                    base_df,
                    sigs,
                    cost=realistic,
                    idr_per_usd=idr_per_usd,
                    margin_idr=margin_idr,
                    n_blocks=n_blocks,
                    loss_cooldown_bars=3,
                    filter_kz=f_kz,
                    filter_h1=f_h1,  # type: ignore[arg-type]
                    filter_cot=f_cot,  # type: ignore[arg-type]
                )
                ab_res[c_label] = metrics
                print_row(f"  {c_label}", metrics)
            tf_res["ablations"][m_name] = ab_res

        # Print block stability for all models under Realistic cost
        print(f"\n--- Chronological Block Breakdown ({tf}, Realistic Cost) ---")
        for m_name, _, _ in model_defs:
            m = tf_res["models"][m_name]["Realistic"]
            b_str = " | ".join(
                f"B{b['block']}: n={b['n']} WR={b['wr']}% PF={b['pf']} ${b['net_usd']:+.1f}"
                for b in m["blocks"]
            )
            print(f"  {m_name:<24} -> {b_str}")

        results["timeframes"][tf] = tf_res

    out_path = RESEARCH_DIR / "scalping_research_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full structured results to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
