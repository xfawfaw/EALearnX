"""Deterministic Smart Money Concepts (SMC) analyzer for XAUUSD."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

import pandas as pd

from .schemas import (
    AnchoredSetup,
    Bias,
    FvgZone,
    MacroContext,
    MarketContext,
    OhlcvBar,
    OrderBlockZone,
    SmcSnapshot,
    TimeframeStructure,
)


@dataclass
class SwingPoint:
    """Detected local swing high or swing low."""

    index: int
    price: float
    kind: str  # "HIGH" or "LOW"


def find_swings(bars: list[OhlcvBar], lookback: int = 2) -> list[SwingPoint]:
    """Identify fractal swing highs and lows without future lookahead bias."""
    n = len(bars)
    if n < (2 * lookback + 1):
        return []

    swings: list[SwingPoint] = []
    for i in range(lookback, n - lookback):
        hi = bars[i].h
        lo = bars[i].l
        is_high = all(hi >= bars[j].h for j in range(i - lookback, i)) and all(
            hi > bars[j].h for j in range(i + 1, i + lookback + 1)
        )
        is_low = all(lo <= bars[j].l for j in range(i - lookback, i)) and all(
            lo < bars[j].l for j in range(i + 1, i + lookback + 1)
        )
        if is_high:
            swings.append(SwingPoint(index=i, price=hi, kind="HIGH"))
        if is_low:
            swings.append(SwingPoint(index=i, price=lo, kind="LOW"))

    swings.sort(key=lambda s: s.index)
    return swings


def analyze_timeframe_structure(
    bars: list[OhlcvBar],
    timeframe: str,
    lookback: int = 2,
) -> TimeframeStructure:
    """Compute BOS/CHoCH trend, dealing range, and premium/discount ratio."""
    if not bars:
        return TimeframeStructure(
            timeframe=timeframe,
            trend="RANGING",
            last_event="NONE",
            swing_high=0.0,
            swing_low=0.0,
            premium_discount_ratio=0.5,
        )

    swings = find_swings(bars, lookback=lookback)
    highs = [s for s in swings if s.kind == "HIGH"]
    lows = [s for s in swings if s.kind == "LOW"]

    swing_high = highs[-1].price if highs else max(b.h for b in bars[-20:])
    swing_low = lows[-1].price if lows else min(b.l for b in bars[-20:])
    # Ensure range encapsulates recent price meaningfully
    range_high = max(swing_high, max(b.h for b in bars[-12:]))
    range_low = min(swing_low, min(b.l for b in bars[-12:]))

    current_close = bars[-1].c
    span = range_high - range_low
    pd_ratio = (current_close - range_low) / span if span > 0 else 0.5
    pd_ratio = round(max(0.0, min(1.0, pd_ratio)), 3)

    trend: str = "RANGING"
    last_event = "NONE"

    if highs or lows:
        prev_trend = "RANGING"
        if len(highs) >= 2 and len(lows) >= 2:
            if highs[-1].price > highs[-2].price and lows[-1].price > lows[-2].price:
                prev_trend = "BULLISH"
            elif highs[-1].price < highs[-2].price and lows[-1].price < lows[-2].price:
                prev_trend = "BEARISH"

        broke_up = bool(highs) and any(
            bars[k].c > highs[-1].price for k in range(highs[-1].index + 1, len(bars))
        )
        broke_down = bool(lows) and any(
            bars[k].c < lows[-1].price for k in range(lows[-1].index + 1, len(bars))
        )

        if broke_up and not broke_down:
            last_event = "CHOCH_UP" if prev_trend == "BEARISH" else "BOS_UP"
            trend = "BULLISH"
        elif broke_down and not broke_up:
            last_event = "CHOCH_DOWN" if prev_trend == "BULLISH" else "BOS_DOWN"
            trend = "BEARISH"
        else:
            trend = prev_trend

    return TimeframeStructure(
        timeframe=timeframe,
        trend=trend,  # type: ignore[arg-type]
        last_event=last_event,
        swing_high=round(range_high, 2),
        swing_low=round(range_low, 2),
        premium_discount_ratio=pd_ratio,
    )


def find_unmitigated_fvgs(
    bars: list[OhlcvBar],
    timeframe: str,
    current_price: float,
    min_gap_usd: float = 0.50,
) -> tuple[list[FvgZone], list[FvgZone]]:
    """Detect unmitigated 3-candle Fair Value Gaps (FVG)."""
    bullish: list[FvgZone] = []
    bearish: list[FvgZone] = []
    n = len(bars)
    if n < 4:
        return bullish, bearish

    for i in range(2, n - 1):
        c0, c2 = bars[i - 2], bars[i]
        # Bullish FVG: candle[i-2].high < candle[i].low
        if c2.l - c0.h >= min_gap_usd:
            gap_low, gap_high = round(c0.h, 2), round(c2.l, 2)
            # Check if later candles fully mitigated the gap (touched below gap_low)
            mitigated = any(bars[k].l <= gap_low for k in range(i + 1, n))
            if not mitigated and gap_high <= current_price + 1.0:
                bullish.append(
                    FvgZone(
                        direction="BULLISH",
                        low=gap_low,
                        high=gap_high,
                        mid=round((gap_low + gap_high) / 2.0, 2),
                        timeframe=timeframe,
                    )
                )

        # Bearish FVG: candle[i-2].low > candle[i].high
        if c0.l - c2.h >= min_gap_usd:
            gap_low, gap_high = round(c2.h, 2), round(c0.l, 2)
            mitigated = any(bars[k].h >= gap_high for k in range(i + 1, n))
            if not mitigated and gap_low >= current_price - 1.0:
                bearish.append(
                    FvgZone(
                        direction="BEARISH",
                        low=gap_low,
                        high=gap_high,
                        mid=round((gap_low + gap_high) / 2.0, 2),
                        timeframe=timeframe,
                    )
                )

    # Sort closest to current price first
    bullish.sort(key=lambda z: abs(current_price - z.high))
    bearish.sort(key=lambda z: abs(z.low - current_price))
    return bullish[:4], bearish[:4]


def find_order_blocks(
    bars: list[OhlcvBar],
    timeframe: str,
    current_price: float,
    atr: float,
) -> tuple[list[OrderBlockZone], list[OrderBlockZone]]:
    """Detect unmitigated Bullish & Bearish Order Blocks preceding impulsive displacement."""
    bull_obs: list[OrderBlockZone] = []
    bear_obs: list[OrderBlockZone] = []
    n = len(bars)
    if n < 5:
        return bull_obs, bear_obs

    min_impulse = max(1.0, atr * 0.45)

    for i in range(1, n - 2):
        ob_bar = bars[i]
        imp1 = bars[i + 1]
        imp2 = bars[i + 2]

        # Bullish OB: bearish candle followed by strong bullish displacement closing above OB high
        if ob_bar.c < ob_bar.o:
            move_up = max(imp1.c, imp2.c) - ob_bar.h
            if move_up >= min_impulse and imp1.c > imp1.o:
                mitigated = any(bars[k].c < ob_bar.l for k in range(i + 2, n))
                if not mitigated and ob_bar.h < current_price:
                    bull_obs.append(
                        OrderBlockZone(
                            direction="BULLISH",
                            low=round(ob_bar.l, 2),
                            high=round(ob_bar.h, 2),
                            entry_optimal=round((ob_bar.h + ob_bar.l) * 0.5 + (ob_bar.h - ob_bar.l) * 0.25, 2),
                            timeframe=timeframe,
                        )
                    )

        # Bearish OB: bullish candle followed by strong bearish displacement closing below OB low
        if ob_bar.c > ob_bar.o:
            move_down = ob_bar.l - min(imp1.c, imp2.c)
            if move_down >= min_impulse and imp1.c < imp1.o:
                mitigated = any(bars[k].c > ob_bar.h for k in range(i + 2, n))
                if not mitigated and ob_bar.l > current_price:
                    bear_obs.append(
                        OrderBlockZone(
                            direction="BEARISH",
                            low=round(ob_bar.l, 2),
                            high=round(ob_bar.h, 2),
                            entry_optimal=round((ob_bar.h + ob_bar.l) * 0.5 - (ob_bar.h - ob_bar.l) * 0.25, 2),
                            timeframe=timeframe,
                        )
                    )

    bull_obs.sort(key=lambda z: abs(current_price - z.high))
    bear_obs.sort(key=lambda z: abs(z.low - current_price))
    return bull_obs[:4], bear_obs[:4]


def find_liquidity_pools(bars: list[OhlcvBar], current_price: float) -> tuple[list[float], list[float]]:
    """Return Buy-Side Liquidity (above price) and Sell-Side Liquidity (below price)."""
    swings = find_swings(bars, lookback=2)
    bsl = sorted({round(s.price, 2) for s in swings if s.kind == "HIGH" and s.price > current_price})
    ssl = sorted(
        {round(s.price, 2) for s in swings if s.kind == "LOW" and s.price < current_price},
        reverse=True,
    )
    return bsl[:4], ssl[:4]


def _build_anchored_limit(
    direction: str,
    current_price: float,
    atr: float,
    obs: list[OrderBlockZone],
    fvgs: list[FvgZone],
    targets: list[float],
    min_rr: float = 1.8,
) -> AnchoredSetup | None:
    """Compute a concrete BUY_LIMIT or SELL_LIMIT candidate anchored to nearest OB/FVG."""
    buffer_sl = max(1.5, round(atr * 0.35, 2))
    atr_sl_floor = max(4.0, round(atr * 0.8, 2))

    if direction == "BUY_LIMIT":
        entry = None
        sl = None
        label = ""
        if obs:
            z = obs[0]
            entry = min(z.entry_optimal, round(current_price - 0.5, 2))
            sl = round(min(z.low - buffer_sl, entry - atr_sl_floor), 2)
            label = f"{z.timeframe} Bullish OB [{z.low:.2f}-{z.high:.2f}]"
        elif fvgs:
            z = fvgs[0]
            entry = min(z.mid, round(current_price - 0.5, 2))
            sl = round(min(z.low - buffer_sl, entry - atr_sl_floor), 2)
            label = f"{z.timeframe} Bullish FVG [{z.low:.2f}-{z.high:.2f}]"
        if entry is None or sl is None or entry >= current_price:
            return None
        risk = entry - sl
        if risk <= 0:
            return None
        min_tp = round(entry + risk * min_rr, 2)
        tp = next((t for t in targets if t >= min_tp), min_tp)
        return AnchoredSetup(
            direction="BUY_LIMIT",
            entry=round(entry, 2),
            sl=sl,
            tp=round(tp, 2),
            rr=round((tp - entry) / risk, 2),
            zone_label=label,
        )

    # SELL_LIMIT
    entry = None
    sl = None
    label = ""
    if obs:
        z = obs[0]
        entry = max(z.entry_optimal, round(current_price + 0.5, 2))
        sl = round(max(z.high + buffer_sl, entry + atr_sl_floor), 2)
        label = f"{z.timeframe} Bearish OB [{z.low:.2f}-{z.high:.2f}]"
    elif fvgs:
        z = fvgs[0]
        entry = max(z.mid, round(current_price + 0.5, 2))
        sl = round(max(z.high + buffer_sl, entry + atr_sl_floor), 2)
        label = f"{z.timeframe} Bearish FVG [{z.low:.2f}-{z.high:.2f}]"
    if entry is None or sl is None or entry <= current_price:
        return None
    risk = sl - entry
    if risk <= 0:
        return None
    min_tp = round(entry - risk * min_rr, 2)
    tp = next((t for t in targets if t <= min_tp), min_tp)
    return AnchoredSetup(
        direction="SELL_LIMIT",
        entry=round(entry, 2),
        sl=sl,
        tp=round(tp, 2),
        rr=round((entry - tp) / risk, 2),
        zone_label=label,
    )


def compute_macro_context(
    h4_bars: list[OhlcvBar],
    d1_bars: list[OhlcvBar] | None,
    current_price: float,
) -> MacroContext:
    """Compute deterministic D1/H4 macro bias, Fib OTE (0.618-0.786), and H4 sweep state."""
    if not h4_bars:
        return MacroContext()

    h4_win = h4_bars[-80:]
    h4 = analyze_timeframe_structure(h4_win, "H4")
    h4_span = h4.swing_high - h4.swing_low
    h4_pd = (
        round(max(0.0, min(1.0, (current_price - h4.swing_low) / h4_span)), 3)
        if h4_span > 0.0
        else h4.premium_discount_ratio
    )

    has_d1 = bool(d1_bars and len(d1_bars) >= 10)
    d1_trend: Literal["BULLISH", "BEARISH", "RANGING"] = "RANGING"
    d1_ema_bias: Literal["BULLISH", "BEARISH", "RANGING"] = "RANGING"
    d1_pd = 0.5
    if has_d1 and d1_bars is not None:
        d1_win = d1_bars[-60:]
        d1 = analyze_timeframe_structure(d1_win, "D1")
        d1_trend = d1.trend
        d1_span = d1.swing_high - d1.swing_low
        d1_pd = (
            round(max(0.0, min(1.0, (current_price - d1.swing_low) / d1_span)), 3)
            if d1_span > 0.0
            else d1.premium_discount_ratio
        )
        closes = pd.Series([b.c for b in d1_win], dtype=float)
        ema21 = float(closes.ewm(span=21, adjust=False).mean().iloc[-1])
        ema50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
        last_c = d1_win[-1].c
        if ema21 > ema50 and last_c > ema21:
            d1_ema_bias = "BULLISH"
        elif ema21 < ema50 and last_c < ema21:
            d1_ema_bias = "BEARISH"

    if has_d1:
        if d1_trend == "BULLISH" and h4.trend in {"BULLISH", "RANGING"}:
            macro_bias: Bias = "BULLISH"
        elif d1_trend == "BEARISH" and h4.trend in {"BEARISH", "RANGING"}:
            macro_bias = "BEARISH"
        elif d1_trend == "RANGING" and h4.trend in {"BULLISH", "BEARISH"}:
            macro_bias = h4.trend  # type: ignore[assignment]
        else:
            macro_bias = "NEUTRAL"
    else:
        macro_bias = h4.trend if h4.trend in {"BULLISH", "BEARISH"} else "NEUTRAL"  # type: ignore[assignment]

    h4_ote_side: Literal["BUY_OTE", "SELL_OTE", "MID_RANGE"] = (
        "BUY_OTE" if h4_pd <= 0.382 else ("SELL_OTE" if h4_pd >= 0.618 else "MID_RANGE")
    )
    h4_ote_low = 0.0
    h4_ote_high = 0.0
    if h4_span > 0.0:
        if macro_bias == "BEARISH" or (macro_bias == "NEUTRAL" and h4_ote_side == "SELL_OTE"):
            h4_ote_low = round(h4.swing_low + 0.618 * h4_span, 2)
            h4_ote_high = round(h4.swing_low + 0.786 * h4_span, 2)
        else:
            h4_ote_low = round(h4.swing_low + 0.214 * h4_span, 2)
            h4_ote_high = round(h4.swing_low + 0.382 * h4_span, 2)

    h4_recent = h4_bars[-24:]
    h4_second_bottom = h4.last_event == "CHOCH_UP"
    h4_second_top = h4.last_event == "CHOCH_DOWN"
    if len(h4_recent) >= 6:
        prior = h4_recent[:-3]
        prev_lo = min(b.l for b in prior)
        prev_hi = max(b.h for b in prior)
        if any(b.l < prev_lo and b.c > prev_lo for b in h4_recent[-3:]):
            h4_second_bottom = True
        if any(b.h > prev_hi and b.c < prev_hi for b in h4_recent[-3:]):
            h4_second_top = True

    return MacroContext(
        d1_trend=d1_trend,
        d1_ema_bias=d1_ema_bias,
        d1_pd=d1_pd,
        h4_trend=h4.trend,
        h4_pd=h4_pd,
        macro_bias=macro_bias,
        h4_ote_side=h4_ote_side,
        h4_ote_low=h4_ote_low,
        h4_ote_high=h4_ote_high,
        h4_second_bottom=h4_second_bottom,
        h4_second_top=h4_second_top,
    )


def build_smc_snapshot(
    market: MarketContext,
    d1_bars: list[OhlcvBar] | None = None,
) -> SmcSnapshot:
    """Build full multi-timeframe deterministic SMC snapshot from Exness bars."""
    mid_price = round((market.bid + market.ask) / 2.0, 2)
    atr = market.atr_h1_14 if market.atr_h1_14 > 0 else 8.0

    h4 = analyze_timeframe_structure(market.h4_bars, "H4")
    h1 = analyze_timeframe_structure(market.h1_bars, "H1")
    m15 = analyze_timeframe_structure(market.m15_bars, "M15")
    d1 = analyze_timeframe_structure(d1_bars[-60:], "D1") if (d1_bars and len(d1_bars) >= 10) else None
    macro = compute_macro_context(market.h4_bars, d1_bars, mid_price) if market.h4_bars else None

    if h4.trend == "BULLISH" and h1.trend in {"BULLISH", "RANGING"}:
        htf_bias: Bias = "BULLISH"
    elif h4.trend == "BEARISH" and h1.trend in {"BEARISH", "RANGING"}:
        htf_bias = "BEARISH"
    elif h4.trend == "RANGING" and h1.trend in {"BULLISH", "BEARISH"}:
        htf_bias = h1.trend  # type: ignore[assignment]
    else:
        htf_bias = "NEUTRAL"

    h1_bull_fvg, h1_bear_fvg = find_unmitigated_fvgs(market.h1_bars, "H1", mid_price)
    m15_bull_fvg, m15_bear_fvg = find_unmitigated_fvgs(market.m15_bars, "M15", mid_price)

    h1_bull_ob, h1_bear_ob = find_order_blocks(market.h1_bars, "H1", mid_price, atr)
    m15_bull_ob, m15_bear_ob = find_order_blocks(market.m15_bars, "M15", mid_price, atr * 0.6)

    bull_obs = sorted(h1_bull_ob + m15_bull_ob, key=lambda z: abs(mid_price - z.high))[:5]
    bear_obs = sorted(h1_bear_ob + m15_bear_ob, key=lambda z: abs(z.low - mid_price))[:5]
    bull_fvgs = sorted(h1_bull_fvg + m15_bull_fvg, key=lambda z: abs(mid_price - z.high))[:5]
    bear_fvgs = sorted(h1_bear_fvg + m15_bear_fvg, key=lambda z: abs(z.low - mid_price))[:5]

    bsl_h1, ssl_h1 = find_liquidity_pools(market.h1_bars, mid_price)
    bsl_h4, ssl_h4 = find_liquidity_pools(market.h4_bars, mid_price)
    bsl = sorted(set(bsl_h1 + bsl_h4))[:5]
    ssl = sorted(set(ssl_h1 + ssl_h4), reverse=True)[:5]

    buy_limit = _build_anchored_limit("BUY_LIMIT", mid_price, atr, bull_obs, bull_fvgs, bsl)
    sell_limit = _build_anchored_limit("SELL_LIMIT", mid_price, atr, bear_obs, bear_fvgs, ssl)

    return SmcSnapshot(
        symbol=market.symbol,
        current_price=mid_price,
        atr_h1_14=round(atr, 2),
        h4=h4,
        h1=h1,
        m15=m15,
        d1=d1,
        macro=macro,
        htf_aligned_bias=htf_bias,
        bullish_obs=bull_obs,
        bearish_obs=bear_obs,
        bullish_fvgs=bull_fvgs,
        bearish_fvgs=bear_fvgs,
        bsl_levels=bsl,
        ssl_levels=ssl,
        anchored_buy_limit=buy_limit,
        anchored_sell_limit=sell_limit,
    )


def format_smc_summary(smc: SmcSnapshot) -> str:
    """Format deterministic SMC levels concisely for LLM context & Telegram /smc."""
    lines = [
        f"SMC ({smc.symbol}) @ {smc.current_price:.2f} | H1 ATR=${smc.atr_h1_14:.2f} | HTF Bias={smc.htf_aligned_bias}",
    ]
    if smc.macro is not None:
        m = smc.macro
        d1_part = f"D1={m.d1_trend}(EMA={m.d1_ema_bias}, P/D={m.d1_pd:.2f}) | " if smc.d1 is not None else ""
        ote_band = f"[{m.h4_ote_low:.2f}-{m.h4_ote_high:.2f}]" if m.h4_ote_high > 0.0 else ""
        sweeps: list[str] = []
        if m.h4_second_bottom:
            sweeps.append("2ndBtm")
        if m.h4_second_top:
            sweeps.append("2ndTop")
        sw_part = f" | Sweep={','.join(sweeps)}" if sweeps else ""
        lines.append(
            f"  Macro={m.macro_bias} | {d1_part}H4 OTE={m.h4_ote_side}{ote_band}{sw_part}"
        )
    lines.extend([
        f"  H4: {smc.h4.trend} ({smc.h4.last_event}) | Range [{smc.h4.swing_low:.2f}-{smc.h4.swing_high:.2f}] | P/D={smc.h4.premium_discount_ratio:.2f}",
        f"  H1: {smc.h1.trend} ({smc.h1.last_event}) | Range [{smc.h1.swing_low:.2f}-{smc.h1.swing_high:.2f}] | P/D={smc.h1.premium_discount_ratio:.2f}",
        f"  M15: {smc.m15.trend} ({smc.m15.last_event}) | P/D={smc.m15.premium_discount_ratio:.2f}",
        f"  Bullish OBs: {', '.join(f'{z.timeframe}[{z.low:.2f}-{z.high:.2f}]' for z in smc.bullish_obs[:3]) or 'None'}",
        f"  Bearish OBs: {', '.join(f'{z.timeframe}[{z.low:.2f}-{z.high:.2f}]' for z in smc.bearish_obs[:3]) or 'None'}",
        f"  Bullish FVGs: {', '.join(f'{z.timeframe}[{z.low:.2f}-{z.high:.2f}]' for z in smc.bullish_fvgs[:3]) or 'None'}",
        f"  Bearish FVGs: {', '.join(f'{z.timeframe}[{z.low:.2f}-{z.high:.2f}]' for z in smc.bearish_fvgs[:3]) or 'None'}",
        f"  Liquidity BSL: {', '.join(f'{x:.2f}' for x in smc.bsl_levels[:3]) or 'None'} | SSL: {', '.join(f'{x:.2f}' for x in smc.ssl_levels[:3]) or 'None'}",
    ])
    if smc.anchored_buy_limit:
        a = smc.anchored_buy_limit
        lines.append(
            f"  Anchored BUY_LIMIT: {a.entry:.2f} | SL={a.sl:.2f} | TP={a.tp:.2f} (R:R 1:{a.rr:.2f}, {a.zone_label})"
        )
    if smc.anchored_sell_limit:
        a = smc.anchored_sell_limit
        lines.append(
            f"  Anchored SELL_LIMIT: {a.entry:.2f} | SL={a.sl:.2f} | TP={a.tp:.2f} (R:R 1:{a.rr:.2f}, {a.zone_label})"
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class SmcMlGateResult:
    """Result of evaluating V3 Institutional SMC/ICT gate for an ML candidate signal."""

    allowed: bool
    path: str
    reason: str
    h1_trend: str
    h1_pd: float
    m15_trend: str
    m15_pd: float
    factors: tuple[str, ...] = ()
    confluence_score: float = 0.0


def df_to_ohlcv_bars(df: pd.DataFrame) -> list[OhlcvBar]:
    """Convert a closed-bar OHLCV DataFrame (t, o, h, l, c, v) into OhlcvBar models."""
    if df is None or df.empty:
        return []
    return [
        OhlcvBar(
            t=int(r.t),
            o=float(r.o),
            h=float(r.h),
            l=float(r.l),
            c=float(r.c),
            v=int(round(float(r.v))),
        )
        for r in df.itertuples(index=False)
    ]


def _wilder_atr_14(bars: list[OhlcvBar]) -> float:
    """Compute Wilder EWM ATR(14) on closed OhlcvBar candles (matching ml_features.atr_14)."""
    if len(bars) < 2:
        return max(bars[-1].h - bars[-1].l, 0.5) if bars else 1.0
    trs: list[float] = [bars[0].h - bars[0].l]
    for i in range(1, len(bars)):
        prev_c = bars[i - 1].c
        b = bars[i]
        trs.append(max(b.h - b.l, abs(b.h - prev_c), abs(b.l - prev_c)))
    atr = float(pd.Series(trs, dtype=float).ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
    return max(atr, 0.5)


def _find_volumetric_obs_and_breakers(
    bars: list[OhlcvBar],
    timeframe: str,
    current_price: float,
    atr: float,
    min_rvol: float = 1.10,
) -> tuple[list[OrderBlockZone], list[OrderBlockZone], list[OrderBlockZone], list[OrderBlockZone]]:
    """Detect volume/displacement-validated OBs and polarity-flipped Breaker Blocks."""
    bull_obs: list[OrderBlockZone] = []
    bear_obs: list[OrderBlockZone] = []
    bull_breakers: list[OrderBlockZone] = []
    bear_breakers: list[OrderBlockZone] = []
    n = len(bars)
    if n < 5:
        return bull_obs, bear_obs, bull_breakers, bear_breakers

    min_impulse = max(1.0, atr * 0.65)
    vols = [float(b.v) for b in bars]
    avg_vol = (sum(vols) / len(vols)) if vols else 0.0
    check_vol = avg_vol > 0.0 and (max(vols) > min(vols))

    for i in range(1, n - 2):
        ob_bar = bars[i]
        imp1 = bars[i + 1]
        imp2 = bars[i + 2]
        if check_vol and float(imp1.v) < min_rvol * avg_vol:
            continue

        # Bullish OB -> Bearish Breaker on mitigation
        if ob_bar.c < ob_bar.o:
            move_up = max(imp1.c, imp2.c) - ob_bar.h
            if move_up >= min_impulse and imp1.c > imp1.o:
                mitigated = any(bars[k].c < ob_bar.l for k in range(i + 2, n))
                if not mitigated and ob_bar.h < current_price:
                    bull_obs.append(
                        OrderBlockZone(
                            direction="BULLISH",
                            low=round(ob_bar.l, 2),
                            high=round(ob_bar.h, 2),
                            entry_optimal=round((ob_bar.h + ob_bar.l) * 0.5 + (ob_bar.h - ob_bar.l) * 0.25, 2),
                            timeframe=timeframe,
                        )
                    )
                elif mitigated and ob_bar.l > current_price:
                    bear_breakers.append(
                        OrderBlockZone(
                            direction="BEARISH",
                            low=round(ob_bar.l, 2),
                            high=round(ob_bar.h, 2),
                            entry_optimal=round((ob_bar.h + ob_bar.l) * 0.5 - (ob_bar.h - ob_bar.l) * 0.25, 2),
                            timeframe=timeframe,
                        )
                    )

        # Bearish OB -> Bullish Breaker on mitigation
        if ob_bar.c > ob_bar.o:
            move_down = ob_bar.l - min(imp1.c, imp2.c)
            if move_down >= min_impulse and imp1.c < imp1.o:
                mitigated = any(bars[k].c > ob_bar.h for k in range(i + 2, n))
                if not mitigated and ob_bar.l > current_price:
                    bear_obs.append(
                        OrderBlockZone(
                            direction="BEARISH",
                            low=round(ob_bar.l, 2),
                            high=round(ob_bar.h, 2),
                            entry_optimal=round((ob_bar.h + ob_bar.l) * 0.5 - (ob_bar.h - ob_bar.l) * 0.25, 2),
                            timeframe=timeframe,
                        )
                    )
                elif mitigated and ob_bar.h < current_price:
                    bull_breakers.append(
                        OrderBlockZone(
                            direction="BULLISH",
                            low=round(ob_bar.l, 2),
                            high=round(ob_bar.h, 2),
                            entry_optimal=round((ob_bar.h + ob_bar.l) * 0.5 + (ob_bar.h - ob_bar.l) * 0.25, 2),
                            timeframe=timeframe,
                        )
                    )

    bull_obs.sort(key=lambda z: abs(current_price - z.high))
    bear_obs.sort(key=lambda z: abs(z.low - current_price))
    bull_breakers.sort(key=lambda z: abs(current_price - z.high))
    bear_breakers.sort(key=lambda z: abs(z.low - current_price))
    return bull_obs[:4], bear_obs[:4], bull_breakers[:4], bear_breakers[:4]


def _compute_key_levels(
    bars: list[OhlcvBar],
    ref_ts: int,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute causal PDH/PDL and current-day Asian High/Low (00:00-07:00 UTC) from closed bars."""
    if not bars or ref_ts <= 0:
        return None, None, None, None
    cur_date = datetime.fromtimestamp(ref_ts, tz=timezone.utc).date()
    prev_dates = [
        datetime.fromtimestamp(b.t, tz=timezone.utc).date()
        for b in bars
        if datetime.fromtimestamp(b.t, tz=timezone.utc).date() < cur_date
    ]
    pdh: float | None = None
    pdl: float | None = None
    if prev_dates:
        prev_day = max(prev_dates)
        prev_bars = [b for b in bars if datetime.fromtimestamp(b.t, tz=timezone.utc).date() == prev_day]
        if prev_bars:
            pdh = max(b.h for b in prev_bars)
            pdl = min(b.l for b in prev_bars)

    asia_bars = [
        b
        for b in bars
        if datetime.fromtimestamp(b.t, tz=timezone.utc).date() == cur_date
        and datetime.fromtimestamp(b.t, tz=timezone.utc).hour < 7
    ]
    asia_h = max(b.h for b in asia_bars) if asia_bars else None
    asia_l = min(b.l for b in asia_bars) if asia_bars else None
    return pdh, pdl, asia_h, asia_l


def evaluate_smc_ml_gate(
    side: Literal["LONG", "SHORT"],
    m15_df: pd.DataFrame,
    h1_df: pd.DataFrame | None,
    prob: float,
    opp_prob: float,
    atr_m15: float | None = None,
    check_headwind: bool = True,
    headwind_atr_mult: float = 0.50,
) -> SmcMlGateResult:
    """Evaluate V3 Institutional SMC/ICT gate (with-trend zone or high-confluence counter-trend).

    With-Trend path:
      H1 or M15 structure aligned + not chasing P/D (LONG <= 0.65, SHORT >= 0.35)
      + within 0.75x M15 ATR of an unmitigated VolOB/Breaker/FVG or recent sweep/CHoCH (or London 07-12 UTC KeyRaid)
      + no opposing OB/FVG headwind within 0.50x M15 ATR ahead.

    Counter-Trend Reversal path:
      Extreme P/D (LONG <= 0.30 H1 or <= 0.25 M15; SHORT >= 0.70 H1 or >= 0.75 M15)
      + local M15 sweep/CHoCH (KeyRaid excluded) + ML conviction margin >= 0.02 over opposite side.
    """
    m15_bars = df_to_ohlcv_bars(m15_df)
    if len(m15_bars) < 20:
        return SmcMlGateResult(
            allowed=False,
            path="insufficient_bars",
            reason="SMC Veto: insufficient M15 bars (<20)",
            h1_trend="RANGING",
            h1_pd=0.5,
            m15_trend="RANGING",
            m15_pd=0.5,
        )

    m15_win = m15_bars[-80:]
    h1_bars = df_to_ohlcv_bars(h1_df) if h1_df is not None else []
    h1_win = h1_bars[-80:] if len(h1_bars) >= 10 else m15_win

    atr = max(float(atr_m15), 0.5) if (atr_m15 is not None and atr_m15 > 0.0) else _wilder_atr_14(m15_win)
    px = m15_win[-1].c

    s_m15 = analyze_timeframe_structure(m15_win, "M15")
    s_h1 = analyze_timeframe_structure(h1_win, "H1") if len(h1_bars) >= 10 else s_m15

    bull_obs, bear_obs, bull_breakers, bear_breakers = _find_volumetric_obs_and_breakers(
        m15_win[-50:], "M15", px, atr
    )
    bull_fvgs, bear_fvgs = find_unmitigated_fvgs(
        m15_win[-50:], "M15", px, min_gap_usd=max(0.5, atr * 0.15)
    )
    pdh, pdl, asia_h, asia_l = _compute_key_levels(
        h1_win if len(h1_bars) >= 10 else m15_win, m15_win[-1].t
    )
    ref_hr = datetime.fromtimestamp(m15_win[-1].t, tz=timezone.utc).hour
    in_london_judas = 7 <= ref_hr < 12
    long_key_raid = in_london_judas and any(
        (pdl is not None and b.l <= pdl + 0.15 * atr and b.c > pdl)
        or (asia_l is not None and b.l < asia_l and b.c > asia_l)
        for b in m15_win[-2:]
    )
    short_key_raid = in_london_judas and any(
        (pdh is not None and b.h >= pdh - 0.15 * atr and b.c < pdh)
        or (asia_h is not None and b.h > asia_h and b.c < asia_h)
        for b in m15_win[-2:]
    )

    prev_hi = max(b.h for b in m15_win[-23:-3]) if len(m15_win) >= 24 else m15_win[-1].h
    prev_lo = min(b.l for b in m15_win[-23:-3]) if len(m15_win) >= 24 else m15_win[-1].l
    recent_bsl_sweep = any(b.h > prev_hi and b.c < prev_hi for b in m15_win[-3:])
    recent_ssl_sweep = any(b.l < prev_lo and b.c > prev_lo for b in m15_win[-3:])

    near_dist = 0.75 * atr
    h1_span = s_h1.swing_high - s_h1.swing_low
    h1_pd = (
        round(max(0.0, min(1.0, (px - s_h1.swing_low) / h1_span)), 3)
        if h1_span > 0.0
        else s_h1.premium_discount_ratio
    )
    m15_pd = s_m15.premium_discount_ratio
    margin = prob - opp_prob

    factors: list[str] = []
    opp_headwind_dist: float | None = None
    if side == "LONG":
        near_ob = any(abs(px - z.high) <= near_dist or (z.low <= px <= z.high) for z in bull_obs)
        near_brk = any(abs(px - z.high) <= near_dist or (z.low <= px <= z.high) for z in bull_breakers)
        near_fvg = any(abs(px - z.high) <= near_dist or (z.low <= px <= z.high) for z in bull_fvgs)
        local_sweep = recent_ssl_sweep
        key_raid = long_key_raid
        choch = s_m15.last_event == "CHOCH_UP"
        trend_aligned = (s_h1.trend == "BULLISH") or (s_m15.trend == "BULLISH")
        pd_not_chasing = h1_pd <= 0.65
        pd_extreme = (h1_pd <= 0.30) or (m15_pd <= 0.25)
        opp_dists = [z.low - px for z in (*bear_obs, *bear_fvgs) if z.low >= px]
        opp_headwind_dist = min(opp_dists) if opp_dists else None
        if near_ob:
            factors.append("BullOB")
        if near_brk:
            factors.append("BullBrk")
        if near_fvg:
            factors.append("BullFVG")
        if recent_ssl_sweep:
            factors.append("SSL_Sweep")
        if long_key_raid:
            factors.append("KeyRaid")
        if choch:
            factors.append("CHoCH_UP")
    else:
        near_ob = any(abs(z.low - px) <= near_dist or (z.low <= px <= z.high) for z in bear_obs)
        near_brk = any(abs(z.low - px) <= near_dist or (z.low <= px <= z.high) for z in bear_breakers)
        near_fvg = any(abs(z.low - px) <= near_dist or (z.low <= px <= z.high) for z in bear_fvgs)
        local_sweep = recent_bsl_sweep
        key_raid = short_key_raid
        choch = s_m15.last_event == "CHOCH_DOWN"
        trend_aligned = (s_h1.trend == "BEARISH") or (s_m15.trend == "BEARISH")
        pd_not_chasing = h1_pd >= 0.35
        pd_extreme = (h1_pd >= 0.70) or (m15_pd >= 0.75)
        opp_dists = [px - z.high for z in (*bull_obs, *bull_fvgs) if z.high <= px]
        opp_headwind_dist = min(opp_dists) if opp_dists else None
        if near_ob:
            factors.append("BearOB")
        if near_brk:
            factors.append("BearBrk")
        if near_fvg:
            factors.append("BearFVG")
        if recent_bsl_sweep:
            factors.append("BSL_Sweep")
        if short_key_raid:
            factors.append("KeyRaid")
        if choch:
            factors.append("CHoCH_DOWN")

    struct_tag = f"H1={s_h1.trend}(P/D={h1_pd:.2f}) M15={s_m15.trend}(P/D={m15_pd:.2f})"
    if (
        check_headwind
        and headwind_atr_mult > 0.0
        and opp_headwind_dist is not None
        and opp_headwind_dist <= headwind_atr_mult * atr
    ):
        opp_label = "BearOB/FVG" if side == "LONG" else "BullOB/FVG"
        return SmcMlGateResult(
            allowed=False,
            path="blocked_headwind",
            reason=f"SMC Veto [blocked_headwind]: opposing {opp_label} ${opp_headwind_dist:.2f} ahead ({struct_tag})",
            h1_trend=s_h1.trend,
            h1_pd=h1_pd,
            m15_trend=s_m15.trend,
            m15_pd=m15_pd,
            factors=tuple(factors),
        )

    dual_tf_opposing = (
        (s_h1.trend == "BEARISH" and s_m15.trend == "BEARISH")
        if side == "LONG"
        else (s_h1.trend == "BULLISH" and s_m15.trend == "BULLISH")
    )
    zone_ok = near_ob or near_brk or near_fvg
    sweep_or_choch = local_sweep or key_raid or choch
    reversal_trigger = local_sweep or choch
    v3_trend = trend_aligned and pd_not_chasing and (zone_ok or sweep_or_choch)
    v3_counter = (
        (not dual_tf_opposing)
        and pd_extreme
        and reversal_trigger
        and (margin >= 0.02)
    )

    dual_tf_aligned = (
        (s_h1.trend == "BULLISH" and s_m15.trend == "BULLISH")
        if side == "LONG"
        else (s_h1.trend == "BEARISH" and s_m15.trend == "BEARISH")
    )
    factor_pts = 0.0 if len(factors) <= 1 else (0.35 if len(factors) == 2 else 0.65)
    align_pts = 0.35 if (dual_tf_aligned or (v3_counter and local_sweep)) else (0.15 if v3_counter else 0.0)
    smc_conf = round(max(0.0, min(1.0, factor_pts + align_pts)), 3)

    if v3_trend:
        return SmcMlGateResult(
            allowed=True,
            path="inst_trend",
            reason=f"SMC OK [Trend]: {struct_tag} · {', '.join(factors)}",
            h1_trend=s_h1.trend,
            h1_pd=h1_pd,
            m15_trend=s_m15.trend,
            m15_pd=m15_pd,
            factors=tuple(factors),
            confluence_score=smc_conf,
        )
    if v3_counter:
        return SmcMlGateResult(
            allowed=True,
            path="inst_counter",
            reason=f"SMC OK [Counter-CT]: {struct_tag} · {', '.join(factors)}",
            h1_trend=s_h1.trend,
            h1_pd=h1_pd,
            m15_trend=s_m15.trend,
            m15_pd=m15_pd,
            factors=tuple(factors),
            confluence_score=smc_conf,
        )

    if pd_extreme and reversal_trigger and dual_tf_opposing:
        path = "blocked_counter_htf"
        detail = "H1+M15 aligned against counter-trend"
    elif (not dual_tf_opposing) and pd_extreme and reversal_trigger and margin < 0.02:
        path = "blocked_counter_margin"
        detail = f"counter edge {margin:.2f} < 0.02"
    elif trend_aligned and not pd_not_chasing:
        path = "blocked_chasing"
        detail = f"chasing P/D={h1_pd:.2f}"
    else:
        path = "blocked_no_zone"
        detail = "no OB/FVG/Sweep/CHoCH zone"

    return SmcMlGateResult(
        allowed=False,
        path=path,
        reason=f"SMC Veto [{path}]: {detail} ({struct_tag})",
        h1_trend=s_h1.trend,
        h1_pd=h1_pd,
        m15_trend=s_m15.trend,
        m15_pd=m15_pd,
        factors=tuple(factors),
    )
