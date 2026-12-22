"""Live Intraday Mode ML Inference & Exclusive Signal Runner for EA-LearningX."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
import warnings
from datetime import datetime, timezone

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"hmmlearn.*")

import numpy as np
import pandas as pd

from .bridge import Mt5Bridge
from .config import Settings
from .data_feeds import MarketDataFeeds, compute_hmr_blackout
from .ml_features import FEATURE_COLUMNS, REGIME_COLUMNS, compute_features
from .ml_trainer import (
    MODE_SPECS,
    TrainedBundle,
    effective_min_prob_gap,
    load_bundle,
    train_and_validate_mode,
)
from .mt5_feed import Mt5Feed
from .schemas import (
    Bias,
    EaSignalPayload,
    ExecutionMode,
    MlPrediction,
    OhlcvBar,
    OrderIntent,
    StrategyMode,
)
from .sessions import evaluate_session
from .sleeve2 import compute_qqe_mod, compute_supertrend, evaluate_sleeve2_bar
from .smc import (
    analyze_timeframe_structure,
    compute_macro_context,
    df_to_ohlcv_bars,
    evaluate_smc_ml_gate,
)

logger = logging.getLogger(__name__)

_INFERENCE_BARS = 350


class MlSignalRunner:
    """Runs causal GaussianHMM + calibrated XGBoost inference and owns ai_signal.json."""

    def __init__(
        self,
        settings: Settings,
        mt5_feed: Mt5Feed,
        feeds: MarketDataFeeds,
        bridge: Mt5Bridge,
    ) -> None:
        self.settings = settings
        self.mt5_feed = mt5_feed
        self.feeds = feeds
        self.bridge = bridge
        self._bundles: dict[StrategyMode, TrainedBundle | None] = {}
        self._last_emitted_bar_ts: dict[StrategyMode, int] = {}
        self._macro_cache: tuple[float, list[OhlcvBar], list[OhlcvBar]] | None = None

    def _get_cached_macro_bars(self) -> tuple[list[OhlcvBar], list[OhlcvBar]]:
        """Fetch and cache H4/D1 closed bars (900s TTL) shared across veto & shadow telemetry."""
        now_mono = time.monotonic()
        if self._macro_cache is not None and (now_mono - self._macro_cache[0]) < 900.0:
            _, h4_bars, d1_bars = self._macro_cache
            return h4_bars, d1_bars
        h4_bars: list[OhlcvBar] = []
        d1_bars: list[OhlcvBar] = []
        try:
            h4_bars = df_to_ohlcv_bars(self.mt5_feed.fetch_closed_bars("H4", 90))
        except Exception as exc:  # noqa: BLE001
            logger.debug("H4 macro fetch skipped: %s", exc)
        try:
            d1_bars = df_to_ohlcv_bars(self.mt5_feed.fetch_closed_bars("D1", 70))
        except Exception as exc:  # noqa: BLE001
            logger.debug("D1 macro fetch skipped: %s", exc)
        self._macro_cache = (now_mono, h4_bars, d1_bars)
        return h4_bars, d1_bars

    def _get_macro_shadow(
        self,
        close_px: float,
        order_intent: OrderIntent,
        h1_pd: float | None,
        smc_factors: tuple[str, ...],
    ) -> tuple[str, str, float, bool, bool]:
        """Compute read-only D1/H4 macro shadow tags for journal telemetry (never alters signals)."""
        h4_bars, d1_bars = self._get_cached_macro_bars()

        if not h4_bars:
            return ("", "", 0.5, False, False)

        macro = compute_macro_context(h4_bars, d1_bars or None, close_px)
        if order_intent == "MARKET_BUY":
            in_ote = (macro.h4_pd <= 0.382) or (h1_pd is not None and h1_pd <= 0.382)
            has_sweep = macro.h4_second_bottom or any(
                f in smc_factors for f in ("SSL_Sweep", "CHoCH_UP")
            )
        elif order_intent == "MARKET_SELL":
            in_ote = (macro.h4_pd >= 0.618) or (h1_pd is not None and h1_pd >= 0.618)
            has_sweep = macro.h4_second_top or any(
                f in smc_factors for f in ("BSL_Sweep", "CHoCH_DOWN")
            )
        else:
            in_ote = macro.h4_ote_side != "MID_RANGE"
            has_sweep = macro.h4_second_bottom or macro.h4_second_top

        return (
            macro.h4_trend,
            macro.d1_trend if d1_bars else "",
            macro.h4_pd,
            in_ote,
            has_sweep,
        )

    def get_bundle(self, mode: StrategyMode) -> TrainedBundle | None:
        """Return cached model bundle for mode, loading from disk if not yet loaded."""
        if mode not in self._bundles or self._bundles[mode] is None:
            self._bundles[mode] = load_bundle(mode, self.settings.ml_models_dir)
        return self._bundles[mode]

    def is_mode_verified(self, mode: StrategyMode) -> bool:
        """Return True iff mode has a trained bundle passing OOS PF/trade count gates."""
        bundle = self.get_bundle(mode)
        return bundle is not None and bool(bundle.metrics.verified_for_live)

    def predict_mode(
        self,
        mode: StrategyMode,
        now_utc: datetime | None = None,
    ) -> tuple[MlPrediction, pd.DataFrame]:
        """Score latest closed bar for mode without mutating emitted bar dedup state."""
        bundle = self.get_bundle(mode)
        if bundle is None:
            raise RuntimeError(f"No trained ML bundle found for {mode}")

        spec = MODE_SPECS[mode]
        htf_df = self.mt5_feed.fetch_closed_bars("M15", _INFERENCE_BARS)
        df = self.mt5_feed.fetch_closed_bars("M5", _INFERENCE_BARS)

        features_df = compute_features(df, htf_df=htf_df)
        if features_df.empty:
            raise RuntimeError(f"Insufficient closed bars for {mode} feature computation")

        X_regime = features_df[list(REGIME_COLUMNS)].to_numpy(dtype=float)
        regime_probs, regime_labels = bundle.regime_model.predict_proba_causal(X_regime)
        latest_regime = regime_labels[-1]
        latest_rprobs = {
            "TRENDING": round(float(regime_probs[-1, 0]), 4),
            "RANGING": round(float(regime_probs[-1, 1]), 4),
            "VOLATILE": round(float(regime_probs[-1, 2]), 4),
        }

        X_row = np.column_stack(
            [
                features_df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)[-1:],
                regime_probs[-1:],
            ]
        )

        prob_long = float(bundle.xgb_long.predict_proba(X_row)[0, 1])
        prob_short = float(bundle.xgb_short.predict_proba(X_row)[0, 1])
        now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        session = evaluate_session(now_dt)

        base_threshold = max(
            float(bundle.threshold),
            float(self.settings.ml_killzone_threshold_floor),
        )
        kz_cap = float(self.settings.ml_killzone_threshold_cap)
        if kz_cap > 0.0:
            base_threshold = min(base_threshold, max(kz_cap, float(self.settings.ml_killzone_threshold_floor)))
        boost = float(self.settings.ml_off_killzone_threshold_boost)
        threshold = (
            base_threshold
            if session.in_killzone or boost <= 0.0
            else round(min(0.95, base_threshold + boost), 4)
        )

        min_gap = effective_min_prob_gap(
            now_dt,
            float(self.settings.ml_min_prob_gap),
            float(self.settings.ml_ny_min_prob_gap),
        )
        long_ok = prob_long >= threshold and (prob_long - prob_short) >= min_gap and prob_long > prob_short
        short_ok = prob_short >= threshold and (prob_short - prob_long) >= min_gap and prob_short > prob_long

        alignment_notes: list[str] = []
        if min_gap > 0.0 and not long_ok and not short_ok and max(prob_long, prob_short) >= threshold:
            gap = abs(prob_long - prob_short)
            alignment_notes.append(f"ML gap veto ({gap:.2f} < {min_gap:.2f})")
        if (
            self.settings.ml_htf_ema_veto
            and "htf_ema_21_50_diff" in features_df.columns
        ):
            htf_diff = float(features_df["htf_ema_21_50_diff"].iloc[-1])
            if long_ok and htf_diff < 0.0:
                long_ok = False
                alignment_notes.append(f"BUY vetoed by M15 HTF trend ({htf_diff:+.2f})")
            elif short_ok and htf_diff > 0.0:
                short_ok = False
                alignment_notes.append(f"SELL vetoed by M15 HTF trend ({htf_diff:+.2f})")

        h4_bars_live, _ = self._get_cached_macro_bars()
        h4_ranging_blocked = False
        if (
            self.settings.ml_h4_ranging_veto
            and len(h4_bars_live) >= 10
            and analyze_timeframe_structure(h4_bars_live[-60:], "H4").trend == "RANGING"
        ):
            h4_ranging_blocked = True
            if long_ok or short_ok:
                alignment_notes.append("H4 Ranging chop veto (H4=RANGING)")
            long_ok = False
            short_ok = False

        smc_conf = 0.5
        smc_path = ""
        smc_h1_pd: float | None = None
        smc_factors: tuple[str, ...] = ()
        h1_df: pd.DataFrame | None = None
        h1_fetched = False
        if self.settings.ml_smc_gate_enabled and not h4_ranging_blocked and (long_ok or short_ok):
            try:
                h1_df = self.mt5_feed.fetch_closed_bars("H1", 120)
            except Exception as exc:  # noqa: BLE001
                logger.warning("H1 fetch failed for SMC gate; using M15 fallback: %s", exc)
            h1_fetched = True
            m15_smc_df = htf_df if htf_df is not None else df
            atr_smc = None
            if long_ok:
                smc_gate = evaluate_smc_ml_gate(
                    "LONG", m15_smc_df, h1_df, prob_long, prob_short, atr_m15=atr_smc
                )
                if not smc_gate.allowed:
                    long_ok = False
                    alignment_notes.append(smc_gate.reason)
                elif (
                    self.settings.ml_block_ny_counter_trend
                    and smc_gate.path == "inst_counter"
                    and 12 <= now_dt.hour < 19
                ):
                    long_ok = False
                    alignment_notes.append(
                        "SMC Veto [blocked_ny_counter]: counter-trend disabled in NY (12-19 UTC)"
                    )
                else:
                    smc_conf = smc_gate.confluence_score
                    smc_path = smc_gate.path
                    smc_h1_pd = smc_gate.h1_pd
                    smc_factors = smc_gate.factors
                    alignment_notes.append(smc_gate.reason)
            elif short_ok:
                smc_gate = evaluate_smc_ml_gate(
                    "SHORT", m15_smc_df, h1_df, prob_short, prob_long, atr_m15=atr_smc
                )
                if not smc_gate.allowed:
                    short_ok = False
                    alignment_notes.append(smc_gate.reason)
                elif (
                    self.settings.ml_block_ny_counter_trend
                    and smc_gate.path == "inst_counter"
                    and 12 <= now_dt.hour < 19
                ):
                    short_ok = False
                    alignment_notes.append(
                        "SMC Veto [blocked_ny_counter]: counter-trend disabled in NY (12-19 UTC)"
                    )
                else:
                    smc_conf = smc_gate.confluence_score
                    smc_path = smc_gate.path
                    smc_h1_pd = smc_gate.h1_pd
                    smc_factors = smc_gate.factors
                    alignment_notes.append(smc_gate.reason)

        if (
            not long_ok
            and not short_ok
            and not h4_ranging_blocked
            and self.settings.ml_sleeve2_enabled
            and len(df) >= 25
            and max(prob_long, prob_short) >= float(self.settings.ml_sleeve2_min_prob)
            and abs(prob_long - prob_short) >= float(self.settings.ml_sleeve2_min_gap)
        ):
            opens_s2 = df["o"].to_numpy(dtype=float) if "o" in df.columns else df["open"].to_numpy(dtype=float)
            highs_s2 = df["h"].to_numpy(dtype=float) if "h" in df.columns else df["high"].to_numpy(dtype=float)
            lows_s2 = df["l"].to_numpy(dtype=float) if "l" in df.columns else df["low"].to_numpy(dtype=float)
            closes_s2 = df["c"].to_numpy(dtype=float) if "c" in df.columns else df["close"].to_numpy(dtype=float)
            st_dir_s2, st_line_s2 = compute_supertrend(highs_s2, lows_s2, closes_s2)
            qqe_dir_s2 = compute_qqe_mod(closes_s2)
            atr_arr_s2 = np.full(len(df), max(float(features_df["atr_14"].iloc[-1]), 0.5), dtype=float)
            if not h1_fetched:
                try:
                    h1_df = self.mt5_feed.fetch_closed_bars("H1", 120)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("H1 fetch failed for Sleeve 2; using M15 fallback: %s", exc)
                h1_fetched = True
            h1_bars_s2 = df_to_ohlcv_bars(h1_df) if h1_df is not None else []
            if len(h1_bars_s2) >= 10:
                h1_trend_s2 = analyze_timeframe_structure(h1_bars_s2[-80:], "H1").trend
            else:
                fb_df = htf_df if htf_df is not None else df
                fb_bars = df_to_ohlcv_bars(fb_df)
                h1_trend_s2 = analyze_timeframe_structure(fb_bars[-80:], "M15").trend if len(fb_bars) >= 10 else "RANGING"
            s2_res = evaluate_sleeve2_bar(
                len(df) - 1,
                opens_s2,
                closes_s2,
                atr_arr_s2,
                st_dir_s2,
                st_line_s2,
                qqe_dir_s2,
                h1_trend_s2,
                prob_long,
                prob_short,
                ml_min_prob=float(self.settings.ml_sleeve2_min_prob),
                ml_min_gap=float(self.settings.ml_sleeve2_min_gap),
            )
            if s2_res.allowed and s2_res.side is not None:
                long_ok = s2_res.side == "LONG"
                short_ok = s2_res.side == "SHORT"
                smc_conf = s2_res.confluence_score
                smc_path = "sleeve2_momentum"
                alignment_notes = [s2_res.reason]

        order_intent: OrderIntent = "NONE"
        if long_ok:
            order_intent = "MARKET_BUY"
        elif short_ok:
            order_intent = "MARKET_SELL"

        if order_intent != "NONE":
            win_prob = prob_long if long_ok else prob_short
            ml_edge = min(1.0, max(0.0, (win_prob - threshold) / 0.15))
            lot_scale = round(max(0.0, min(1.0, 0.60 * smc_conf + 0.40 * ml_edge)), 3)
        else:
            lot_scale = 0.0

        bid, ask, _ = self.mt5_feed.fetch_tick_spread()
        close_px = float(features_df["close"].iloc[-1])
        atr = max(float(features_df["atr_14"].iloc[-1]), 0.5)

        if order_intent == "MARKET_BUY":
            entry_price = ask if ask > 0.0 else close_px
            sl_price = round(entry_price - spec.sl_atr * atr, 2)
            tp1_price = round(entry_price + spec.tp1_atr * atr, 2)
            tp_price = round(entry_price + spec.tp2_atr * atr, 2)
            trail_atr_usd = round(spec.trail_atr * atr, 2)
        elif order_intent == "MARKET_SELL":
            entry_price = bid if bid > 0.0 else close_px
            sl_price = round(entry_price + spec.sl_atr * atr, 2)
            tp1_price = round(entry_price - spec.tp1_atr * atr, 2)
            tp_price = round(entry_price - spec.tp2_atr * atr, 2)
            trail_atr_usd = round(spec.trail_atr * atr, 2)
        else:
            entry_price = round((bid + ask) / 2.0, 2) if (bid > 0.0 and ask > 0.0) else round(close_px, 2)
            sl_price = 0.0
            tp1_price = 0.0
            tp_price = 0.0
            trail_atr_usd = 0.0

        now_unix = int(now_dt.timestamp())
        max_hold_until = (
            (now_unix + spec.runner_horizon_bars * spec.bar_seconds)
            if order_intent != "NONE"
            else 0
        )
        bar_time_unix = int(features_df["t"].iloc[-1])
        confidence = int(round(max(prob_long, prob_short) * 100))

        reason_parts = [
            f"{mode} {latest_regime}",
            f"P(L)={prob_long:.2f}/P(S)={prob_short:.2f} (th={threshold:.2f})",
            *alignment_notes,
        ]

        macro_h4_tr, macro_d1_tr, macro_h4_pd, macro_in_ote, macro_has_sweep = self._get_macro_shadow(
            close_px, order_intent, smc_h1_pd, smc_factors
        )

        pred = MlPrediction(
            mode=mode,
            bar_time_unix=bar_time_unix,
            timeframe=spec.timeframe,
            regime=latest_regime,
            regime_probs=latest_rprobs,
            prob_long=round(prob_long, 4),
            prob_short=round(prob_short, 4),
            threshold=threshold,
            order_intent=order_intent,
            confidence=confidence,
            entry_price=round(entry_price, 2),
            sl_price=sl_price,
            tp_price=tp_price,
            tp1_price=tp1_price,
            trail_atr_usd=trail_atr_usd,
            max_hold_until_unix=max_hold_until,
            lot_scale=lot_scale,
            smc_path=smc_path,
            reason=" | ".join(reason_parts),
            verified_for_live=bool(bundle.metrics.verified_for_live),
            macro_h4_trend=macro_h4_tr,
            macro_d1_trend=macro_d1_tr,
            macro_h4_pd=macro_h4_pd,
            macro_in_ote=macro_in_ote,
            macro_has_sweep=macro_has_sweep,
        )
        return pred, features_df

    async def step_live_cycle(
        self,
        mode: StrategyMode,
        execution_mode: ExecutionMode,
        now_utc: datetime | None = None,
    ) -> tuple[MlPrediction | None, EaSignalPayload | None, bool]:
        """Evaluate latest closed bar once per bar close and emit ai_signal.json if eligible."""
        if self.get_bundle(mode) is None:
            return (None, None, False)

        now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        spec = MODE_SPECS[mode]

        last_bar_ts = self._last_emitted_bar_ts.get(mode)
        peek_fn = getattr(self.mt5_feed, "fetch_latest_closed_bar_time", None)
        if last_bar_ts is not None and callable(peek_fn):
            latest_bar_ts = await asyncio.to_thread(peek_fn, spec.timeframe)
            if latest_bar_ts is not None and latest_bar_ts == last_bar_ts:
                return (None, None, False)

        pred, feat_df = await asyncio.to_thread(self.predict_mode, mode, now_dt)

        if self._last_emitted_bar_ts.get(mode) == pred.bar_time_unix:
            return (pred, None, False)

        self._last_emitted_bar_ts[mode] = pred.bar_time_unix
        now_unix = int(now_dt.timestamp())

        session = evaluate_session(now_dt)
        events = await self.feeds.fetch_economic_calendar()
        is_blackout, blackout_until, blackout_reason = compute_hmr_blackout(
            events,
            now_utc=now_dt,
            pre_minutes=self.settings.hmr_pre_news_minutes,
            post_minutes=self.settings.hmr_post_news_minutes,
        )

        blockers: list[str] = []
        if not pred.verified_for_live:
            blockers.append("Unverified ML bundle (PF/OOS gate failed)")
        if execution_mode == "pause":
            blockers.append("Execution paused")
        elif execution_mode == "confirm":
            blockers.append("Awaiting manual confirmation")
        if not session.market_open:
            blockers.append(session.reason)
        elif self.settings.require_killzone and not session.in_killzone:
            blockers.append(session.reason)
        if is_blackout:
            blockers.append(blackout_reason)

        ea_state = self.bridge.read_ea_state()
        is_pyramid_layer = False
        if ea_state is not None:
            if ea_state.daily_halt:
                blockers.append("MT5 EA daily loss halt active")
            if ea_state.paused:
                blockers.append("MT5 EA paused")
            unheld = [p for p in ea_state.positions if not p.held]
            at_risk = [p for p in unheld if (not p.be_applied) or (p.tp1_done is False)]
            if at_risk:
                stage = "pre-TP1" if (at_risk[0].be_applied and at_risk[0].tp1_done is False) else "pre-BE"
                blockers.append(
                    f"Active unheld position #{at_risk[0].ticket} still at risk ({stage})"
                )
            elif len(unheld) >= 4:
                blockers.append(f"Max 4 unheld positions running ({len(unheld)} active)")
            elif unheld and pred.order_intent in {"MARKET_BUY", "MARKET_SELL"}:
                active_side = unheld[0].type
                sig_side = "BUY" if pred.order_intent == "MARKET_BUY" else "SELL"
                is_counter = (
                    pred.smc_path == "inst_counter"
                    or (bool(pred.smc_path) and pred.smc_path not in {"inst_trend", "sleeve2_momentum"})
                    or ("Counter-CT" in pred.reason)
                )
                if pred.smc_path == "sleeve2_momentum" and not self.settings.ml_sleeve2_allow_layer:
                    blockers.append("Sleeve 2 does not pyramid on open positions")
                elif active_side != sig_side:
                    blockers.append(
                        f"Pyramid direction mismatch: active {active_side} vs {sig_side}"
                    )
                elif not session.in_killzone:
                    blockers.append("B2 pyramiding disabled outside Kill Zone")
                elif is_counter:
                    blockers.append("B2 pyramiding requires [Trend] setup (Counter-CT blocked)")
                else:
                    is_pyramid_layer = True

        _, _, spread_usd = self.mt5_feed.fetch_tick_spread()
        if spread_usd > 0.60:
            blockers.append(f"Spread ${spread_usd:.2f} > $0.60 limit")

        spike_mult = float(self.settings.ml_flash_spike_atr_mult)
        if spike_mult > 0.0 and len(feat_df) >= 2 and "atr_14" in feat_df.columns:
            last_row = feat_df.iloc[-1]
            prev_c = float(feat_df["c"].iloc[-2])
            h_cur = float(last_row["h"])
            l_cur = float(last_row["l"])
            tr_cur = max(h_cur - l_cur, abs(h_cur - prev_c), abs(l_cur - prev_c))
            atr_cur = max(float(last_row["atr_14"]), 0.5)
            tr_ratio = tr_cur / atr_cur
            if tr_ratio >= spike_mult:
                blockers.append(f"Flash spike guard (TR {tr_ratio:.1f}x >= {spike_mult:.1f}x ATR)")

        cooldown_mins = int(self.settings.ml_loss_cooldown_minutes)
        if (
            cooldown_mins > 0
            and not is_pyramid_layer
            and pred.order_intent in {"MARKET_BUY", "MARKET_SELL"}
        ):
            fetch_deals = getattr(self.mt5_feed, "fetch_closed_deals", None)
            if callable(fetch_deals):
                closed_deals, active_tickets = await asyncio.to_thread(fetch_deals, 1)
                sig_side = "BUY" if pred.order_intent == "MARKET_BUY" else "SELL"
                grouped: dict[int, dict[str, Any]] = {}
                for d in closed_deals:
                    if d.pos_id in active_tickets or d.side != sig_side or d.magic == 0:
                        continue
                    rec = grouped.setdefault(d.pos_id, {"pnl": 0.0, "closed_at": 0})
                    rec["pnl"] += float(d.net_pnl)
                    rec["closed_at"] = max(int(rec["closed_at"]), int(d.closed_at))
                cooldown_sec = cooldown_mins * 60
                recent_losses = [
                    now_unix - int(rec["closed_at"])
                    for rec in grouped.values()
                    if float(rec["pnl"]) < 0.0 and 0 <= (now_unix - int(rec["closed_at"])) < cooldown_sec
                ]
                if recent_losses:
                    mins_ago = min(recent_losses) // 60
                    blockers.append(
                        f"Loss-only {cooldown_mins}m same-side cooldown ({sig_side} closed {mins_ago}m ago)"
                    )

        if pred.order_intent != "NONE" and pred.sl_price > 0.0 and pred.entry_price > 0.0:
            sl_dist = abs(pred.entry_price - pred.sl_price)
            if sl_dist > self.settings.ml_max_sl_usd:
                blockers.append(
                    f"SL distance ${sl_dist:.2f} > ${self.settings.ml_max_sl_usd:.2f} volatility cap"
                )
            elif self.settings.ml_min_sl_usd > 0.0 and sl_dist < self.settings.ml_min_sl_usd:
                tiered_floor = self.settings.ml_tiered_min_sl_usd
                tiered_enabled = 0.0 < tiered_floor < self.settings.ml_min_sl_usd
                win_prob = pred.prob_long if pred.order_intent == "MARKET_BUY" else pred.prob_short
                req_prob = round(min(0.95, pred.threshold + self.settings.ml_tiered_sl_prob_boost), 4)
                if not tiered_enabled or sl_dist < tiered_floor:
                    eff_floor = tiered_floor if tiered_enabled else self.settings.ml_min_sl_usd
                    blockers.append(
                        f"SL distance ${sl_dist:.2f} < ${eff_floor:.2f} volatility floor"
                    )
                elif pred.regime == "RANGING":
                    blockers.append(
                        f"SL distance ${sl_dist:.2f} < ${self.settings.ml_min_sl_usd:.2f} volatility floor (RANGING blocked)"
                    )
                elif pred.smc_path != "sleeve2_momentum" and win_prob < req_prob:
                    blockers.append(
                        f"SL distance ${sl_dist:.2f} < ${self.settings.ml_min_sl_usd:.2f} volatility floor (P={win_prob:.2f} < {req_prob:.2f})"
                    )

        trade_allowed = (
            pred.order_intent != "NONE"
            and execution_mode == "auto"
            and pred.verified_for_live
            and not blockers
        )

        if pred.order_intent == "MARKET_BUY":
            bias: Bias = "BULLISH"
        elif pred.order_intent == "MARKET_SELL":
            bias = "BEARISH"
        elif pred.prob_long > pred.prob_short + 0.05:
            bias = "BULLISH"
        elif pred.prob_short > pred.prob_long + 0.05:
            bias = "BEARISH"
        else:
            bias = "NEUTRAL"

        tp1_price = pred.tp1_price
        if is_pyramid_layer and pred.tp1_price > 0.0 and pred.entry_price > 0.0 and spec.tp1_atr > 0.0:
            tp1_price = round(
                pred.entry_price + (spec.layer_tp1_atr / spec.tp1_atr) * (pred.tp1_price - pred.entry_price),
                2,
            )

        layer_tag = f" | B2-Layer(TP1 {spec.layer_tp1_atr:.2f}x)" if (is_pyramid_layer and trade_allowed) else ""
        reason = f"{pred.reason}{layer_tag}" if not blockers else f"{'; '.join(blockers)} | {pred.reason}"
        payload = EaSignalPayload(
            signal_id=f"ml_{mode.lower()}_{pred.bar_time_unix}_{uuid.uuid4().hex[:6]}",
            generated_at_unix=now_unix,
            expires_at_unix=now_unix + spec.bar_seconds,
            bias=bias,
            order_intent=pred.order_intent,
            trade_allowed=trade_allowed,
            limit_price=pred.entry_price if pred.order_intent != "NONE" else 0.0,
            sl_price=pred.sl_price,
            tp_price=pred.tp_price,
            tp1_price=tp1_price,
            trail_atr_usd=pred.trail_atr_usd,
            confidence=round(max(pred.prob_long, pred.prob_short), 3),
            lot_scale=pred.lot_scale,
            blackout_until_unix=blackout_until,
            max_hold_until_unix=pred.max_hold_until_unix if trade_allowed else 0,
            strategy_mode=mode,
            regime=pred.regime,
            reason=reason[:220],
        )

        if execution_mode in {"auto", "confirm"}:
            self.bridge.write_signal(payload)

        logger.info(
            "ML bar %s | %s | intent=%s | allow=%s | %s",
            mode,
            session.session_name,
            payload.order_intent,
            payload.trade_allowed,
            payload.reason,
        )
        return (pred, payload, True)

    def confirm_prediction(
        self,
        pred: MlPrediction,
        now_utc: datetime | None = None,
    ) -> EaSignalPayload | None:
        """Manually confirm and dispatch an actionable ML prediction to ai_signal.json."""
        if pred.order_intent == "NONE":
            return None
        spec = MODE_SPECS[pred.mode]
        now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        now_unix = int(now_dt.timestamp())
        bias: Bias = "BULLISH" if pred.order_intent == "MARKET_BUY" else "BEARISH"
        max_hold = pred.max_hold_until_unix or (now_unix + spec.runner_horizon_bars * spec.bar_seconds)

        payload = EaSignalPayload(
            signal_id=f"ml_cfg_{pred.mode.lower()}_{uuid.uuid4().hex[:8]}",
            generated_at_unix=now_unix,
            expires_at_unix=now_unix + spec.bar_seconds,
            bias=bias,
            order_intent=pred.order_intent,
            trade_allowed=True,
            limit_price=pred.entry_price,
            sl_price=pred.sl_price,
            tp_price=pred.tp_price,
            tp1_price=pred.tp1_price,
            trail_atr_usd=pred.trail_atr_usd,
            confidence=round(max(pred.prob_long, pred.prob_short), 3),
            lot_scale=pred.lot_scale,
            blackout_until_unix=0,
            max_hold_until_unix=max_hold,
            strategy_mode=pred.mode,
            regime=pred.regime,
            reason=f"Manual Confirm | {pred.reason}"[:220],
        )
        self.bridge.write_signal(payload)
        return payload

    async def retrain_mode(
        self,
        mode: StrategyMode,
        min_pf: float | None = None,
        min_trades: int | None = None,
    ) -> TrainedBundle:
        """Retrain & walk-forward validate a strategy mode in a background thread."""
        pf_floor = self.settings.ml_min_profit_factor if min_pf is None else min_pf
        trades_floor = self.settings.ml_min_oos_trades if min_trades is None else min_trades

        def _worker() -> TrainedBundle:
            m15_df = self.mt5_feed.fetch_closed_bars("M15", self.settings.ml_m15_bars)
            m5_df = self.mt5_feed.fetch_closed_bars("M5", self.settings.ml_m5_bars)
            h1_df: pd.DataFrame | None = None
            h4_df: pd.DataFrame | None = None
            if self.settings.ml_smc_gate_enabled:
                try:
                    h1_df = self.mt5_feed.fetch_closed_bars("H1", 3500)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("H1 fetch failed during retrain; using M15 fallback: %s", exc)
            if self.settings.ml_h4_ranging_veto:
                try:
                    h4_df = self.mt5_feed.fetch_closed_bars("H4", 1000)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("H4 fetch failed during retrain; skipping H4 veto in validation: %s", exc)
            common = {
                "models_dir": self.settings.ml_models_dir,
                "spread_cost_usd": self.settings.ml_spread_cost_usd,
                "min_pf": pf_floor,
                "min_trades": trades_floor,
                "require_killzone": self.settings.require_killzone,
                "min_sl_usd": self.settings.ml_min_sl_usd,
                "max_sl_usd": self.settings.ml_max_sl_usd,
                "tiered_min_sl_usd": self.settings.ml_tiered_min_sl_usd,
                "tiered_sl_prob_boost": self.settings.ml_tiered_sl_prob_boost,
                "pre_be_timestop_minutes": self.settings.ml_pre_be_timestop_minutes,
                "h1_df": h1_df,
                "h4_df": h4_df,
                "smc_gate_enabled": self.settings.ml_smc_gate_enabled,
                "use_htf_veto": self.settings.ml_htf_ema_veto,
                "killzone_threshold_floor": self.settings.ml_killzone_threshold_floor,
                "killzone_threshold_cap": self.settings.ml_killzone_threshold_cap,
                "off_killzone_threshold_boost": self.settings.ml_off_killzone_threshold_boost,
                "min_prob_gap": self.settings.ml_min_prob_gap,
                "ny_min_prob_gap": self.settings.ml_ny_min_prob_gap,
                "recency_decay": self.settings.ml_recency_decay,
                "flash_spike_atr_mult": self.settings.ml_flash_spike_atr_mult,
                "loss_cooldown_minutes": self.settings.ml_loss_cooldown_minutes,
                "sleeve2_enabled": self.settings.ml_sleeve2_enabled,
                "sleeve2_min_prob": self.settings.ml_sleeve2_min_prob,
                "sleeve2_min_gap": self.settings.ml_sleeve2_min_gap,
                "h4_ranging_veto": self.settings.ml_h4_ranging_veto,
                "block_ny_counter_trend": self.settings.ml_block_ny_counter_trend,
                "sleeve2_allow_layer": self.settings.ml_sleeve2_allow_layer,
                "b2_layering": True,
                "cent_lot_min": self.settings.ml_cent_lot_min,
                "cent_lot_max": self.settings.ml_cent_lot_max,
            }
            return train_and_validate_mode(mode="INTRADAY_MODE", df=m5_df, htf_df=m15_df, **common)

        candidate = await asyncio.to_thread(_worker)
        # Keep active cache synchronized with disk (preserves prior verified bundle on rejection)
        self._bundles[mode] = load_bundle(mode, self.settings.ml_models_dir) or candidate
        return candidate
