"""Telegram bot remote controller & real-time alert notifier for Android."""

from __future__ import annotations

import asyncio
import html
import io
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time, timedelta, timezone

from telegram import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.error import BadRequest, NetworkError, TimedOut
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
)

from pathlib import Path

from .analyst import GoldAnalyst
from .bridge import Mt5Bridge
from .chart_card import render_analysis_chart
from .config import PROJECT_ROOT, Settings
from .journal import TradeJournal
from .weekly_audit import (
    default_audit_window,
    format_weekly_audit_html,
    generate_weekly_report,
)
from .ml_engine import MlSignalRunner
from .ml_trainer import load_bundle
from .news_trader import (
    evaluate_post_news_setup,
    find_next_news_cluster,
    find_upcoming_news_cluster,
    format_news_battle_plan_html,
)
from .schemas import (
    AnalysisReport,
    EaSignalPayload,
    EaState,
    ExecutionMode,
    MarketContext,
    MlPrediction,
    OhlcvBar,
    SmcSnapshot,
    StrategyMode,
)
from .sessions import evaluate_session
from .smc import build_smc_snapshot, df_to_ohlcv_bars, format_smc_summary

logger = logging.getLogger(__name__)


@dataclass
class BotRuntimeState:
    """Mutable runtime state shared across Telegram handlers and scheduled jobs."""

    mode: ExecutionMode
    strategy_mode: StrategyMode = "M15_PRECISION"
    pending_signals: dict[str, EaSignalPayload] = field(default_factory=dict)
    known_position_tickets: set[int] = field(default_factory=set)
    known_be_tickets: set[int] = field(default_factory=set)
    known_pending_tickets: set[int] = field(default_factory=set)
    state_initialized: bool = False
    trade_alerts_enabled: bool = True
    quota_alert_sent: bool = False
    last_report: AnalysisReport | None = None
    last_ml_prediction: MlPrediction | None = None
    account_currency: str = "USD"
    account_id: str = ""
    mt5_stale_alerted: bool = False
    last_calendar_warn_unix: int = 0
    startup_notified: bool = False
    notified_news_clusters: set[str] = field(default_factory=set)
    dispatched_news_setups: set[str] = field(default_factory=set)
    weekly_anchor_key: str = ""
    weekly_start_balance: float = 0.0
    weekly_target_notified_key: str = ""
    daily_anchor_date: str = ""
    daily_start_balance: float = 0.0
    daily_peak_balance: float = 0.0
    daily_dd_notified_tiers: set[float] = field(default_factory=set)
    daily_peak_warn_sent: bool = False
    daily_halt_notified_date: str = ""
    weekly_auto_pause_at_2x: bool = False


class TelegramController:
    """Manages Telegram commands, inline approvals, scheduled analysis, and alerts."""

    def __init__(
        self,
        settings: Settings,
        bridge: Mt5Bridge,
        analyst: GoldAnalyst,
        journal: TradeJournal,
        ml_runner: MlSignalRunner | None = None,
    ) -> None:
        self.settings = settings
        self.bridge = bridge
        self.analyst = analyst
        self.journal = journal
        self.ml_runner = ml_runner
        initial_mode: ExecutionMode = settings.default_execution_mode
        if (
            ml_runner is not None
            and initial_mode == "auto"
            and not ml_runner.is_mode_verified(settings.default_strategy_mode)
        ):
            initial_mode = "confirm"
        self.runtime = BotRuntimeState(
            mode=initial_mode,
            strategy_mode=settings.default_strategy_mode,
            weekly_auto_pause_at_2x=settings.weekly_auto_pause_at_2x,
        )
        self._last_state_mtime_ns: int = 0
        self._last_state_size: int = -1
        self._last_ea_updated_at_unix: int = 0
        self._load_runtime_state()

    def _load_runtime_state(self) -> None:
        path = getattr(self.settings, "runtime_state_path", None)
        if path is None or not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            strat = raw.get("strategy_mode")
            if isinstance(strat, str) and strat.strip().upper() in {
                "INTRADAY_MODE",
                "M5_INTRADAY",
                "M15_PRECISION",
            }:
                self.runtime.strategy_mode = "INTRADAY_MODE"
            saved_mode = raw.get("mode")
            if saved_mode in {"auto", "confirm", "pause"}:
                if (
                    saved_mode == "auto"
                    and self.ml_runner is not None
                    and not self.ml_runner.is_mode_verified(self.runtime.strategy_mode)
                ):
                    self.runtime.mode = "confirm"
                else:
                    self.runtime.mode = saved_mode
            if "require_killzone" in raw:
                self.settings.require_killzone = bool(raw["require_killzone"])
            if "trade_alerts_enabled" in raw:
                self.runtime.trade_alerts_enabled = bool(raw["trade_alerts_enabled"])
            if "weekly_anchor_key" in raw:
                self.runtime.weekly_anchor_key = str(raw["weekly_anchor_key"])
            if "weekly_start_balance" in raw:
                self.runtime.weekly_start_balance = float(raw["weekly_start_balance"])
            if "weekly_target_notified_key" in raw:
                self.runtime.weekly_target_notified_key = str(raw["weekly_target_notified_key"])
            if "daily_anchor_date" in raw:
                self.runtime.daily_anchor_date = str(raw["daily_anchor_date"])
            if "daily_start_balance" in raw:
                self.runtime.daily_start_balance = float(raw["daily_start_balance"])
            if "daily_peak_balance" in raw:
                self.runtime.daily_peak_balance = float(raw["daily_peak_balance"])
            if "daily_dd_notified_tiers" in raw:
                self.runtime.daily_dd_notified_tiers = {
                    float(x) for x in raw.get("daily_dd_notified_tiers", [])
                }
            if "daily_peak_warn_sent" in raw:
                self.runtime.daily_peak_warn_sent = bool(raw["daily_peak_warn_sent"])
            if "daily_halt_notified_date" in raw:
                self.runtime.daily_halt_notified_date = str(raw["daily_halt_notified_date"])
            if "weekly_auto_pause_at_2x" in raw:
                self.runtime.weekly_auto_pause_at_2x = bool(raw["weekly_auto_pause_at_2x"])
        except Exception as exc:  # noqa: BLE001
            logger.debug("Ignoring corrupt runtime_state.json: %s", exc)

    def _save_runtime_state(self) -> None:
        path = getattr(self.settings, "runtime_state_path", None)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".tmp.{os.getpid()}")
            tmp.write_text(
                json.dumps(
                    {
                        "mode": self.runtime.mode,
                        "strategy_mode": self.runtime.strategy_mode,
                        "require_killzone": self.settings.require_killzone,
                        "trade_alerts_enabled": self.runtime.trade_alerts_enabled,
                        "weekly_anchor_key": self.runtime.weekly_anchor_key,
                        "weekly_start_balance": self.runtime.weekly_start_balance,
                        "weekly_target_notified_key": self.runtime.weekly_target_notified_key,
                        "daily_anchor_date": self.runtime.daily_anchor_date,
                        "daily_start_balance": self.runtime.daily_start_balance,
                        "daily_peak_balance": self.runtime.daily_peak_balance,
                        "daily_dd_notified_tiers": sorted(self.runtime.daily_dd_notified_tiers),
                        "daily_peak_warn_sent": self.runtime.daily_peak_warn_sent,
                        "daily_halt_notified_date": self.runtime.daily_halt_notified_date,
                        "weekly_auto_pause_at_2x": self.runtime.weekly_auto_pause_at_2x,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(tmp, path)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed saving runtime_state.json: %s", exc)

    def _is_authorized(self, update: Update) -> bool:
        user = update.effective_user
        if user is None or not self.settings.telegram_allowed_user_ids:
            return False
        return user.id in self.settings.telegram_allowed_user_ids

    async def _reject_unauthorized(self, update: Update) -> None:
        if update.callback_query:
            await update.callback_query.answer("Unauthorized user.", show_alert=True)
        elif update.message:
            uid = update.effective_user.id if update.effective_user else "unknown"
            await update.message.reply_text(
                f"Unauthorized. Add your Telegram ID ({uid}) to TELEGRAM_ALLOWED_USER_IDS in .env."
            )

    async def _broadcast(
        self,
        context: ContextTypes.DEFAULT_TYPE,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
        parse_mode: str | None = ParseMode.HTML,
    ) -> None:
        chunks = [text[i : i + 4000] for i in range(0, len(text), 4000)] or [""]
        for chat_id in self.settings.telegram_allowed_user_ids:
            for idx, chunk in enumerate(chunks):
                markup = reply_markup if idx == len(chunks) - 1 else None
                for attempt in range(3):
                    try:
                        await context.bot.send_message(
                            chat_id=chat_id,
                            text=chunk,
                            reply_markup=markup,
                            parse_mode=parse_mode,
                        )
                        break
                    except (TimedOut, NetworkError) as exc:
                        if attempt < 2:
                            logger.warning(
                                "Transient Telegram send error to %s (retry %d): %s",
                                chat_id,
                                attempt + 1,
                                exc,
                            )
                            await asyncio.sleep(1.5 * (attempt + 1))
                            continue
                        logger.warning("Failed sending Telegram message to %s: %s", chat_id, exc)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Failed sending Telegram message to %s: %s", chat_id, exc)
                        break

    async def _broadcast_photo(
        self,
        context: ContextTypes.DEFAULT_TYPE,
        photo_bytes: bytes,
        caption: str,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> bool:
        """Send rendered chart card PNG with HTML caption to all allowed users."""
        safe_caption = caption[:1020]
        sent_any = False
        for chat_id in self.settings.telegram_allowed_user_ids:
            for attempt in range(3):
                try:
                    await context.bot.send_photo(
                        chat_id=chat_id,
                        photo=io.BytesIO(photo_bytes),
                        caption=safe_caption,
                        reply_markup=reply_markup,
                        parse_mode=ParseMode.HTML,
                    )
                    sent_any = True
                    break
                except (TimedOut, NetworkError) as exc:
                    if attempt < 2:
                        logger.warning(
                            "Transient Telegram photo send error to %s (retry %d): %s",
                            chat_id,
                            attempt + 1,
                            exc,
                        )
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    logger.warning("Failed sending Telegram photo to %s: %s", chat_id, exc)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed sending Telegram photo to %s: %s", chat_id, exc)
                    break
        return sent_any

    async def _safe_answer(
        self,
        query: CallbackQuery,
        text: str | None = None,
        show_alert: bool = False,
    ) -> None:
        """Answer a Telegram callback query without letting transient timeouts abort the action."""
        try:
            await query.answer(text, show_alert=show_alert)
        except (TimedOut, NetworkError, BadRequest) as exc:
            logger.warning("Callback answer skipped (%s): %s", query.data, exc)

    @staticmethod
    def _format_money(amount: float, currency: str = "USD", signed: bool = False) -> str:
        """Format account currency values dynamically (e.g., IDR -> Rp 1,551,503, USD -> $1,551.50)."""
        ccy = (currency or "USD").strip().upper()
        sign = ""
        if signed:
            sign = "+" if amount >= 0 else "-"
        elif amount < 0:
            sign = "-"
        mag = abs(amount)
        if ccy == "IDR":
            return f"{sign}Rp {mag:,.0f}"
        if ccy == "USD":
            return f"{sign}${mag:,.2f}"
        return f"{sign}{mag:,.2f} {ccy}"

    def _resolve_account_currency(self, state: EaState | None = None) -> str:
        """Return live Exness account currency from state snapshot (cached in runtime)."""
        st = state if state is not None else self.bridge.read_ea_state()
        if st is not None and st.currency:
            self.runtime.account_currency = st.currency.strip().upper()
        return self.runtime.account_currency

    @staticmethod
    def _meter_bar(ratio: float, width: int = 8) -> str:
        clamped = max(0.0, min(1.0, ratio))
        filled = int(round(clamped * width))
        return ("▓" * filled) + ("░" * (width - filled))

    @staticmethod
    def _bias_badge(bias: str) -> str:
        if bias == "BULLISH":
            return "▲ BULLISH"
        if bias == "BEARISH":
            return "▼ BEARISH"
        return "◇ NEUTRAL"

    def _format_status(self, state: EaState | None) -> str:
        session = evaluate_session()
        kz_tag = "◉ KILLZONE" if session.in_killzone else f"○ {html.escape(session.session_name)}"
        filter_tag = "KillZone" if self.settings.require_killzone else "24/5"
        mode_icon = {"auto": "■ AUTO", "confirm": "◇ CONFIRM", "pause": "▫ PAUSE"}.get(
            self.runtime.mode, self.runtime.mode.upper()
        )
        if state is None:
            return (
                "<code>┌──────────────────────────┐</code>\n"
                "<code>│</code>  <b>EA-LEARNINGX · STATUS</b>   <code>│</code>\n"
                "<code>└──────────────────────────┘</code>\n"
                f"<b>MODE</b>     <code>{mode_icon}</code> · <code>{filter_tag}</code>\n"
                f"<b>SESSION</b>  <code>{kz_tag}</code>\n\n"
                "<blockquote><i>MT5 offline. Open Exness MT5 &amp; attach EA_LearningX_Gold.</i></blockquote>"
            )

        age = int(time.time()) - state.updated_at_unix
        flags = []
        if state.paused:
            flags.append("▫ PAUSED")
        if state.daily_halt:
            flags.append("× DAILY_HALT")
        if state.hmr_blackout:
            flags.append("× HMR_BLACKOUT")
        flag_str = " · ".join(flags) if flags else "◉ ACTIVE"
        stale_warn = "  <i>(stale)</i>" if age > 60 else ""
        pnl_dir = "▲" if state.daily_pnl_usd >= 0 else "▼"
        ccy = self._resolve_account_currency(state)

        lines = [
            "<code>┌──────────────────────────┐</code>",
            f"<code>│</code> <b>LIVE STATUS</b> · <code>{html.escape(state.symbol):<10}</code> <code>│</code>",
            "<code>└──────────────────────────┘</code>",
            f"<b>MODE</b>     <code>{mode_icon}</code>  │  <code>{flag_str}</code>",
            f"<b>SYNC</b>     <code>{age}s ago</code>{stale_warn}  │  <code>{kz_tag}</code>",
            "",
            f"<b>QUOTE</b>    <code>{state.bid:.2f} / {state.ask:.2f}</code>  <i>(sp ${state.spread_usd:.2f})</i>",
            f"<b>BALANCE</b>  <code>{self._format_money(state.balance, ccy)}</code>",
            f"<b>EQUITY</b>   <code>{self._format_money(state.equity, ccy)}</code>  <i>(free {self._format_money(state.free_margin, ccy)})</i>",
            f"<b>DAY PNL</b>  {pnl_dir} <b><code>{self._format_money(state.daily_pnl_usd, ccy, signed=True)}</code></b>",
            "",
            f"<b>◈ OPEN POSITIONS ({len(state.positions)}/4)</b>",
        ]
        if not state.positions:
            lines.append("   <code>─ Flat (no open risk)</code>")
        for p in state.positions:
            be_tag = " [BE ✓]" if p.be_applied else " [RISK]"
            hold_tag = " [KEPT]" if p.held else " [ML]"
            p_dir = "▲" if p.profit >= 0 else "▼"
            lines.append(
                f"   {p_dir} <code>#{p.ticket} {p.type} {p.volume:.2f} @ {p.open_price:.2f}</code>{hold_tag}\n"
                f"      <code>SL {p.sl:.2f} · TP {p.tp:.2f}</code> · <b>{self._format_money(p.profit, ccy, signed=True)}</b>{be_tag}"
            )

        if state.pending_orders:
            lines.append(f"\n<b>◈ PENDING ({len(state.pending_orders)})</b>")
            for o in state.pending_orders:
                lines.append(
                    f"   ▪ <code>#{o.ticket} {html.escape(o.type)} {o.volume:.2f} @ {o.price:.2f}</code>"
                )
        if self.runtime.last_report is not None:
            r = self.runtime.last_report
            lines.append(
                f"\n<blockquote><b>LAST AI:</b> {self._bias_badge(r.decision.bias)} · <code>{html.escape(r.decision.order_intent)}</code> "
                f"({r.confluence_score}/5) — <i>{html.escape(r.validation_note[:70])}</i></blockquote>"
            )
        return "\n".join(lines)

    def _format_analysis_caption(
        self,
        report: AnalysisReport,
        badge: str,
        ml_prediction: MlPrediction | None = None,
    ) -> str:
        """Monochrome compact HTML card (fits Telegram 1024-char caption cleanly)."""
        d = report.decision
        s = report.signal
        sess_txt = html.escape(report.session_status.session_name if report.session_status else "UNKNOWN")
        conf_bar = self._meter_bar(d.confidence, 8)
        score_bar = self._meter_bar(report.confluence_score / 5.0, 5)
        bias_badge = self._bias_badge(d.bias)
        exec_badge = "✓ ALLOWED" if s.trade_allowed else "× WAIT"

        lines = [
            f"<b>{html.escape(badge)}</b>",
            "──────────────────",
            f"{bias_badge}  ·  <code>{html.escape(d.order_intent)}</code>  (<code>{exec_badge}</code>)",
            f"<b>CONF</b>     <code>{conf_bar}</code> <b>{d.confidence:.0%}</b>  |  <b>SCORE</b> <code>{score_bar}</code> <b>{report.confluence_score}/5</b>",
            f"<b>SESSION</b>  <code>{sess_txt}</code>  |  <b>SENT</b> <code>{d.news_sentiment_score:+.2f}</code>",
        ]
        if ml_prediction is not None:
            p = ml_prediction
            ea_state = self.bridge.read_ea_state()
            est_lot, eq_mult = self.settings.estimate_scaled_lot(p.lot_scale, ea_state.equity if ea_state else None)
            lot_part = f" · <b>LOT</b> <code>{est_lot:.2f}</code> <i>({eq_mult:.2f}x)</i>" if p.order_intent != "NONE" else ""
            lines.append(
                f"<b>ENGINE</b>   <code>{p.mode} · {p.order_intent}</code> · L<code>{p.prob_long:.0%}</code>/S<code>{p.prob_short:.0%}</code> (th<code>{p.threshold:.0%}</code>){lot_part}"
            )
        if d.order_intent != "NONE":
            entry_txt = f"{d.limit_price:.2f}" if d.limit_price > 0 else "MARKET"
            lines.append(
                f"<b>SETUP</b>    <code>{entry_txt}</code>  |  <b>SL</b> <code>{d.sl_price:.2f}</code>  |  <b>TP</b> <code>{d.tp_price:.2f}</code>"
            )
        if report.smc_snapshot is not None:
            smc = report.smc_snapshot
            lines.append(
                f"<b>SMC</b>      H4 <code>{smc.h4.trend}</code> · H1 <code>{smc.h1.trend}</code> · M15 <code>{smc.m15.trend}</code> · P/D <code>{smc.h1.premium_discount_ratio:.2f}</code>"
            )
            macro_line = self._format_macro_line(smc)
            if macro_line:
                lines.append(macro_line)
        if report.hmr_blackout_active:
            lines.append(f"<b>HMR</b>      × <code>{html.escape(report.hmr_event_title or 'Active')}</code>")

        lines.append(f"\n<b>NOTE</b>  <i>{html.escape(report.validation_note[:120])}</i>")
        body_no_quote = "\n".join(lines)
        remaining = 960 - len(body_no_quote)
        if remaining > 40:
            raw_snippet = d.technical_summary.strip()
            if len(raw_snippet) > remaining - 30:
                raw_snippet = raw_snippet[: max(10, remaining - 33)] + "..."
            lines.append(
                f"<blockquote expandable><b>READ:</b> {html.escape(raw_snippet)}</blockquote>"
            )
        return "\n".join(lines)

    def _format_report(self, report: AnalysisReport, prefix: str = "") -> str:
        """Full monochrome HTML brief with expandable Macro/News/Technical sections."""
        d = report.decision
        s = report.signal
        sess_txt = html.escape(report.session_status.session_name if report.session_status else "UNKNOWN")
        conf_bar = self._meter_bar(d.confidence, 8)
        score_bar = self._meter_bar(report.confluence_score / 5.0, 5)
        exec_badge = "✓ ALLOWED" if s.trade_allowed else "× WAIT"

        lines = []
        if prefix:
            lines.append(f"<b>{html.escape(prefix)}</b>")
            lines.append("──────────────────")
        lines.extend([
            f"{self._bias_badge(d.bias)}  ·  <code>{html.escape(d.order_intent)}</code>  (<code>{exec_badge}</code>)",
            f"<b>CONFIDENCE</b>  <code>{conf_bar}</code> <b>{d.confidence:.0%}</b>",
            f"<b>CONFLUENCE</b>  <code>{score_bar}</code> <b>{report.confluence_score}/5</b>  |  <b>SENT</b> <code>{d.news_sentiment_score:+.2f}</code>",
            f"<b>SESSION</b>     <code>{sess_txt}</code>",
        ])
        if d.order_intent != "NONE":
            entry_txt = f"{d.limit_price:.2f}" if d.limit_price > 0 else "MARKET"
            lines.append(
                f"<b>ENTRY</b> <code>{entry_txt}</code>  |  <b>SL</b> <code>{d.sl_price:.2f}</code>  |  <b>TP</b> <code>{d.tp_price:.2f}</code>"
            )
        if report.smc_snapshot is not None:
            smc = report.smc_snapshot
            lines.append(
                f"<b>SMC</b>   H4 <code>{smc.h4.trend}({smc.h4.last_event})</code> · "
                f"H1 <code>{smc.h1.trend}({smc.h1.last_event})</code> · "
                f"M15 <code>{smc.m15.trend}</code> · P/D <code>{smc.h1.premium_discount_ratio:.2f}</code>"
            )
            macro_line = self._format_macro_line(smc)
            if macro_line:
                lines.append(macro_line)
        if report.hmr_blackout_active:
            lines.append(f"<b>HMR GUARD</b>  × BLACKOUT ({html.escape(report.hmr_event_title or '')})")

        lines.append(f"\n<b>Validation:</b> <i>{html.escape(report.validation_note)}</i>")
        lines.append(f"<blockquote expandable><b>Macro:</b> {html.escape(d.macro_summary)}</blockquote>")
        lines.append(f"<blockquote expandable><b>News Sentiment:</b> {html.escape(d.news_sentiment_summary)}</blockquote>")
        lines.append(f"<blockquote expandable><b>Technical:</b> {html.escape(d.technical_summary)}</blockquote>")
        if report.confluence_notes:
            notes_txt = "\n".join(f"▪ {html.escape(n)}" for n in report.confluence_notes)
            lines.append(f"<blockquote expandable><b>Checklist:</b>\n{notes_txt}</blockquote>")
        if report.grounded_sources:
            lines.append(f"<b>Sources:</b> <i>{html.escape(', '.join(report.grounded_sources[:3]))}</i>")
        return "\n".join(lines)

    def _analysis_keyboard(self, pending_signal_id: str | None = None) -> InlineKeyboardMarkup:
        rows: list[list[InlineKeyboardButton]] = []
        if pending_signal_id:
            rows.append([
                InlineKeyboardButton("✓ Approve & Execute", callback_data=f"approve:{pending_signal_id}"),
                InlineKeyboardButton("× Reject", callback_data=f"reject:{pending_signal_id}"),
            ])
        rows.append([
            InlineKeyboardButton("▪ Full Brief", callback_data="menu:brief"),
            InlineKeyboardButton("▪ SMC Levels", callback_data="menu:smc_levels"),
        ])
        rows.append([
            InlineKeyboardButton("↻ Re-Analyze", callback_data="menu:analyze"),
            InlineKeyboardButton("▪ Status", callback_data="menu:status"),
            InlineKeyboardButton("■ Panel", callback_data="menu:panel"),
        ])
        return InlineKeyboardMarkup(rows)

    def _format_menu_text(self) -> str:
        mode_map = {"auto": "◉ AUTO", "confirm": "◇ CONFIRM", "pause": "○ PAUSED"}
        mode_badge = mode_map.get(self.runtime.mode, self.runtime.mode.upper())
        strat_label = "Intraday Mode · B2"
        if self.ml_runner is not None:
            ver_tag = (
                "✓ VERIFIED"
                if self.ml_runner.is_mode_verified(self.runtime.strategy_mode)
                else "× UNVERIFIED"
            )
        else:
            ver_tag = "○ OFFLINE"
        hours = "◉ KillZone" if self.settings.require_killzone else "○ 24/5"
        sess = evaluate_session()
        state = self.bridge.read_ea_state()
        sym_txt = html.escape(state.symbol if state is not None else self.settings.mt5_symbol)
        if state is None:
            mt5_txt = "○ Offline"
            live_ticker = "<blockquote><i>MT5 terminal not connected</i></blockquote>"
        else:
            age = int(time.time()) - state.updated_at_unix
            mt5_txt = "◉ Live" if age <= 60 and not state.paused else ("▫ Paused" if age <= 60 else "× Stale")
            ccy = self._resolve_account_currency(state)
            pnl_dir = "▲" if state.daily_pnl_usd >= 0 else "▼"
            live_ticker = (
                "<blockquote>"
                f"<b>QUOTE</b> <code>{state.bid:.2f}</code>  │  <b>EQ</b> <code>{self._format_money(state.equity, ccy)}</code>\n"
                f"<b>DAY</b>   {pnl_dir} <code>{self._format_money(state.daily_pnl_usd, ccy, signed=True)}</code>  │  "
                f"<b>OPEN</b> <code>{len(state.positions)}/4</code>"
                "</blockquote>"
            )
        return (
            "<code>┌──────────────────────────┐</code>\n"
            f"<code>│</code> <b>EA-LEARNINGX</b> · <code>{sym_txt:<9}</code> <code>│</code>\n"
            "<code>└──────────────────────────┘</code>\n"
            f"{live_ticker}\n"
            f"<b>MODE</b>      <code>{mode_badge}</code>  │  <b>MT5</b> <code>{mt5_txt}</code>\n"
            f"<b>STRATEGY</b>  <code>{strat_label}</code>  <i>({ver_tag})</i>\n"
            f"<b>SESSION</b>   <code>{html.escape(sess.session_name)}</code>  │  <code>{hours}</code>"
        )

    def _build_menu_keyboard(self) -> InlineKeyboardMarkup:
        def _mode_label(mode_val: ExecutionMode, label: str) -> str:
            return f"[■ {label}]" if self.runtime.mode == mode_val else label

        def _strat_label(strat_val: StrategyMode, label: str) -> str:
            return f"[■ {label}]" if self.runtime.strategy_mode == strat_val else label

        kz_label = "◐ KillZone: ON" if self.settings.require_killzone else "○ Hours: 24/5"
        alerts_label = "◉ Alerts: ON" if self.runtime.trade_alerts_enabled else "○ Alerts: OFF"
        auto_2x_label = "🎯 2x Auto-Pause: ON" if self.runtime.weekly_auto_pause_at_2x else "○ 2x Auto-Pause: OFF"
        return InlineKeyboardMarkup([
            [
                InlineKeyboardButton(_mode_label("auto", "Auto"), callback_data="menu:mode:auto"),
                InlineKeyboardButton(_mode_label("confirm", "Confirm"), callback_data="menu:mode:confirm"),
                InlineKeyboardButton(_mode_label("pause", "Stop"), callback_data="menu:mode:pause"),
            ],
            [
                InlineKeyboardButton(_strat_label("INTRADAY_MODE", "Intraday Mode"), callback_data="strategy:INTRADAY_MODE"),
            ],
            [
                InlineKeyboardButton("◈ Status", callback_data="menu:status"),
                InlineKeyboardButton("◈ SMC Chart", callback_data="menu:smc"),
                InlineKeyboardButton("◈ Stats", callback_data="menu:stats"),
            ],
            [
                InlineKeyboardButton("▸ Analyze Now", callback_data="menu:analyze"),
                InlineKeyboardButton("◈ News Plan", callback_data="menu:news"),
                InlineKeyboardButton("◈ ML Models", callback_data="menu:ml_models"),
            ],
            [
                InlineKeyboardButton(kz_label, callback_data="menu:toggle_kz"),
                InlineKeyboardButton(alerts_label, callback_data="menu:toggle_alerts"),
                InlineKeyboardButton(auto_2x_label, callback_data="menu:toggle_auto_pause_2x"),
            ],
            [
                InlineKeyboardButton("▪ Move BE", callback_data="menu:be"),
                InlineKeyboardButton("↻ Retrain ML", callback_data="ml:retrain"),
                InlineKeyboardButton("× Close All", callback_data="menu:close_all"),
            ],
        ])

    def _weekly_2x_keyboard(self, auto_paused: bool) -> InlineKeyboardMarkup:
        if auto_paused:
            return InlineKeyboardMarkup([
                [
                    InlineKeyboardButton("▶ Resume Chasing", callback_data="menu:mode:auto"),
                    InlineKeyboardButton("◈ Stats", callback_data="menu:stats"),
                ],
            ])
        return InlineKeyboardMarkup([
            [
                InlineKeyboardButton("⏸ Pause for Week", callback_data="menu:mode:pause"),
                InlineKeyboardButton("▶ Keep Chasing", callback_data="menu:keep_chasing"),
            ],
            [InlineKeyboardButton("◈ Stats", callback_data="menu:stats")],
        ])

    def _format_ml_models_html(self) -> str:
        ccy = self._resolve_account_currency()
        kz_floor = self.settings.ml_killzone_threshold_floor
        boost = self.settings.ml_off_killzone_threshold_boost
        ea_state = self.bridge.read_ea_state()
        eq_mult = self.settings.compute_equity_lot_multiplier(ea_state.equity if ea_state else None)
        lot_lo = self.settings.ml_cent_lot_min * eq_mult
        lot_hi = min(self.settings.ml_lot_hard_cap, self.settings.ml_cent_lot_max * eq_mult)
        lines = [
            "<code>┌──────────────────────────┐</code>",
            "<code>│</code>  <b>ML MODELS · V3+B2</b>       <code>│</code>",
            "<code>└──────────────────────────┘</code>",
            f"<b>ACTIVE</b>  <code>{self.runtime.strategy_mode} (V3 SMC + B2 · {lot_lo:.2f}-{lot_hi:.2f} · {eq_mult:.2f}x)</code>",
        ]
        for mode_name in ("INTRADAY_MODE",):
            bundle = (
                self.ml_runner.get_bundle(mode_name)  # type: ignore[arg-type]
                if self.ml_runner is not None
                else load_bundle(mode_name, self.settings.ml_models_dir)  # type: ignore[arg-type]
            )
            tag = "■" if mode_name == self.runtime.strategy_mode else "▫"
            if bundle is None:
                lines.append(f"\n{tag} <b>{mode_name}</b>  <i>Not trained</i>")
                continue
            m = bundle.metrics
            ver_badge = "✓ VERIFIED" if m.verified_for_live else "× UNVERIFIED"
            wr_bar = self._meter_bar(m.oos_win_rate, 8)
            th_kz = max(m.chosen_threshold, kz_floor)
            th_off = round(min(0.95, th_kz + boost), 2)
            lines.append(
                f"\n{tag} <b>{mode_name}</b>  <code>{ver_badge}</code>\n"
                f"   <code>{wr_bar}</code> <b>{m.oos_win_rate * 100:.1f}%</b> · <code>{m.oos_trades}T</code> · <b>PF {m.oos_profit_factor:.2f}</b>\n"
                f"   Net <code>{self._format_money(m.oos_net_pnl_usd, ccy, signed=True)}</code> · Th <code>{th_kz:.2f}/{th_off:.2f}</code>"
            )
            if m.fail_reason:
                lines.append(f"   <i>{html.escape(m.fail_reason)}</i>")
        if self.runtime.last_ml_prediction is not None:
            p = self.runtime.last_ml_prediction
            lines.append(
                f"\n<blockquote><b>LAST BAR:</b> <code>{p.timeframe} · HMM {p.regime} · {p.order_intent}</code> "
                f"(L {p.prob_long:.0%} / S {p.prob_short:.0%})</blockquote>"
            )
        return "\n".join(lines)

    def _ml_models_keyboard(self) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup([
            [
                InlineKeyboardButton("■ Intraday Mode", callback_data="strategy:INTRADAY_MODE"),
            ],
            [
                InlineKeyboardButton("↻ Retrain Active ML", callback_data="ml:retrain"),
                InlineKeyboardButton("◄ Back to Panel", callback_data="menu:panel"),
            ],
        ])

    async def _edit_or_reply(
        self,
        query: CallbackQuery,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> None:
        """Update dashboard view in-place when on a text card; reply cleanly when on a photo card."""
        if query.message is not None and getattr(query.message, "photo", None):
            await query.message.reply_text(text, reply_markup=reply_markup, parse_mode=ParseMode.HTML)
            return
        try:
            await query.edit_message_text(text, reply_markup=reply_markup, parse_mode=ParseMode.HTML)
        except BadRequest as exc:
            if "message is not modified" in str(exc).lower():
                return
            if query.message is not None:
                await query.message.reply_text(text, reply_markup=reply_markup, parse_mode=ParseMode.HTML)

    async def _edit_menu_safely(self, query: CallbackQuery, unchanged_notice: str) -> None:
        """Edit the inline control panel, ignoring no-op edits with clear user feedback."""
        try:
            await query.edit_message_text(
                self._format_menu_text(),
                reply_markup=self._build_menu_keyboard(),
                parse_mode=ParseMode.HTML,
            )
        except BadRequest as exc:
            if "message is not modified" in str(exc).lower():
                if query.message is not None:
                    await query.message.reply_text(unchanged_notice, parse_mode=ParseMode.HTML)
                return
            raise

    def _resolve_account_id(self) -> str:
        if (
            self.ml_runner is not None
            and hasattr(self.ml_runner, "mt5_feed")
            and hasattr(self.ml_runner.mt5_feed, "get_account_login")
        ):
            try:
                acct = str(self.ml_runner.mt5_feed.get_account_login() or "")
                if acct:
                    self.runtime.account_id = acct
            except Exception:  # noqa: BLE001
                pass
        return self.runtime.account_id

    def _known_stats_accounts(self) -> list[str]:
        accounts = self.journal.list_accounts()
        cur = self._resolve_account_id()
        if cur and cur not in accounts:
            accounts = [cur, *accounts]
        return accounts

    def _reconcile_journal_from_mt5(self) -> int:
        """Sync full MT5 deal history into SQLite so >7-day or split closes never drift."""
        if self.ml_runner is None or not hasattr(self.ml_runner, "mt5_feed"):
            return 0
        try:
            mt5_feed = self.ml_runner.mt5_feed
            acct_id = self._resolve_account_id()
            deals, mt5_active = mt5_feed.fetch_closed_deals()
            if not deals:
                return 0
            state = self.bridge.read_ea_state()
            active = set(mt5_active)
            if state is not None:
                active.update(p.ticket for p in state.positions)
            self.journal.sync_closed_deals(
                mt5_feed.symbol, deals, active_tickets=active, account_id=acct_id
            )
            return len(deals)
        except Exception as exc:
            logger.debug("MT5 journal reconciliation skipped: %s", exc)
            return 0

    def _format_stats_html(self, account_id: str | None = None) -> str:
        st = self.journal.get_stats(source="EA", account_id=account_id)
        man = self.journal.get_stats(source="MANUAL", account_id=account_id)
        ccy = self._resolve_account_currency()
        if account_id is None:
            accts = self._known_stats_accounts()
            scope_label = f"ALL ACCOUNTS ({len(accts)})" if len(accts) > 1 else "ALL ACCOUNTS"
        else:
            cur = self._resolve_account_id()
            scope_label = f"#{account_id} (active)" if (cur and account_id == cur) else f"#{account_id}"
        wr_bar = self._meter_bar(st.win_rate_pct / 100.0, 10)
        pnl_dir = "▲" if st.net_realized_pnl >= 0 else "▼"
        pf_txt = "∞" if st.profit_factor >= 99.0 else f"{st.profit_factor:.2f}"
        open_now = max(0, st.trades_opened - st.trades_closed)
        slip_txt = f" · slip <code>${st.avg_slippage_usd:.2f}</code>" if st.avg_slippage_usd > 0 else ""
        lines = [
            "<code>┌──────────────────────────┐</code>",
            "<code>│</code>  <b>PERFORMANCE JOURNAL</b>     <code>│</code>",
            "<code>└──────────────────────────┘</code>",
            f"<b>SCOPE</b>     <code>{html.escape(scope_label)}</code>",
            f"<b>WIN RATE</b>  <code>{wr_bar}</code> <b>{st.win_rate_pct:.1f}%</b>",
            f"<b>RECORD</b>    <code>{st.wins}W / {st.losses}L</code>  │  <b>PF</b> <code>{pf_txt}</code>",
            f"<b>SIDES</b>     <code>{st.buy_wins}W/{st.buy_losses}L</code> BUY · <code>{st.sell_wins}W/{st.sell_losses}L</code> SELL",
            f"<b>REALIZED</b>  {pnl_dir} <b><code>{self._format_money(st.net_realized_pnl, ccy, signed=True)}</code></b>",
            "──────────────────",
            f"<b>TRADES</b>    <code>{st.trades_closed}</code> closed · <code>{open_now}</code> open · <code>{st.be_triggered_count}</code> BE{slip_txt}",
        ]
        if man.trades_closed > 0:
            man_pf = "∞" if man.profit_factor >= 99.0 else f"{man.profit_factor:.2f}"
            man_dir = "▲" if man.net_realized_pnl >= 0 else "▼"
            comb_pnl = st.net_realized_pnl + man.net_realized_pnl
            comb_dir = "▲" if comb_pnl >= 0 else "▼"
            lines.append(
                f"<b>MANUAL</b>    <code>{man.wins}W/{man.losses}L ({man.win_rate_pct:.1f}%)</code> · <b>PF</b> <code>{man_pf}</code> · {man_dir} <code>{self._format_money(man.net_realized_pnl, ccy, signed=True)}</code>"
            )
            lines.append(
                f"<b>COMBINED</b>  {comb_dir} <code>{self._format_money(comb_pnl, ccy, signed=True)}</code>"
            )
        lines.append(f"<b>SIGNALS</b>   <code>{st.total_analyses}</code> logged · <code>{st.actionable_signals}</code> setups")
        return "\n".join(lines)

    def _status_keyboard(self, state: EaState | None = None) -> InlineKeyboardMarkup:
        rows: list[list[InlineKeyboardButton]] = []
        if state is not None and state.daily_halt:
            rows.append([
                InlineKeyboardButton("⚠ Unlock Daily Halt", callback_data="menu:unlock_halt"),
            ])
        if state is not None and state.positions:
            for p in state.positions[:4]:
                if p.held:
                    rows.append([
                        InlineKeyboardButton(
                            f"□ Release #{p.ticket}",
                            callback_data=f"unhold:{p.ticket}",
                        )
                    ])
                else:
                    rows.append([
                        InlineKeyboardButton(
                            f"■ Keep #{p.ticket} (Hold Safe)",
                            callback_data=f"hold:{p.ticket}",
                        )
                    ])
        rows.extend([
            [
                InlineKeyboardButton("↻ Refresh", callback_data="menu:status"),
                InlineKeyboardButton("◈ SMC Chart", callback_data="menu:smc"),
            ],
            [
                InlineKeyboardButton("▪ Move BE", callback_data="menu:be"),
                InlineKeyboardButton("◄ Back to Panel", callback_data="menu:panel"),
            ],
        ])
        return InlineKeyboardMarkup(rows)

    def _smc_keyboard(self) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup([
            [
                InlineKeyboardButton("↻ Refresh SMC", callback_data="menu:smc"),
                InlineKeyboardButton("▸ Analyze Now", callback_data="menu:analyze"),
            ],
            [
                InlineKeyboardButton("◈ Status", callback_data="menu:status"),
                InlineKeyboardButton("■ Panel", callback_data="menu:panel"),
            ],
        ])

    def _stats_keyboard(self, selected_account: str | None = None) -> InlineKeyboardMarkup:
        rows: list[list[InlineKeyboardButton]] = []
        accounts = self._known_stats_accounts()
        if accounts:
            all_lbl = "● All Accounts" if selected_account is None else "All Accounts"
            scope_btns = [InlineKeyboardButton(all_lbl, callback_data="stats:all")]
            for acct in accounts:
                lbl = f"● #{acct}" if selected_account == acct else f"#{acct}"
                scope_btns.append(InlineKeyboardButton(lbl, callback_data=f"stats:acct:{acct}"))
            for i in range(0, len(scope_btns), 2):
                rows.append(scope_btns[i : i + 2])
        refresh_cb = "stats:all" if selected_account is None else f"stats:acct:{selected_account}"
        rows.append([
            InlineKeyboardButton("↻ Refresh", callback_data=refresh_cb),
            InlineKeyboardButton("◈ Status", callback_data="menu:status"),
            InlineKeyboardButton("◄ Panel", callback_data="menu:panel"),
        ])
        return InlineKeyboardMarkup(rows)

    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.message is not None
        await asyncio.to_thread(self._reconcile_journal_from_mt5)
        await update.message.reply_text(
            self._format_menu_text(),
            reply_markup=self._build_menu_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        state = self.bridge.read_ea_state()
        assert update.message is not None
        await asyncio.to_thread(self._reconcile_journal_from_mt5)
        await update.message.reply_text(
            self._format_status(state),
            reply_markup=self._status_keyboard(state),
            parse_mode=ParseMode.HTML,
        )

    def _fetch_d1_bars_safe(self) -> list[OhlcvBar] | None:
        if self.ml_runner is None:
            return None
        try:
            df = self.ml_runner.mt5_feed.fetch_closed_bars("D1", 70)
            bars = df_to_ohlcv_bars(df)
            return bars if bars else None
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _format_macro_line(smc: SmcSnapshot) -> str:
        m = smc.macro
        if m is None:
            return ""
        d1_part = f"D1 <code>{m.d1_trend}</code> · " if smc.d1 is not None else ""
        sweeps: list[str] = []
        if m.h4_second_bottom:
            sweeps.append("2ndBtm ✓")
        if m.h4_second_top:
            sweeps.append("2ndTop ✓")
        sw_part = f" · <code>{' '.join(sweeps)}</code>" if sweeps else ""
        return f"<b>MACRO</b>    {d1_part}H4 <code>{m.h4_trend}</code> · OTE <code>{m.h4_ote_side}</code>{sw_part}"

    async def _send_smc_card(self, chat_id: int, context: ContextTypes.DEFAULT_TYPE) -> None:
        session = evaluate_session()
        market = self.bridge.read_market_context()
        if market is None or not market.h1_bars:
            await context.bot.send_message(
                chat_id=chat_id,
                text=(
                    f"🧱 <b>SMC Structure</b>\n"
                    f"🧭 <b>Session:</b> <code>{html.escape(session.session_name)}</code> ({html.escape(session.reason)})\n\n"
                    "⚠️ <i>No market_context.json bars exported yet by MT5 EA.</i>"
                ),
                reply_markup=self._smc_keyboard(),
                parse_mode=ParseMode.HTML,
            )
            return

        d1_bars = await asyncio.to_thread(self._fetch_d1_bars_safe)
        smc = build_smc_snapshot(market, d1_bars=d1_bars)
        chart_png = await asyncio.to_thread(render_analysis_chart, market, None, smc, None)
        smc_summary = html.escape(format_smc_summary(smc))
        if len(smc_summary) > 780:
            smc_summary = smc_summary[:777] + "..."
        macro_line = self._format_macro_line(smc)
        macro_block = f"{macro_line}\n" if macro_line else ""
        caption = (
            f"<b>■ XAUUSD SMC MAP</b>  ·  <code>{html.escape(session.session_name)}</code>\n"
            f"──────────────────\n"
            f"H4 <b>{smc.h4.trend}</b> · H1 <b>{smc.h1.trend}</b> · M15 <b>{smc.m15.trend}</b> · P/D <code>{smc.h1.premium_discount_ratio:.2f}</code>\n"
            f"{macro_block}"
            f"<blockquote expandable>{smc_summary}</blockquote>"
        )
        if chart_png is not None:
            await context.bot.send_photo(
                chat_id=chat_id,
                photo=io.BytesIO(chart_png),
                caption=caption,
                reply_markup=self._smc_keyboard(),
                parse_mode=ParseMode.HTML,
            )
            return
        await context.bot.send_message(
            chat_id=chat_id,
            text=caption,
            reply_markup=self._smc_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_smc(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.message is not None
        await self._send_smc_card(update.message.chat_id, context)

    async def cmd_stats(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.message is not None
        await asyncio.to_thread(self._reconcile_journal_from_mt5)
        await update.message.reply_text(
            self._format_stats_html(),
            reply_markup=self._stats_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    def _build_weekly_audit_report(
        self,
        save_markdown: bool = False,
        now_utc: datetime | None = None,
    ) -> str:
        ref_date = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc).date()
        start_d, end_d = default_audit_window(ref_date)
        bdir = getattr(self.bridge, "bridge_dir", None)
        ea_state_path = (Path(bdir) / "ea_state.json") if bdir is not None else None
        if ea_state_path is not None and not ea_state_path.exists():
            ea_state_path = None
        models_dir = getattr(self.settings, "ml_models_dir", None)
        logs_dir = PROJECT_ROOT / "logs"
        acct_id = self._resolve_account_id() or None

        if save_markdown:
            try:
                md_text = generate_weekly_report(
                    db_path=self.settings.journal_db_path,
                    start_date=start_d,
                    end_date=end_d,
                    models_dir=models_dir,
                    logs_dir=logs_dir,
                    ea_state_path=ea_state_path,
                    account_id=acct_id,
                )
                out_dir = self.settings.journal_db_path.parent / "weekly_audits"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_file = out_dir / f"audit_{start_d.isoformat()}_to_{end_d.isoformat()}.md"
                tmp = out_file.with_suffix(f".tmp.{os.getpid()}")
                tmp.write_text(md_text, encoding="utf-8")
                os.replace(tmp, out_file)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed saving weekly audit markdown: %s", exc)

        return format_weekly_audit_html(
            db_path=self.settings.journal_db_path,
            start_date=start_d,
            end_date=end_d,
            currency=self.runtime.account_currency,
            models_dir=models_dir,
            logs_dir=logs_dir,
            ea_state_path=ea_state_path,
            account_id=acct_id,
        )

    async def cmd_audit(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.message is not None
        await asyncio.to_thread(self._reconcile_journal_from_mt5)
        msg = await asyncio.to_thread(self._build_weekly_audit_report, False)
        await update.message.reply_text(
            msg,
            reply_markup=self._stats_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    async def scheduled_weekly_audit_job(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Broadcast Saturday morning weekly performance scorecard to Telegram and archive markdown."""
        if not self.settings.weekly_audit_enabled or not self.settings.telegram_allowed_user_ids:
            return
        await asyncio.to_thread(self._reconcile_journal_from_mt5)
        msg = await asyncio.to_thread(self._build_weekly_audit_report, True)
        await self._broadcast(context, msg, reply_markup=self._build_menu_keyboard())

    async def _send_news_plan(self, chat_id: int, context: ContextTypes.DEFAULT_TYPE) -> None:
        events = []
        if self.ml_runner is not None and hasattr(self.ml_runner, "feeds"):
            events = await self.ml_runner.feeds.fetch_economic_calendar()
        else:
            events = await self.analyst.feeds.fetch_economic_calendar()
        cl = find_next_news_cluster(events, datetime.now(timezone.utc))
        if cl is None:
            await context.bot.send_message(
                chat_id=chat_id,
                text="▫ No upcoming High-Impact USD news events found in this week's ForexFactory calendar.",
                reply_markup=self._build_menu_keyboard(),
            )
            return
        mkt = self.bridge.read_market_context()
        smc_txt = format_smc_summary(build_smc_snapshot(mkt)) if (mkt is not None and mkt.h1_bars) else ""
        msg = format_news_battle_plan_html(
            cl,
            smc_summary=smc_txt,
            hmr_pre_min=self.settings.hmr_pre_news_minutes,
            hmr_post_min=self.settings.hmr_post_news_minutes,
        )
        await context.bot.send_message(
            chat_id=chat_id,
            text=msg,
            reply_markup=self._build_menu_keyboard(),
            parse_mode=ParseMode.HTML,
        )

    async def cmd_news(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.message is not None
        await self._send_news_plan(update.message.chat_id, context)

    async def cmd_session(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.message is not None
        args = context.args or []
        if not args or args[0].lower() not in {"on", "off"}:
            await update.message.reply_text(
                f"Kill-Zone filter is currently: {'ON' if self.settings.require_killzone else 'OFF'}\n"
                "Usage: /session on | /session off"
            )
            return
        self.settings.require_killzone = args[0].lower() == "on"
        self._save_runtime_state()
        await update.message.reply_text(
            f"Kill-Zone filter set to: {'ON (London/NY only)' if self.settings.require_killzone else 'OFF (24/5 allowed)'}"
        )

    async def cmd_unlock_halt(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        cmd = self.bridge.send_command("UNLOCK_HALT")
        assert update.message is not None
        await update.message.reply_text(
            f"⚠ Sent <b>UNLOCK_HALT</b> to MT5 EA (<code>{cmd.command_id}</code>).",
            parse_mode=ParseMode.HTML,
        )

    async def cmd_mode(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.message is not None
        args = context.args or []
        if not args or args[0].lower() not in {"auto", "confirm", "pause"}:
            await update.message.reply_text(
                f"Current mode: {self.runtime.mode}\nUsage: /mode auto | /mode confirm | /mode pause"
            )
            return

        new_mode: ExecutionMode = args[0].lower()  # type: ignore[assignment]
        if (
            new_mode == "auto"
            and self.ml_runner is not None
            and not self.ml_runner.is_mode_verified(self.runtime.strategy_mode)
        ):
            self.runtime.mode = "confirm"
            self._save_runtime_state()
            self.bridge.send_command("RESUME")
            await update.message.reply_text(
                f"⚠️ AUTO blocked: {self.runtime.strategy_mode} ML bundle is unverified (PF < {self.settings.ml_min_profit_factor:.2f} or trades < {self.settings.ml_min_oos_trades}). Staying in CONFIRM."
            )
            return

        self.runtime.mode = new_mode
        self._save_runtime_state()
        if new_mode == "pause":
            self.bridge.send_command("PAUSE")
        else:
            self.bridge.send_command("RESUME")

        await update.message.reply_text(f"Execution mode updated to: {new_mode.upper()}")

    async def cmd_be(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        cmd = self.bridge.send_command("MOVE_BE_NOW")
        assert update.message is not None
        await asyncio.to_thread(self._reconcile_journal_from_mt5)
        await update.message.reply_text(f"Sent MOVE_BE_NOW command (id={cmd.command_id}).")

    async def cmd_cancel_pending(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        cmd = self.bridge.send_command("CANCEL_PENDING")
        assert update.message is not None
        await asyncio.to_thread(self._reconcile_journal_from_mt5)
        await update.message.reply_text(f"Sent CANCEL_PENDING command (id={cmd.command_id}).")

    async def cmd_close_all(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton("Confirm CLOSE ALL", callback_data="confirm_close_all"),
                InlineKeyboardButton("Cancel", callback_data="cancel_close_all"),
            ]
        ])
        assert update.message is not None
        await asyncio.to_thread(self._reconcile_journal_from_mt5)
        await update.message.reply_text(
            "Close all open EA-LearningX positions now?",
            reply_markup=keyboard,
        )

    async def _send_analysis_card(
        self,
        context: ContextTypes.DEFAULT_TYPE,
        report: AnalysisReport,
        market: MarketContext | None,
        header: str,
        pending_signal_id: str | None = None,
        ml_prediction: MlPrediction | None = None,
    ) -> None:
        kb = self._analysis_keyboard(pending_signal_id=pending_signal_id)
        if market is not None and len(market.h1_bars) >= 5:
            chart_png = await asyncio.to_thread(
                render_analysis_chart,
                market,
                report,
                None,
                ml_prediction,
            )
            if chart_png is not None:
                caption = self._format_analysis_caption(report, header, ml_prediction=ml_prediction)
                sent_photo = await self._broadcast_photo(
                    context,
                    photo_bytes=chart_png,
                    caption=caption,
                    reply_markup=kb,
                )
                if sent_photo:
                    return

        await self._broadcast(context, self._format_report(report, header), reply_markup=kb)

    async def _execute_analysis_cycle(self, context: ContextTypes.DEFAULT_TYPE, manual: bool) -> None:
        """Read-only Gemini macro & SMC briefing cycle; never writes execution signals."""
        session = evaluate_session()
        if not manual:
            if not session.market_open or session.session_name in {"DAILY_ROLLOVER", "FRIDAY_LATE_GUARD"}:
                logger.debug("Skipping scheduled analysis during market/rollover guard: %s", session.session_name)
                return
            if self.settings.require_killzone and not session.in_killzone:
                logger.debug("Skipping scheduled analysis outside killzone: %s", session.session_name)
                return

        market = self.bridge.read_market_context()
        ea_state = self.bridge.read_ea_state()
        d1_bars = await asyncio.to_thread(self._fetch_d1_bars_safe)

        try:
            report = await self.analyst.analyze(
                market=market,
                ea_state=ea_state,
                publish_allowed=False,
                d1_bars=d1_bars,
            )
            self.runtime.quota_alert_sent = False
        except Exception as exc:  # noqa: BLE001
            logger.exception("Analysis failed")
            if manual:
                await self._broadcast(context, f"⚠️ <b>Briefing failed:</b> <code>{html.escape(str(exc)[:220])}</code>")
            return

        self.runtime.last_report = report
        self.journal.record_analysis(report)
        ml_pred = self.runtime.last_ml_prediction
        if self.ml_runner is not None:
            try:
                ml_pred, _ = await asyncio.to_thread(
                    self.ml_runner.predict_mode,
                    self.runtime.strategy_mode,
                )
                self.runtime.last_ml_prediction = ml_pred
            except Exception as exc:  # noqa: BLE001
                logger.warning("Live ML snapshot during analysis failed: %s", exc)
        await self._send_analysis_card(
            context,
            report,
            market,
            f"■ {self.runtime.strategy_mode} + V3 SMC · BRIEF",
            ml_prediction=ml_pred,
        )

    async def _run_manual_analysis(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        try:
            await self._execute_analysis_cycle(context, manual=True)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Manual analysis failed: %s", exc)
            await self._broadcast(context, f"⚠️ <b>Analysis failed:</b> <code>{html.escape(str(exc))}</code>")

    async def cmd_analyze(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.message is not None
        progress_msg = await update.message.reply_text(
            "<i>▪ Analyzing XAUUSD (Gemini + SMC)...</i>",
            parse_mode=ParseMode.HTML,
        )
        await self._run_manual_analysis(context)
        try:
            await progress_msg.delete()
        except Exception:  # noqa: BLE001
            pass

    async def handle_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return

        query = update.callback_query
        assert query is not None
        data = query.data or ""

        if data.startswith("menu:mode:"):
            new_mode: ExecutionMode = data.split(":", 2)[2]  # type: ignore[assignment]
            if (
                new_mode == "auto"
                and self.ml_runner is not None
                and not self.ml_runner.is_mode_verified(self.runtime.strategy_mode)
            ):
                if self.runtime.mode == "auto":
                    self.runtime.mode = "confirm"
                    self._save_runtime_state()
                if self.runtime.mode != "pause":
                    self.bridge.send_command("RESUME")
                await self._safe_answer(query, "AUTO blocked: ML model unverified", show_alert=True)
                if query.message is not None:
                    await query.message.reply_text(
                        f"× <b>Cannot enable AUTO:</b> <code>{self.runtime.strategy_mode}</code> ML bundle is unverified "
                        f"(PF &lt; {self.settings.ml_min_profit_factor:.2f} or OOS trades &lt; {self.settings.ml_min_oos_trades}). Staying in <b>CONFIRM/PAUSE</b> — tap <b>Retrain ML</b> first.",
                        parse_mode=ParseMode.HTML,
                    )
                return

            already_selected = self.runtime.mode == new_mode
            self.runtime.mode = new_mode
            self._save_runtime_state()
            ea_cmd = "PAUSE" if new_mode == "pause" else "RESUME"
            self.bridge.send_command(ea_cmd)
            toast = (
                f"Already in {new_mode.upper()} mode ({ea_cmd} sent)"
                if already_selected
                else f"Mode updated to {new_mode.upper()}"
            )
            await self._safe_answer(query, toast)
            await self._edit_menu_safely(
                query,
                unchanged_notice=f"■ Mode is already <b>{new_mode.upper()}</b> (<code>{ea_cmd}</code> sent to MT5).",
            )
            return

        if data.startswith("strategy:"):
            raw_strat = data.split(":", 1)[1].strip().upper()
            if raw_strat == "M15_PRECISION":
                self.runtime.strategy_mode = "INTRADAY_MODE"
                self._save_runtime_state()
                await self._safe_answer(
                    query, "M15 Precision has been removed; using Intraday Mode"
                )
                await self._edit_menu_safely(
                    query,
                    unchanged_notice="■ M15 Precision was removed; active strategy is <b>Intraday Mode</b>.",
                )
                return
            if raw_strat not in {"INTRADAY_MODE", "M5_INTRADAY"}:
                await self._safe_answer(query, "Unknown strategy mode")
                return
            new_strat: StrategyMode = "INTRADAY_MODE"
            already_selected = self.runtime.strategy_mode == new_strat
            self.runtime.strategy_mode = new_strat
            self._save_runtime_state()
            downgraded = False
            if (
                self.runtime.mode == "auto"
                and self.ml_runner is not None
                and not self.ml_runner.is_mode_verified(new_strat)
            ):
                self.runtime.mode = "confirm"
                self._save_runtime_state()
                downgraded = True
            toast = (
                f"Already on {new_strat}"
                if already_selected
                else f"Strategy set to {new_strat}"
            )
            await self._safe_answer(query, toast)
            notice = f"■ Strategy switched to <b>{new_strat}</b>."
            if downgraded:
                notice += " × <i>Unverified bundle — downgraded execution to CONFIRM.</i>"
            await self._edit_menu_safely(query, unchanged_notice=notice)
            if downgraded and query.message is not None:
                await query.message.reply_text(notice, parse_mode=ParseMode.HTML)
            return

        if data == "menu:toggle_kz":
            self.settings.require_killzone = not self.settings.require_killzone
            self._save_runtime_state()
            hours = "KillZone Only" if self.settings.require_killzone else "Flexible (24/5)"
            await self._safe_answer(query, f"Hours: {hours}")
            await self._edit_menu_safely(query, unchanged_notice=f"▪ Hours: <b>{hours}</b>")
            return

        if data == "menu:toggle_alerts":
            self.runtime.trade_alerts_enabled = not self.runtime.trade_alerts_enabled
            self._save_runtime_state()
            state_lbl = "ON" if self.runtime.trade_alerts_enabled else "OFF"
            await self._safe_answer(query, f"Trade alerts: {state_lbl}")
            await self._edit_menu_safely(query, unchanged_notice=f"▪ Trade alerts: <b>{state_lbl}</b>")
            return

        if data == "menu:toggle_auto_pause_2x":
            self.runtime.weekly_auto_pause_at_2x = not self.runtime.weekly_auto_pause_at_2x
            self._save_runtime_state()
            state_lbl = "ON" if self.runtime.weekly_auto_pause_at_2x else "OFF"
            await self._safe_answer(query, f"2x Auto-Pause: {state_lbl}")
            await self._edit_menu_safely(query, unchanged_notice=f"🎯 2x Auto-Pause: <b>{state_lbl}</b>")
            return

        if data == "menu:keep_chasing":
            await self._safe_answer(query, "Continuing live trading")
            await self._edit_or_reply(
                query,
                f"▶ <b>Keep Chasing Confirmed</b> — EA remains in <code>{self.runtime.mode.upper()}</code> mode "
                "(<code>9%</code> per-trade risk cap &amp; <code>15%</code> peak-giveback halt remain active).",
                reply_markup=self._build_menu_keyboard(),
            )
            return

        await self._safe_answer(query)

        if data == "confirm_close_all":
            cmd = self.bridge.send_command("CLOSE_ALL")
            await query.edit_message_text(
                f"× <b>CLOSE_ALL</b> sent to MT5 EA (<code>{cmd.command_id}</code>).",
                parse_mode=ParseMode.HTML,
            )
            return
        if data == "cancel_close_all":
            await query.edit_message_text("▫ <b>CLOSE_ALL</b> cancelled.", parse_mode=ParseMode.HTML)
            return

        if data == "stats:all":
            await asyncio.to_thread(self._reconcile_journal_from_mt5)
            await self._edit_or_reply(
                query,
                self._format_stats_html(account_id=None),
                reply_markup=self._stats_keyboard(selected_account=None),
            )
            return
        if data.startswith("stats:acct:"):
            acct = data.split(":", 2)[2]
            await asyncio.to_thread(self._reconcile_journal_from_mt5)
            await self._edit_or_reply(
                query,
                self._format_stats_html(account_id=acct),
                reply_markup=self._stats_keyboard(selected_account=acct),
            )
            return

        if data.startswith("menu:"):
            action = data.split(":", 1)[1]
            assert query.message is not None
            if action == "panel":
                await self._edit_or_reply(
                    query,
                    self._format_menu_text(),
                    reply_markup=self._build_menu_keyboard(),
                )
                return
            if action == "unlock_halt":
                cmd = self.bridge.send_command("UNLOCK_HALT")
                await query.message.reply_text(
                    f"⚠ Sent <b>UNLOCK_HALT</b> to MT5 EA (<code>{cmd.command_id}</code>).",
                    parse_mode=ParseMode.HTML,
                )
                return
            if action == "news":
                await self._send_news_plan(query.message.chat_id, context)
                return
            if action == "status":
                st_live = self.bridge.read_ea_state()
                await self._edit_or_reply(
                    query,
                    self._format_status(st_live),
                    reply_markup=self._status_keyboard(st_live),
                )
                return
            if action == "smc":
                await self._send_smc_card(query.message.chat_id, context)
                return
            if action == "smc_levels":
                sess = evaluate_session()
                mkt = self.bridge.read_market_context()
                if mkt is None or not mkt.h1_bars:
                    await query.message.reply_text(
                        f"▪ <b>{html.escape(sess.session_name)}</b> — No MT5 bars exported yet.",
                        parse_mode=ParseMode.HTML,
                    )
                else:
                    d1_bars = await asyncio.to_thread(self._fetch_d1_bars_safe)
                    smc = build_smc_snapshot(mkt, d1_bars=d1_bars)
                    await query.message.reply_text(
                        f"<b>■ SMC LEVELS</b>  ·  <code>{html.escape(sess.session_name)}</code>\n"
                        f"──────────────────\n"
                        f"<blockquote expandable>{html.escape(format_smc_summary(smc))}</blockquote>",
                        reply_markup=self._smc_keyboard(),
                        parse_mode=ParseMode.HTML,
                    )
                return
            if action == "brief":
                if self.runtime.last_report is None:
                    await query.message.reply_text("▫ No analysis run cached yet. Tap <b>Analyze Now</b>.", parse_mode=ParseMode.HTML)
                else:
                    await query.message.reply_text(
                        self._format_report(self.runtime.last_report, "■ FULL AI & SMC BRIEF"),
                        reply_markup=self._analysis_keyboard(),
                        parse_mode=ParseMode.HTML,
                    )
                return
            if action == "stats":
                await asyncio.to_thread(self._reconcile_journal_from_mt5)
                await self._edit_or_reply(
                    query,
                    self._format_stats_html(),
                    reply_markup=self._stats_keyboard(),
                )
                return
            if action == "ml_models":
                await self._edit_or_reply(
                    query,
                    self._format_ml_models_html(),
                    reply_markup=self._ml_models_keyboard(),
                )
                return
            if action == "analyze":
                progress_msg = None
                try:
                    progress_msg = await query.message.reply_text(
                        "<i>▪ Analyzing XAUUSD (Gemini + SMC)...</i>",
                        parse_mode=ParseMode.HTML,
                    )
                except (TimedOut, NetworkError) as exc:
                    logger.warning("Progress message timed out; continuing analysis: %s", exc)
                await self._run_manual_analysis(context)
                if progress_msg is not None:
                    try:
                        await progress_msg.delete()
                    except Exception:  # noqa: BLE001
                        pass
                return
            if action == "be":
                cmd = self.bridge.send_command("MOVE_BE_NOW")
                await query.message.reply_text(
                    f"■ Sent <b>MOVE_BE_NOW</b> (<code>{cmd.command_id}</code>).",
                    parse_mode=ParseMode.HTML,
                )
                return
            if action == "close_all":
                kb = InlineKeyboardMarkup([[
                    InlineKeyboardButton("× Confirm CLOSE ALL", callback_data="confirm_close_all"),
                    InlineKeyboardButton("Cancel", callback_data="cancel_close_all"),
                ]])
                await query.message.reply_text(
                    "<b>Close all open EA-LearningX positions now?</b>",
                    reply_markup=kb,
                    parse_mode=ParseMode.HTML,
                )
                return

        if data.startswith("approve:"):
            sig_id = data.split(":", 1)[1]
            sig = self.runtime.pending_signals.pop(sig_id, None)
            if sig is None:
                await query.edit_message_reply_markup(reply_markup=self._analysis_keyboard())
                await query.message.reply_text(
                    f"▫ Signal <code>{html.escape(sig_id)}</code> already handled or expired.",
                    parse_mode=ParseMode.HTML,
                )
                return
            if int(time.time()) > sig.expires_at_unix:
                await query.edit_message_reply_markup(reply_markup=self._analysis_keyboard())
                await query.message.reply_text(
                    f"▫ Signal <code>{html.escape(sig_id)}</code> expired; not sent.",
                    parse_mode=ParseMode.HTML,
                )
                return
            approved_sig = sig.model_copy(
                update={
                    "signal_id": f"ml_app_{uuid.uuid4().hex[:8]}",
                    "generated_at_unix": int(time.time()),
                    "trade_allowed": True,
                }
            )
            self.bridge.write_signal(approved_sig)
            await query.edit_message_reply_markup(reply_markup=self._analysis_keyboard())
            await query.message.reply_text(
                f"✓ <b>Approved</b> <code>{html.escape(approved_sig.order_intent)}</code> (<code>{html.escape(approved_sig.signal_id)}</code>) → sent to MT5 EA.",
                parse_mode=ParseMode.HTML,
            )
            return

        if data.startswith("hold:") or data.startswith("unhold:"):
            is_hold = data.startswith("hold:")
            ticket_val = int(data.split(":", 1)[1])
            cmd = self.bridge.send_command("HOLD_TICKET" if is_hold else "UNHOLD_TICKET", ticket=ticket_val)
            assert query.message is not None
            msg = (
                f"■ <b>Kept #{ticket_val}</b> (<code>{cmd.command_id}</code>) — pinned safe."
                if is_hold
                else f"□ <b>Released #{ticket_val}</b> (<code>{cmd.command_id}</code>) — returned to EA."
            )
            await query.message.reply_text(msg, reply_markup=self._status_keyboard(self.bridge.read_ea_state()), parse_mode=ParseMode.HTML)
            return

        if data == "ml:retrain":
            assert query.message is not None
            if self.ml_runner is None:
                await query.message.reply_text("× ML runner is not configured.")
                return
            strat = self.runtime.strategy_mode
            await query.message.reply_text(
                f"<i>↻ Retraining &amp; walk-forward validating <b>{strat}</b>...</i>",
                parse_mode=ParseMode.HTML,
            )
            try:
                bundle = await self.ml_runner.retrain_mode(strat)
                m = bundle.metrics
                status_line = (
                    "✓ <b>PASSED OOS GATE — Live model updated</b>"
                    if m.verified_for_live
                    else f"× <b>FAILED OOS GATE — Auto blocked / Prior bundle kept</b> (<i>{html.escape(m.fail_reason)}</i>)"
                )
                ccy = self._resolve_account_currency()
                th_kz = max(m.chosen_threshold, self.settings.ml_killzone_threshold_floor)
                th_off = round(min(0.95, th_kz + self.settings.ml_off_killzone_threshold_boost), 2)
                await self._broadcast(
                    context,
                    f"<b>■ ML RETRAIN COMPLETE ({strat} · V3+B2)</b>\n"
                    "──────────────────\n"
                    f"{status_line}\n"
                    f"Trades: <code>{m.oos_trades}</code> · WR: <code>{m.oos_win_rate * 100:.1f}%</code> · PF: <code>{m.oos_profit_factor:.2f}</code>\n"
                    f"Net ({self.settings.ml_cent_lot_min:.2f}-{self.settings.ml_cent_lot_max:.2f}): <code>{self._format_money(m.oos_net_pnl_usd, ccy, signed=True)}</code> · Th: <code>{th_kz:.2f}/{th_off:.2f}</code>",
                    reply_markup=self._ml_models_keyboard(),
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Manual ML retrain failed")
                await self._broadcast(
                    context,
                    f"× <b>ML Retrain failed ({strat}):</b> <code>{html.escape(str(exc)[:220])}</code>",
                )
            return

        if data.startswith("reject:"):
            sig_id = data.split(":", 1)[1]
            self.runtime.pending_signals.pop(sig_id, None)
            await query.edit_message_reply_markup(reply_markup=self._analysis_keyboard())
            await query.message.reply_text(
                f"× Rejected signal <code>{html.escape(sig_id)}</code>.",
                parse_mode=ParseMode.HTML,
            )

    async def scheduled_ml_cycle_job(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Poll closed M5 bars every 15s and execute/queue ML signals on bar close."""
        if self.ml_runner is None or self.runtime.mode == "pause":
            return
        try:
            pred, sig, is_new_bar = await self.ml_runner.step_live_cycle(
                self.runtime.strategy_mode,
                self.runtime.mode,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("ML live cycle skipped/error: %s", exc)
            return

        if pred is not None:
            self.runtime.last_ml_prediction = pred

        if not is_new_bar or sig is None or pred is None:
            return

        self.journal.record_ml_signal(pred, sig, evaluate_session().session_name)
        market = self.bridge.read_market_context()
        ea_state = self.bridge.read_ea_state()
        est_lot, eq_mult = self.settings.estimate_scaled_lot(
            sig.lot_scale,
            ea_state.equity if ea_state else None,
            sl_dist_usd=(abs(pred.entry_price - sig.sl_price) if sig.sl_price > 0 else None),
        )
        if sig.trade_allowed:
            side_dot = "▲ BUY" if sig.order_intent == "MARKET_BUY" else "▼ SELL"
            sl_d = abs(pred.entry_price - sig.sl_price) if sig.sl_price > 0 else 0.0
            tp1_d = abs(sig.tp1_price - pred.entry_price) if sig.tp1_price > 0 else 0.0
            tp2_d = abs(sig.tp_price - pred.entry_price) if sig.tp_price > 0 else 0.0
            rr2 = (tp2_d / sl_d) if sl_d > 0 else 0.0
            lines = [
                f"<b>{side_dot} · {pred.mode}</b>  <code>{pred.timeframe}</code>",
                "──────────────────",
                f"<b>ENTRY</b>   <code>{pred.entry_price:.2f}</code>  ·  <b>LOT</b> <code>{est_lot:.2f}</code> <i>({sig.lot_scale:.0%} · {eq_mult:.2f}x)</i>",
                f"<b>SL</b>      <code>{sig.sl_price:.2f}</code>  <i>(-${sl_d:.2f})</i>",
            ]
            if sig.tp1_price > 0:
                lines.append(f"<b>TP1</b>     <code>{sig.tp1_price:.2f}</code>  <i>(+${tp1_d:.2f} · 50% + BE)</i>")
            lines.append(f"<b>TP2</b>     <code>{sig.tp_price:.2f}</code>  <i>(+${tp2_d:.2f} · 1:{rr2:.1f}R)</i>")
            if sig.trail_atr_usd > 0:
                lines.append(f"<b>TRAIL</b>   <code>${sig.trail_atr_usd:.2f}</code>")
            lines.extend([
                "──────────────────",
                f"<code>HMM {pred.regime}</code> · L <code>{pred.prob_long:.0%}</code> / S <code>{pred.prob_short:.0%}</code> <i>(th {pred.threshold:.0%})</i>",
            ])
            smc_note = next((p.strip() for p in pred.reason.split("|") if "SMC " in p), "")
            if smc_note:
                lines.append(f"<i>{html.escape(smc_note[:140])}</i>")
            msg = "\n".join(lines)
            chart_png = (
                await asyncio.to_thread(render_analysis_chart, market, None, None, pred)
                if market is not None
                else None
            )
            if chart_png is not None:
                await self._broadcast_photo(context, chart_png, msg, reply_markup=self._status_keyboard())
            else:
                await self._broadcast(context, msg, reply_markup=self._status_keyboard())
        elif self.runtime.mode == "confirm" and pred.order_intent != "NONE":
            confirmed_sig = sig.model_copy(
                update={
                    "trade_allowed": True,
                    "max_hold_until_unix": pred.max_hold_until_unix,
                }
            )
            self.runtime.pending_signals[sig.signal_id] = confirmed_sig
            kb = self._analysis_keyboard(pending_signal_id=sig.signal_id)
            tp1_str = f" · <b>TP1</b> <code>{pred.tp1_price:.2f}</code>" if pred.tp1_price > 0 else ""
            smc_note = next((p.strip() for p in pred.reason.split("|") if "SMC " in p), "")
            smc_line = f"\n<i>{html.escape(smc_note[:140])}</i>" if smc_note else ""
            msg = (
                f"<b>◇ APPROVAL REQUIRED ({pred.mode})</b> · <code>{sig.signal_id}</code>\n"
                "──────────────────\n"
                f"<code>{pred.timeframe}</code> · <code>HMM {pred.regime}</code> · <b>{pred.order_intent}</b> · <b>LOT</b> <code>{est_lot:.2f}</code>\n"
                f"<b>ENTRY</b> <code>{pred.entry_price:.2f}</code> · <b>SL</b> <code>{pred.sl_price:.2f}</code>{tp1_str} · <b>TP2</b> <code>{pred.tp_price:.2f}</code>\n"
                f"Prob L=<code>{pred.prob_long:.2f}</code> / S=<code>{pred.prob_short:.2f}</code> <i>(th {pred.threshold:.0%})</i>{smc_line}"
            )
            chart_png = (
                await asyncio.to_thread(render_analysis_chart, market, None, None, pred)
                if market is not None
                else None
            )
            if chart_png is not None:
                await self._broadcast_photo(context, chart_png, msg, reply_markup=kb)
            else:
                await self._broadcast(context, msg, reply_markup=kb)

        # Post-News High-Confluence Continuation Scanner (always Confirm-first, <=6% risk-capped)
        if (
            self.settings.news_trader_enabled
            and self.ml_runner is not None
            and hasattr(self.ml_runner, "feeds")
        ):
            try:
                events = await self.ml_runner.feeds.fetch_economic_calendar()
                ea_st = self.bridge.read_ea_state()
                eq_val = ea_st.equity if ea_st is not None else 5000.0
                _, _, live_spread = await asyncio.to_thread(self.ml_runner.mt5_feed.fetch_tick_spread)
                m5_bars = await asyncio.to_thread(self.ml_runner.mt5_feed.fetch_closed_bars, "M5", 120)
                setup = evaluate_post_news_setup(
                    m5_bars,
                    events,
                    datetime.now(timezone.utc),
                    account_equity=eq_val,
                    spread_usd=live_spread,
                    max_risk_pct=self.settings.news_max_risk_pct,
                    hmr_post_min=self.settings.hmr_post_news_minutes,
                )
                if setup is not None and setup.cluster_key not in self.runtime.dispatched_news_setups:
                    self.runtime.dispatched_news_setups.add(setup.cluster_key)
                    nsig = setup.signal_payload
                    self.runtime.pending_signals[nsig.signal_id] = nsig
                    kb = self._analysis_keyboard(pending_signal_id=nsig.signal_id)
                    ev_lbl = html.escape(", ".join(setup.event_titles[:2]))
                    notes_txt = "\n".join(f"• {html.escape(n)}" for n in setup.confluence_notes)
                    msg = (
                        f"<b>⚡ POST-NEWS {setup.direction} ({setup.trigger_type})</b> · <i>CONFIRM REQUIRED</i>\n"
                        "──────────────────\n"
                        f"<b>EVENT</b>   <code>{ev_lbl}</code>\n"
                        f"<b>ENTRY</b>   <code>{setup.entry_price:.2f}</code>  ·  <b>LOT</b> <code>{setup.risk_lot:.2f}</code> <i>({setup.risk_pct:.1f}% risk)</i>\n"
                        f"<b>SL</b>      <code>{setup.sl_price:.2f}</code>  ·  <b>TP1</b> <code>{setup.tp1_price:.2f}</code>  ·  <b>TP2</b> <code>{setup.tp2_price:.2f}</code>\n"
                        f"<b>TRAIL</b>   <code>${setup.trail_usd:.2f}</code>\n"
                        "──────────────────\n"
                        f"{notes_txt}"
                    )
                    await self._broadcast(context, msg, reply_markup=kb)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Post-news scanner skipped: %s", exc)

    async def scheduled_ml_retrain_job(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Daily walk-forward retrain for Intraday Mode at rollover hour."""
        if self.ml_runner is None:
            return
        for strat in self.settings.nightly_retrain_modes_list():
            try:
                bundle = await self.ml_runner.retrain_mode(strat)  # type: ignore[arg-type]
                m = bundle.metrics
                if not m.verified_for_live:
                    if self.runtime.strategy_mode == strat and self.runtime.mode == "auto" and not self.ml_runner.is_mode_verified(strat):  # type: ignore[arg-type]
                        self.runtime.mode = "confirm"
                    await self._broadcast(
                        context,
                        f"⚠️ <b>Nightly Retrain Failed ({strat}):</b> {html.escape(m.fail_reason)} "
                        f"(PF={m.oos_profit_factor:.2f}, trades={m.oos_trades}).",
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Nightly retrain error for %s: %s", strat, exc)

    async def watch_ea_state_job(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Detect trade opens, Break-Even activations, and closes from ea_state.json (mtime-gated)."""
        try:
            st_stat = self.bridge.state_path.stat()
            sig_key = (int(st_stat.st_mtime_ns), int(st_stat.st_size))
        except OSError:
            sig_key = None

        now_unix = int(time.time())
        if (
            sig_key is not None
            and self.runtime.state_initialized
            and sig_key == (self._last_state_mtime_ns, self._last_state_size)
        ):
            if self._last_ea_updated_at_unix > 0:
                hb_age = now_unix - self._last_ea_updated_at_unix
                if hb_age > 120 and not self.runtime.mt5_stale_alerted:
                    self.runtime.mt5_stale_alerted = True
                    if self.runtime.trade_alerts_enabled and self.settings.telegram_allowed_user_ids:
                        try:
                            await self._broadcast(
                                context,
                                f"⚠️ <b>MT5 EA Heartbeat Stale</b> (<code>{hb_age}s</code> since last update) — check MT5 terminal / Algo Trading.",
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.debug("Heartbeat alert skipped: %s", exc)
            return

        state = self.bridge.read_ea_state()
        if state is None:
            return
        if sig_key is not None:
            self._last_state_mtime_ns, self._last_state_size = sig_key
        self._last_ea_updated_at_unix = int(state.updated_at_unix)

        self._resolve_account_currency(state)
        pos_map = {p.ticket: p for p in state.positions}
        ord_map = {o.ticket: o for o in state.pending_orders}
        be_set = {p.ticket for p in state.positions if p.be_applied}

        acct_id = self._resolve_account_id()
        for p in state.positions:
            self.journal.upsert_open_position(state.symbol, p, account_id=acct_id)
        if state.closed_deals:
            self.journal.sync_closed_deals(
                state.symbol,
                state.closed_deals,
                active_tickets=set(pos_map.keys()),
                account_id=acct_id,
            )

        if not self.runtime.state_initialized:
            self.runtime.known_position_tickets = set(pos_map.keys())
            self.runtime.known_be_tickets = be_set
            self.runtime.known_pending_tickets = set(ord_map.keys())
            self.runtime.state_initialized = True
            if not self.runtime.startup_notified:
                self.runtime.startup_notified = True
                if self.runtime.trade_alerts_enabled and self.settings.telegram_allowed_user_ids:
                    ccy = self._resolve_account_currency(state)
                    kz_txt = "ON" if self.settings.require_killzone else "24/5"
                    try:
                        await self._broadcast(
                            context,
                            f"<b>■ EA-LearningX Started</b>  <code>{self.runtime.strategy_mode}</code> · Mode <code>{self.runtime.mode.upper()}</code> · KZ <code>{kz_txt}</code>\n"
                            f"<b>EQ</b> <code>{self._format_money(state.equity, ccy)}</code>",
                            reply_markup=self._build_menu_keyboard(),
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("Startup banner skipped: %s", exc)
            return

        now_unix = int(time.time())
        hb_age = now_unix - state.updated_at_unix
        if hb_age > 120 and not self.runtime.mt5_stale_alerted:
            self.runtime.mt5_stale_alerted = True
            if self.runtime.trade_alerts_enabled and self.settings.telegram_allowed_user_ids:
                try:
                    await self._broadcast(
                        context,
                        f"⚠️ <b>MT5 EA Heartbeat Stale</b> (<code>{hb_age}s</code> since last update) — check MT5 terminal / Algo Trading.",
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Heartbeat alert skipped: %s", exc)
        elif hb_age <= 60 and self.runtime.mt5_stale_alerted:
            self.runtime.mt5_stale_alerted = False
            if self.runtime.trade_alerts_enabled and self.settings.telegram_allowed_user_ids:
                try:
                    await self._broadcast(context, "✅ <b>MT5 EA Heartbeat Restored.</b>")
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Heartbeat restore alert skipped: %s", exc)

        if (
            self.ml_runner is not None
            and hasattr(self.ml_runner, "feeds")
            and hasattr(self.ml_runner.feeds, "is_calendar_stale")
            and self.ml_runner.feeds.is_calendar_stale()
            and (now_unix - self.runtime.last_calendar_warn_unix) >= 21600
        ):
            self.runtime.last_calendar_warn_unix = now_unix
            if self.runtime.trade_alerts_enabled and self.settings.telegram_allowed_user_ids:
                try:
                    await self._broadcast(
                        context,
                        "⚠️ <b>HMR Economic Calendar Cache Stale (&gt;24h)</b> — verify high-impact USD news manually.",
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Calendar stale alert skipped: %s", exc)

        if (
            self.settings.news_trader_enabled
            and self.ml_runner is not None
            and hasattr(self.ml_runner, "feeds")
            and self.runtime.trade_alerts_enabled
            and self.settings.telegram_allowed_user_ids
        ):
            cached_events = getattr(self.ml_runner.feeds, "_calendar_cache", [])
            upcoming = find_upcoming_news_cluster(
                cached_events,
                datetime.now(timezone.utc),
                lead_minutes=self.settings.news_lead_brief_minutes,
            )
            if upcoming is not None and upcoming.cluster_key not in self.runtime.notified_news_clusters:
                self.runtime.notified_news_clusters.add(upcoming.cluster_key)
                mkt = self.bridge.read_market_context()
                smc_txt = format_smc_summary(build_smc_snapshot(mkt)) if (mkt is not None and mkt.h1_bars) else ""
                try:
                    await self._broadcast(
                        context,
                        format_news_battle_plan_html(
                            upcoming,
                            smc_summary=smc_txt,
                            hmr_pre_min=self.settings.hmr_pre_news_minutes,
                            hmr_post_min=self.settings.hmr_post_news_minutes,
                        ),
                        reply_markup=self._build_menu_keyboard(),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Upcoming news plan broadcast skipped: %s", exc)

        for ticket in sorted(set(pos_map.keys()) - self.runtime.known_position_tickets):
            p = pos_map[ticket]
            if self.runtime.trade_alerts_enabled:
                p_dir = "▲" if p.type == "BUY" else "▼"
                await self._broadcast(
                    context,
                    f"<b>{p_dir} MT5 OPENED</b>  <code>#{p.ticket} {p.type} {p.volume:.2f} {html.escape(state.symbol)}</code>\n"
                    f"<b>IN</b> <code>{p.open_price:.2f}</code> · <b>SL</b> <code>{p.sl:.2f}</code> · <b>TP</b> <code>{p.tp:.2f}</code>",
                    reply_markup=self._status_keyboard(state),
                )

        for ticket in sorted(be_set - self.runtime.known_be_tickets):
            if ticket in pos_map and self.runtime.trade_alerts_enabled:
                p = pos_map[ticket]
                await self._broadcast(
                    context,
                    f"<b>■ MT5 BREAK-EVEN</b>  <code>#{p.ticket} {p.type}</code>\n"
                    f"SL locked at <code>{p.sl:.2f}</code> (entry <code>{p.open_price:.2f}</code>).",
                )

        for ticket in sorted(self.runtime.known_position_tickets - set(pos_map.keys())):
            self.journal.mark_position_closed(ticket)
            if self.runtime.trade_alerts_enabled:
                ccy = self._resolve_account_currency(state)
                pnl_dir = "▲" if state.daily_pnl_usd >= 0 else "▼"
                await self._broadcast(
                    context,
                    f"<b>■ MT5 CLOSED</b>  <code>#{ticket}</code>\n"
                    f"<b>EQ</b> <code>{self._format_money(state.equity, ccy)}</code> · <b>DAY</b> {pnl_dir} <code>{self._format_money(state.daily_pnl_usd, ccy, signed=True)}</code>",
                    reply_markup=self._stats_keyboard(),
                )

        # Pending stops ratchet rapidly in M1 SAR mode; keep chat clean unless pending limit placed.
        for ticket in sorted(set(ord_map.keys()) - self.runtime.known_pending_tickets):
            o = ord_map[ticket]
            if self.runtime.trade_alerts_enabled and "LIMIT" in o.type.upper():
                await self._broadcast(
                    context,
                    f"<b>▪ MT5 PENDING</b>  <code>#{o.ticket} {html.escape(o.type)} {o.volume:.2f}</code>\n"
                    f"@ <code>{o.price:.2f}</code> · <b>SL</b> <code>{o.sl:.2f}</code> · <b>TP</b> <code>{o.tp:.2f}</code>",
                )

        try:
            await self._check_profit_and_drawdown_alerts(context, state)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Profit/drawdown alert check skipped: %s", exc)

        self.runtime.known_position_tickets = set(pos_map.keys())
        self.runtime.known_be_tickets = be_set
        self.runtime.known_pending_tickets = set(ord_map.keys())

    async def _check_profit_and_drawdown_alerts(
        self,
        context: ContextTypes.DEFAULT_TYPE,
        state: EaState,
        now_utc: datetime | None = None,
    ) -> None:
        """Check weekly 2x profit flip milestone and daily minus/drawdown/halt alerts."""
        now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        iso = now_dt.isocalendar()
        cur_week_key = f"{iso.year}-W{iso.week:02d}"
        cur_day_key = now_dt.strftime("%Y-%m-%d")
        ccy = self._resolve_account_currency(state)
        can_alert = self.runtime.trade_alerts_enabled and bool(self.settings.telegram_allowed_user_ids)
        dirty = False

        # A. Weekly anchor & 2x flip milestone (realized balance)
        if state.balance > 0.0 and (
            self.runtime.weekly_anchor_key != cur_week_key
            or self.runtime.weekly_start_balance <= 0.0
        ):
            monday_dt = (now_dt - timedelta(days=now_dt.weekday())).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            pnl_fn = getattr(self.journal, "get_closed_pnl_since", None)
            closed_wk_pnl = float(pnl_fn(int(monday_dt.timestamp()))) if callable(pnl_fn) else 0.0
            inferred = state.balance - closed_wk_pnl
            self.runtime.weekly_anchor_key = cur_week_key
            self.runtime.weekly_start_balance = round(inferred if inferred > 0.0 else state.balance, 2)
            dirty = True

        mult_target = float(self.settings.weekly_profit_target_mult)
        if (
            self.runtime.weekly_start_balance > 0.0
            and state.balance >= self.runtime.weekly_start_balance * mult_target
            and self.runtime.weekly_target_notified_key != cur_week_key
        ):
            self.runtime.weekly_target_notified_key = cur_week_key
            dirty = True
            auto_paused = False
            if self.runtime.weekly_auto_pause_at_2x and self.runtime.mode != "pause":
                self.runtime.mode = "pause"
                self.bridge.send_command("PAUSE")
                auto_paused = True
            if can_alert:
                ratio = state.balance / self.runtime.weekly_start_balance
                gain = state.balance - self.runtime.weekly_start_balance
                gain_pct = (ratio - 1.0) * 100.0
                start_txt = self._format_money(self.runtime.weekly_start_balance, ccy)
                bal_txt = self._format_money(state.balance, ccy)
                gain_txt = self._format_money(gain, ccy, signed=True)
                eq_txt = self._format_money(state.equity, ccy)
                footer = (
                    "<i>Auto-paused EA to protect your 2x flip — tap <b>Resume Chasing</b> anytime if you want to keep trading.</i>"
                    if auto_paused
                    else "<i>This week's EA performance is already more than enough — tap <b>Pause for Week</b> to lock profit, or <b>Keep Chasing</b> to continue.</i>"
                )
                await self._broadcast(
                    context,
                    f"<b>🏆 WEEKLY {mult_target:g}x TARGET HIT ({ratio:.2f}x)</b>\n"
                    "──────────────────\n"
                    f"<b>WEEK</b>   <code>{cur_week_key}</code>\n"
                    f"<b>START</b>  <code>{start_txt}</code>  →  <b>BAL</b> <code>{bal_txt}</code>\n"
                    f"<b>GAIN</b>   <code>{gain_txt} ({gain_pct:+.1f}%)</code>\n"
                    f"<b>EQ</b>     <code>{eq_txt}</code>\n"
                    "──────────────────\n"
                    f"{footer}",
                    reply_markup=self._weekly_2x_keyboard(auto_paused),
                )

        # B. Daily anchor & minus/drawdown/giveback/halt checks
        if self.runtime.daily_anchor_date != cur_day_key:
            self.runtime.daily_anchor_date = cur_day_key
            self.runtime.daily_start_balance = state.balance
            self.runtime.daily_peak_balance = state.balance
            self.runtime.daily_dd_notified_tiers = set()
            self.runtime.daily_peak_warn_sent = False
            self.runtime.daily_halt_notified_date = ""
            dirty = True

        if state.balance > self.runtime.daily_peak_balance:
            self.runtime.daily_peak_balance = state.balance
            dirty = True

        # B1. Daily minus tiers (floating daily_pnl_usd < 0 vs day_start)
        day_start = state.equity - state.daily_pnl_usd
        if state.daily_pnl_usd < 0.0 and day_start > 0.0:
            dd_pct = (abs(state.daily_pnl_usd) / day_start) * 100.0
            crossed = [
                t
                for t in sorted(self.settings.daily_drawdown_warn_pcts)
                if dd_pct >= t and t not in self.runtime.daily_dd_notified_tiers
            ]
            if crossed:
                highest_tier = crossed[-1]
                for t in self.settings.daily_drawdown_warn_pcts:
                    if dd_pct >= t:
                        self.runtime.daily_dd_notified_tiers.add(t)
                dirty = True
                if can_alert:
                    await self._broadcast(
                        context,
                        f"⚠️ <b>DAILY DRAWDOWN -{dd_pct:.1f}%</b> (Alert Tier -{highest_tier:g}%)\n"
                        "──────────────────\n"
                        f"<b>DAY</b>    <code>{self._format_money(state.daily_pnl_usd, ccy, signed=True)}</code>\n"
                        f"<b>EQ</b>     <code>{self._format_money(state.equity, ccy)}</code> · <b>BAL</b> <code>{self._format_money(state.balance, ccy)}</code>\n"
                        f"<b>START</b>  <code>{self._format_money(day_start, ccy)}</code>",
                        reply_markup=self._status_keyboard(state),
                    )

        # B2. Intraday profit-giveback warning (realized drop from intraday profit peak)
        if (
            self.settings.daily_peak_giveback_warn_pct > 0.0
            and self.runtime.daily_peak_balance > self.runtime.daily_start_balance > 0.0
            and not self.runtime.daily_peak_warn_sent
        ):
            peak_dd_pct = (
                (self.runtime.daily_peak_balance - state.balance)
                / self.runtime.daily_peak_balance
            ) * 100.0
            if peak_dd_pct >= self.settings.daily_peak_giveback_warn_pct:
                self.runtime.daily_peak_warn_sent = True
                dirty = True
                if can_alert:
                    await self._broadcast(
                        context,
                        f"⚠️ <b>INTRADAY PROFIT GIVEBACK -{peak_dd_pct:.1f}%</b>\n"
                        "──────────────────\n"
                        f"<b>PEAK</b>   <code>{self._format_money(self.runtime.daily_peak_balance, ccy)}</code> → <b>BAL</b> <code>{self._format_money(state.balance, ccy)}</code>\n"
                        f"<b>EQ</b>     <code>{self._format_money(state.equity, ccy)}</code> · <b>DAY</b> <code>{self._format_money(state.daily_pnl_usd, ccy, signed=True)}</code>\n"
                        "<i>Approaching the -15% EA intraday peak-giveback halt.</i>",
                        reply_markup=self._status_keyboard(state),
                    )

        # B3. Daily halt tripped alert
        if state.daily_halt and self.runtime.daily_halt_notified_date != cur_day_key:
            self.runtime.daily_halt_notified_date = cur_day_key
            dirty = True
            if can_alert:
                await self._broadcast(
                    context,
                    "🛑 <b>DAILY DRAWDOWN HALT TRIGGERED</b>\n"
                    "──────────────────\n"
                    f"<b>DAY</b>    <code>{self._format_money(state.daily_pnl_usd, ccy, signed=True)}</code>\n"
                    f"<b>EQ</b>     <code>{self._format_money(state.equity, ccy)}</code> · <b>BAL</b> <code>{self._format_money(state.balance, ccy)}</code>\n"
                    "<i>New entries locked until next UTC day (or use /unlock_halt).</i>",
                    reply_markup=self._build_menu_keyboard(),
                )

        if dirty:
            self._save_runtime_state()

    async def _error_handler(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        logger.error("Unhandled Telegram update error (update=%s): %s", update, context.error, exc_info=context.error)

    def build_application(self) -> Application:
        """Create and wire the python-telegram-bot Application."""
        if not self.settings.telegram_bot_token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN is not configured in .env")

        app = (
            Application.builder()
            .token(self.settings.telegram_bot_token)
            .concurrent_updates(True)
            .connect_timeout(15.0)
            .read_timeout(25.0)
            .write_timeout(25.0)
            .pool_timeout(15.0)
            .build()
        )
        app.add_error_handler(self._error_handler)
        app.add_handler(CommandHandler(["start", "help", "menu"], self.cmd_start))
        app.add_handler(CommandHandler("status", self.cmd_status))
        app.add_handler(CommandHandler("smc", self.cmd_smc))
        app.add_handler(CommandHandler("stats", self.cmd_stats))
        app.add_handler(CommandHandler("audit", self.cmd_audit))
        app.add_handler(CommandHandler("analyze", self.cmd_analyze))
        app.add_handler(CommandHandler("news", self.cmd_news))
        app.add_handler(CommandHandler("mode", self.cmd_mode))
        app.add_handler(CommandHandler("session", self.cmd_session))
        app.add_handler(CommandHandler("be", self.cmd_be))
        app.add_handler(CommandHandler("unlock_halt", self.cmd_unlock_halt))
        app.add_handler(CommandHandler("cancel_pending", self.cmd_cancel_pending))
        app.add_handler(CommandHandler("close_all", self.cmd_close_all))
        app.add_handler(CallbackQueryHandler(self.handle_callback))

        if app.job_queue is not None:
            app.job_queue.run_repeating(
                self.scheduled_ml_cycle_job,
                interval=self.settings.ml_poll_interval_seconds,
                first=2,
            )
            app.job_queue.run_repeating(
                self.watch_ea_state_job,
                interval=self.settings.ml_state_watch_interval_seconds,
                first=2,
            )
            app.job_queue.run_daily(
                self.scheduled_ml_retrain_job,
                time=dt_time(hour=self.settings.ml_retrain_hour_utc, minute=0, tzinfo=timezone.utc),
                days=(1, 2, 3, 4, 5),
                job_kwargs={"misfire_grace_time": 14400, "coalesce": True},
            )
            if self.settings.weekly_audit_enabled:
                app.job_queue.run_daily(
                    self.scheduled_weekly_audit_job,
                    time=dt_time(hour=self.settings.weekly_audit_hour_utc, minute=0, tzinfo=timezone.utc),
                    days=(6,),
                    job_kwargs={"misfire_grace_time": 14400, "coalesce": True},
                )
        return app
