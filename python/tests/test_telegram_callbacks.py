"""Unit tests for Telegram inline callback handling and resilient message delivery."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from telegram.error import BadRequest, TimedOut

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.src.bridge import Mt5Bridge
from python.src.chart_card import render_analysis_chart
from python.src.config import Settings
from python.src.journal import TradeJournal
from python.src.schemas import (
    AiTradeDecision,
    AnalysisReport,
    EaPosition,
    EaSignalPayload,
    EaState,
    MarketContext,
    OhlcvBar,
    SessionStatus,
)
from python.src.telegram_bot import TelegramController


def _make_controller(tmp_path: Path, default_mode: str = "auto") -> TelegramController:
    settings = Settings(
        gemini_api_key="test",
        telegram_bot_token="123:test",
        telegram_allowed_user_ids=[5462088246],
        mt5_files_dir=tmp_path,
        runtime_state_path=tmp_path / "runtime_state.json",
        default_execution_mode=default_mode,  # type: ignore[arg-type]
    )
    bridge = Mt5Bridge(tmp_path)
    journal = TradeJournal(tmp_path / "journal.db")
    analyst = MagicMock()
    return TelegramController(settings=settings, bridge=bridge, analyst=analyst, journal=journal)


def test_mode_button_when_already_active_handles_not_modified(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path, default_mode="auto")

    reply_text = AsyncMock()
    query = SimpleNamespace(
        data="menu:mode:auto",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(side_effect=BadRequest("Message is not modified")),
        message=SimpleNamespace(reply_text=reply_text),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=5462088246),
        callback_query=query,
        message=None,
    )
    context = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))

    asyncio.run(ctrl.handle_callback(update, context))  # type: ignore[arg-type]

    query.answer.assert_awaited_once()
    assert "Already in AUTO" in query.answer.call_args.args[0]
    reply_text.assert_awaited_once()
    assert "already <b>AUTO</b>" in reply_text.call_args.args[0]
    cmd = ctrl.bridge.command_path.read_text(encoding="utf-8")
    assert '"RESUME"' in cmd


def test_broadcast_retries_on_timeout_and_chunks_long_messages(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path, default_mode="auto")
    send_mock = AsyncMock(side_effect=[TimedOut("timed out"), None, None])
    context = SimpleNamespace(bot=SimpleNamespace(send_message=send_mock))

    long_text = "A" * 4500
    asyncio.run(ctrl._broadcast(context, long_text))  # type: ignore[arg-type]

    # First 4000-char chunk fails once then succeeds; second 500-char chunk succeeds.
    assert send_mock.await_count == 3


def _sample_market_and_report() -> tuple[MarketContext, AnalysisReport]:
    bars = [
        OhlcvBar(t=1760000000 + i * 3600, o=3870.0 + i * 0.4, h=3875.0 + i * 0.4, l=3868.0 + i * 0.4, c=3873.0 + i * 0.4, v=500)
        for i in range(30)
    ]
    market = MarketContext(
        updated_at_unix=1760100000,
        symbol="XAUUSDm",
        bid=3883.20,
        ask=3883.44,
        spread_usd=0.24,
        atr_h1_14=14.8,
        h1_bars=bars,
    )
    decision = AiTradeDecision(
        bias="BULLISH",
        order_intent="BUY_LIMIT",
        limit_price=3878.50,
        sl_price=3865.00,
        tp_price=3905.50,
        confidence=0.82,
        macro_summary="Fed speakers cautious; real yields eased.",
        news_sentiment_score=0.45,
        news_sentiment_summary="Safe-haven bids steady ahead of US CPI.",
        technical_summary="H4 & H1 bullish BOS; price pulling back into H1 Bull OB.",
        reason="Pullback to H1 Bull OB",
        should_execute=True,
    )
    signal = EaSignalPayload(
        signal_id="sig_test_1",
        generated_at_unix=1760100000,
        expires_at_unix=1760103600,
        bias="BULLISH",
        order_intent="BUY_LIMIT",
        trade_allowed=True,
        limit_price=3878.50,
        sl_price=3865.00,
        tp_price=3905.50,
        confidence=0.82,
        reason="Test setup",
    )
    report = AnalysisReport(
        decision=decision,
        signal=signal,
        hmr_blackout_active=False,
        session_status=SessionStatus(
            session_name="NY_KILLZONE",
            in_killzone=True,
            market_open=True,
            reason="NY Open Kill-Zone",
        ),
        confluence_score=4,
        confluence_notes=["H4+H1 aligned", "Discount PD", "RR 2.0 >= 1.8"],
        validation_note="Validated setup BUY_LIMIT @ 3878.50",
        grounded_sources=["Reuters"],
    )
    return market, report


def test_chart_card_renders_valid_png_and_photo_bubble_has_interactive_buttons(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path, default_mode="auto")
    market, report = _sample_market_and_report()

    png_bytes = render_analysis_chart(market=market, report=report)
    assert png_bytes is not None
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 5000

    caption = ctrl._format_analysis_caption(report, "⚡ AUTO SIGNAL SENT TO MT5")
    assert len(caption) <= 1024
    assert "blockquote expandable" in caption

    send_photo_mock = AsyncMock()
    context = SimpleNamespace(bot=SimpleNamespace(send_photo=send_photo_mock, send_message=AsyncMock()))
    asyncio.run(ctrl._send_analysis_card(context, report, market, "⚡ AUTO SIGNAL SENT TO MT5"))  # type: ignore[arg-type]

    send_photo_mock.assert_awaited_once()
    kwargs = send_photo_mock.call_args.kwargs
    assert kwargs["reply_markup"] is not None
    btn_callbacks = [btn.callback_data for row in kwargs["reply_markup"].inline_keyboard for btn in row]
    assert "menu:brief" in btn_callbacks
    assert "menu:smc_levels" in btn_callbacks
    assert "menu:analyze" in btn_callbacks


def test_menu_brief_callback_sends_full_expandable_html_report(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path, default_mode="auto")
    _, report = _sample_market_and_report()
    ctrl.runtime.last_report = report

    reply_text = AsyncMock()
    query = SimpleNamespace(
        data="menu:brief",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(reply_text=reply_text),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=5462088246),
        callback_query=query,
        message=None,
    )
    context = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))

    asyncio.run(ctrl.handle_callback(update, context))  # type: ignore[arg-type]

    reply_text.assert_awaited_once()
    sent_html = reply_text.call_args.args[0]
    assert "FULL AI &amp; SMC BRIEF" in sent_html
    assert "Macro:" in sent_html
    assert "News Sentiment:" in sent_html


def test_analyze_button_continues_even_when_callback_answer_times_out(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path, default_mode="auto")
    market, report = _sample_market_and_report()
    ctrl.analyst.analyze = AsyncMock(return_value=report)
    ctrl.bridge.write_market_context = MagicMock()
    ctrl.bridge.read_market_context = MagicMock(return_value=market)
    ctrl.bridge.read_ea_state = MagicMock(return_value=None)

    progress_msg = SimpleNamespace(delete=AsyncMock())
    reply_text = AsyncMock(return_value=progress_msg)
    query = SimpleNamespace(
        data="menu:analyze",
        answer=AsyncMock(side_effect=TimedOut("Timed out")),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(reply_text=reply_text),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=5462088246),
        callback_query=query,
        message=None,
    )
    send_photo_mock = AsyncMock()
    context = SimpleNamespace(bot=SimpleNamespace(send_photo=send_photo_mock, send_message=AsyncMock()))

    asyncio.run(ctrl.handle_callback(update, context))  # type: ignore[arg-type]

    ctrl.analyst.analyze.assert_awaited_once()
    send_photo_mock.assert_awaited_once()


def test_hold_and_unhold_position_buttons_send_ticket_commands(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path, default_mode="auto")
    state = EaState(
        updated_at_unix=1794809005,
        symbol="XAUUSDm",
        digits=3,
        bid=3840.66,
        ask=3840.91,
        spread_usd=0.25,
        balance=1000000.0,
        equity=1040000.0,
        free_margin=1020000.0,
        daily_pnl_usd=40000.0,
        paused=False,
        daily_halt=False,
        hmr_blackout=False,
        positions=[
            EaPosition(
                ticket=5056757525,
                type="BUY",
                volume=0.01,
                open_price=3834.81,
                sl=0.0,
                tp=0.0,
                profit=50000.0,
                be_applied=False,
                held=False,
            )
        ],
    )
    ctrl.bridge.read_ea_state = MagicMock(return_value=state)

    kb = ctrl._status_keyboard(state)
    callbacks = [b.callback_data for row in kb.inline_keyboard for b in row]
    assert "hold:5056757525" in callbacks

    reply_text = AsyncMock()
    query = SimpleNamespace(
        data="hold:5056757525",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(reply_text=reply_text),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=5462088246),
        callback_query=query,
        message=None,
    )
    context = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))

    asyncio.run(ctrl.handle_callback(update, context))  # type: ignore[arg-type]

    cmd_raw = ctrl.bridge.command_path.read_text(encoding="utf-8")
    assert '"HOLD_TICKET"' in cmd_raw
    assert '5056757525' in cmd_raw


def _sample_ml_prediction(mode: str = "INTRADAY_MODE", verified: bool = True):
    from python.src.schemas import MlPrediction

    return MlPrediction(
        mode=mode,  # type: ignore[arg-type]
        bar_time_unix=1760100000,
        timeframe="M5",
        regime="TRENDING",
        regime_probs={"TRENDING": 0.81, "RANGING": 0.14, "VOLATILE": 0.05},
        prob_long=0.69,
        prob_short=0.21,
        threshold=0.55,
        order_intent="MARKET_BUY",
        confidence=69,
        entry_price=3883.44,
        sl_price=3876.00,
        tp_price=3895.30,
        max_hold_until_unix=1760114400,
        reason="TRENDING | P(L)=0.69/P(S)=0.21",
        verified_for_live=verified,
    )


def test_strategy_mode_switch_and_unverified_auto_block(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key="test",
        telegram_bot_token="123:test",
        telegram_allowed_user_ids=[5462088246],
        mt5_common_files_dir=tmp_path,
        runtime_state_path=tmp_path / "runtime_state.json",
        default_execution_mode="confirm",
        default_strategy_mode="INTRADAY_MODE",
    )
    bridge = Mt5Bridge(tmp_path)
    journal = TradeJournal(tmp_path / "journal.db")
    analyst = MagicMock()
    ml_runner = MagicMock()
    ml_runner.is_mode_verified = MagicMock(return_value=False)
    ml_runner.get_bundle = MagicMock(return_value=None)

    ctrl = TelegramController(
        settings=settings,
        bridge=bridge,
        analyst=analyst,
        journal=journal,
        ml_runner=ml_runner,
    )
    assert ctrl.runtime.strategy_mode == "INTRADAY_MODE"

    def _run_cb(cb_data: str):
        reply_text = AsyncMock()
        q = SimpleNamespace(
            data=cb_data,
            answer=AsyncMock(),
            edit_message_text=AsyncMock(side_effect=BadRequest("Message is not modified")),
            message=SimpleNamespace(reply_text=reply_text),
        )
        upd = SimpleNamespace(
            effective_user=SimpleNamespace(id=5462088246),
            callback_query=q,
            message=None,
        )
        ctx = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))
        asyncio.run(ctrl.handle_callback(upd, ctx))  # type: ignore[arg-type]
        return q, reply_text

    # Selecting INTRADAY_MODE, legacy M5_INTRADAY, or removed M15_PRECISION always resolves to INTRADAY_MODE
    _run_cb("strategy:INTRADAY_MODE")
    assert ctrl.runtime.strategy_mode == "INTRADAY_MODE"
    _run_cb("strategy:M5_INTRADAY")
    assert ctrl.runtime.strategy_mode == "INTRADAY_MODE"
    q_m15, _ = _run_cb("strategy:M15_PRECISION")
    assert ctrl.runtime.strategy_mode == "INTRADAY_MODE"
    assert "removed" in q_m15.answer.call_args.args[0].lower()

    # Attempt menu:mode:auto when INTRADAY_MODE is unverified -> blocked!
    q_auto, reply_auto = _run_cb("menu:mode:auto")
    assert ctrl.runtime.mode != "auto"
    reply_auto.assert_awaited()
    assert "unverified" in reply_auto.call_args.args[0].lower() or "pf" in reply_auto.call_args.args[0].lower()


def test_analyze_now_is_strictly_read_only_and_never_writes_signal(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path, default_mode="auto")
    market, report = _sample_market_and_report()
    ctrl.analyst.analyze = AsyncMock(return_value=report)
    ctrl.bridge.read_market_context = MagicMock(return_value=market)
    ctrl.bridge.read_ea_state = MagicMock(return_value=None)
    ctrl.bridge.write_signal = MagicMock()

    context = SimpleNamespace(bot=SimpleNamespace(send_photo=AsyncMock(), send_message=AsyncMock()))
    asyncio.run(ctrl._execute_analysis_cycle(context, manual=True))  # type: ignore[arg-type]

    ctrl.analyst.analyze.assert_awaited_once()
    ctrl.bridge.write_signal.assert_not_called()


def test_chart_card_renders_with_ml_prediction_pills() -> None:
    from python.src.chart_card import render_chart_card

    market, report = _sample_market_and_report()
    pred = _sample_ml_prediction()
    png = render_chart_card(market=market, report=report, ml_prediction=pred)
    assert png is not None
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 5000


def test_approve_confirm_signal_mints_fresh_signal_id_for_mt5(tmp_path: Path) -> None:
    import time as _time

    ctrl = _make_controller(tmp_path, default_mode="confirm")
    orig_id = "ml_intraday_mode_1760100000_abc123"
    pending_sig = EaSignalPayload(
        signal_id=orig_id,
        generated_at_unix=int(_time.time()),
        expires_at_unix=int(_time.time()) + 900,
        bias="BULLISH",
        order_intent="MARKET_BUY",
        trade_allowed=True,
        sl_price=3876.0,
        tp_price=3895.0,
        confidence=0.69,
        max_hold_until_unix=int(_time.time()) + 14400,
        strategy_mode="INTRADAY_MODE",
        regime="TRENDING",
    )
    ctrl.runtime.pending_signals[orig_id] = pending_sig

    reply_text = AsyncMock()
    query = SimpleNamespace(
        data=f"approve:{orig_id}",
        answer=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
        message=SimpleNamespace(reply_text=reply_text),
    )
    upd = SimpleNamespace(
        effective_user=SimpleNamespace(id=5462088246),
        callback_query=query,
        message=None,
    )
    ctx = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))

    asyncio.run(ctrl.handle_callback(upd, ctx))  # type: ignore[arg-type]

    written = EaSignalPayload.model_validate_json(ctrl.bridge.signal_path.read_text(encoding="utf-8"))
    assert written.trade_allowed is True
    assert written.signal_id != orig_id
    assert written.signal_id.startswith("ml_app_")


def test_telegram_formats_realtime_exness_currency_idr_usd_and_logs_ml_signal(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path, default_mode="auto")
    idr_state = EaState(
        updated_at_unix=1795659898,
        symbol="XAUUSDm",
        digits=3,
        bid=3583.07,
        ask=3583.27,
        spread_usd=0.20,
        currency="IDR",
        balance=1551503.41,
        equity=1551503.41,
        free_margin=1551503.41,
        daily_pnl_usd=195656.77,
        paused=False,
        daily_halt=False,
        hmr_blackout=False,
        positions=[
            EaPosition(
                ticket=5126157417,
                type="SELL",
                volume=0.01,
                open_price=3563.51,
                sl=3579.66,
                tp=3534.06,
                profit=195656.77,
                be_applied=False,
                held=False,
            )
        ],
    )
    ctrl.bridge.read_ea_state = MagicMock(return_value=idr_state)

    status_html = ctrl._format_status(idr_state)
    assert "Rp 1,551,503" in status_html
    assert "+Rp 195,657" in status_html
    assert "$1,551,503" not in status_html
    assert "[ML]" in status_html

    # Journal records ML signal and /stats formats realized PnL in live IDR currency
    pred = _sample_ml_prediction()
    sig = EaSignalPayload(
        signal_id="ml_intraday_mode_1795658400_test01",
        generated_at_unix=1795659403,
        expires_at_unix=1795660303,
        bias="BULLISH",
        order_intent="MARKET_BUY",
        trade_allowed=True,
        limit_price=3583.27,
        sl_price=3575.0,
        tp_price=3596.0,
        confidence=0.69,
        strategy_mode="INTRADAY_MODE",
        regime="TRENDING",
        reason="Test ML signal",
    )
    ctrl.journal.record_ml_signal(pred, sig, "NY_OVERLAP_KILLZONE")
    stats_html = ctrl._format_stats_html()
    assert "+Rp 0" in stats_html
    assert "<code>1</code>" in stats_html

    # Switching to a USD Exness account dynamically switches formatting to $
    assert ctrl._format_money(1234.56, "USD") == "$1,234.56"
    assert ctrl._format_money(-42.5, "USD", signed=True) == "-$42.50"
    assert ctrl._format_money(500.0, "EUR", signed=True) == "+500.00 EUR"


def test_stats_reconcile_mt5_full_history_and_open_count_label(tmp_path: Path) -> None:
    import json
    from types import SimpleNamespace
    from python.src.schemas import EaClosedDeal

    settings = Settings(
        bridge_dir=tmp_path / "bridge",
        journal_db_path=tmp_path / "journal.db",
        telegram_bot_token="dummy",
        telegram_allowed_user_ids="1001",
    )
    bridge = Mt5Bridge(settings.bridge_dir)
    bridge.ensure_dir()
    (settings.bridge_dir / "ea_state.json").write_text(
        json.dumps(
            {
                "updated_at_unix": 1796724547,
                "symbol": "XAUUSDc",
                "digits": 3,
                "bid": 3783.53,
                "ask": 3783.73,
                "spread_usd": 0.20,
                "currency": "USC",
                "balance": 4892.80,
                "equity": 4892.80,
                "free_margin": 4892.80,
                "daily_pnl_usd": 0.0,
                "paused": False,
                "daily_halt": False,
                "hmr_blackout": False,
                "positions": [],
                "pending_orders": [],
                "closed_deals": [],
            }
        ),
        encoding="utf-8",
    )
    journal = TradeJournal(settings.journal_db_path)

    class _FakeMt5Feed:
        symbol = "XAUUSDc"

        def fetch_closed_deals(self, days=None):
            return (
                [
                    EaClosedDeal(pos_id=4812173299, side="SELL", volume=0.08, close_price=3641.55, net_pnl=122.60, closed_at=1000),
                    EaClosedDeal(pos_id=4812173299, side="SELL", volume=0.08, close_price=3611.05, net_pnl=366.60, closed_at=2000),
                ],
                set(),
            )

    ctrl = TelegramController(
        settings=settings,
        bridge=bridge,
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=journal,
        ml_runner=SimpleNamespace(mt5_feed=_FakeMt5Feed()),  # type: ignore[arg-type]
    )
    assert ctrl._reconcile_journal_from_mt5() == 2
    stats_html = ctrl._format_stats_html()
    assert "+489.20 USC" in stats_html
    assert "<code>1</code> closed · <code>0</code> open" in stats_html


def test_runtime_state_persistence_unlock_halt_and_watchdog_alerts(tmp_path: Path) -> None:
    import json
    import time

    rt_path = tmp_path / "runtime_state.json"
    settings = Settings(
        bridge_dir=tmp_path / "bridge",
        journal_db_path=tmp_path / "journal.db",
        runtime_state_path=rt_path,
        telegram_bot_token="dummy",
        telegram_allowed_user_ids="1001",
        default_strategy_mode="INTRADAY_MODE",
        require_killzone=True,
    )
    bridge = Mt5Bridge(settings.bridge_dir)
    bridge.ensure_dir()
    journal = TradeJournal(settings.journal_db_path)

    ctrl1 = TelegramController(
        settings=settings,
        bridge=bridge,
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=journal,
    )
    ctrl1.runtime.strategy_mode = "INTRADAY_MODE"
    ctrl1.settings.require_killzone = False
    ctrl1.runtime.trade_alerts_enabled = False
    ctrl1._save_runtime_state()
    assert rt_path.exists()

    # Restarted controller restores persisted strategy, KillZone, and alert prefs
    settings2 = Settings(
        bridge_dir=tmp_path / "bridge",
        journal_db_path=tmp_path / "journal.db",
        runtime_state_path=rt_path,
        telegram_bot_token="dummy",
        telegram_allowed_user_ids="1001",
        default_strategy_mode="INTRADAY_MODE",
        require_killzone=True,
    )
    ctrl2 = TelegramController(
        settings=settings2,
        bridge=bridge,
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=journal,
    )
    assert ctrl2.runtime.strategy_mode == "INTRADAY_MODE"
    assert ctrl2.settings.require_killzone is False
    assert ctrl2.runtime.trade_alerts_enabled is False

    # Unlock halt callback dispatches UNLOCK_HALT command
    q = SimpleNamespace(
        data="menu:unlock_halt",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(reply_text=AsyncMock()),
    )
    upd = SimpleNamespace(effective_user=SimpleNamespace(id=1001), callback_query=q, message=None)
    ctx = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))
    asyncio.run(ctrl2.handle_callback(upd, ctx))  # type: ignore[arg-type]
    cmd_data = json.loads((settings.bridge_dir / "ea_command.json").read_text(encoding="utf-8"))
    assert cmd_data["action"] == "UNLOCK_HALT"

    # Watchdog sends startup banner on first poll, then stale heartbeat alert when EA freezes >120s
    ctrl2.runtime.trade_alerts_enabled = True
    (settings.bridge_dir / "ea_state.json").write_text(
        json.dumps(
            {
                "updated_at_unix": int(time.time()),
                "symbol": "XAUUSDc",
                "digits": 3,
                "bid": 3780.0,
                "ask": 3780.2,
                "spread_usd": 0.2,
                "currency": "USC",
                "balance": 5000.0,
                "equity": 5000.0,
                "free_margin": 5000.0,
                "daily_pnl_usd": 0.0,
                "paused": False,
                "daily_halt": True,
                "hmr_blackout": False,
                "positions": [],
                "pending_orders": [],
                "closed_deals": [],
            }
        ),
        encoding="utf-8",
    )
    asyncio.run(ctrl2.watch_ea_state_job(ctx))  # type: ignore[arg-type]
    assert ctrl2.runtime.startup_notified is True
    assert "Started" in ctx.bot.send_message.call_args.kwargs["text"]

    # Simulate stale MT5 heartbeat (>120s old)
    (settings.bridge_dir / "ea_state.json").write_text(
        json.dumps(
            {
                "updated_at_unix": int(time.time()) - 250,
                "symbol": "XAUUSDc",
                "digits": 3,
                "bid": 3780.0,
                "ask": 3780.2,
                "spread_usd": 0.2,
                "currency": "USC",
                "balance": 5000.0,
                "equity": 5000.0,
                "free_margin": 5000.0,
                "daily_pnl_usd": 0.0,
                "paused": False,
                "daily_halt": False,
                "hmr_blackout": False,
                "positions": [],
                "pending_orders": [],
                "closed_deals": [],
            }
        ),
        encoding="utf-8",
    )
    asyncio.run(ctrl2.watch_ea_state_job(ctx))  # type: ignore[arg-type]
    assert ctrl2.runtime.mt5_stale_alerted is True
    assert "Heartbeat Stale" in ctx.bot.send_message.call_args.kwargs["text"]


def test_mode_auto_persists_across_restart_even_when_default_is_pause(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        journal_db_path=tmp_path / "journal.db",
        runtime_state_path=tmp_path / "runtime_state.json",
        calendar_cache_path=tmp_path / "calendar_cache.json",
        telegram_allowed_user_ids=[12345],
        default_execution_mode="pause",
    )
    bridge = Mt5Bridge(settings.bridge_dir)
    analyst = SimpleNamespace()
    journal = TradeJournal(settings.journal_db_path)

    ml_runner = SimpleNamespace(is_mode_verified=lambda mode: True)
    ctrl = TelegramController(settings=settings, bridge=bridge, analyst=analyst, journal=journal, ml_runner=ml_runner)  # type: ignore[arg-type]
    assert ctrl.runtime.mode == "pause"

    query = SimpleNamespace(
        data="menu:mode:auto",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(reply_text=AsyncMock()),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=12345),
        callback_query=query,
    )
    asyncio.run(ctrl.handle_callback(update, SimpleNamespace()))  # type: ignore[arg-type]
    assert ctrl.runtime.mode == "auto"
    assert settings.runtime_state_path.exists()

    # Restart with default_execution_mode="pause" -> must restore "auto"
    ctrl_restarted = TelegramController(settings=settings, bridge=bridge, analyst=analyst, journal=journal, ml_runner=ml_runner)  # type: ignore[arg-type]
    assert ctrl_restarted.runtime.mode == "auto"


def test_sync_initial_ea_mode_respects_persisted_auto(tmp_path) -> None:
    from python.src.main import sync_initial_ea_mode

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        journal_db_path=tmp_path / "journal.db",
        runtime_state_path=tmp_path / "runtime_state.json",
        calendar_cache_path=tmp_path / "calendar_cache.json",
        default_execution_mode="pause",
    )
    settings.runtime_state_path.parent.mkdir(parents=True, exist_ok=True)
    settings.runtime_state_path.write_text('{"mode": "auto", "strategy_mode": "M5_INTRADAY"}', encoding="utf-8")

    bridge = Mt5Bridge(settings.bridge_dir)
    bridge.ensure_dir()
    ml_runner = SimpleNamespace(is_mode_verified=lambda mode: True)
    ctrl = TelegramController(
        settings=settings,
        bridge=bridge,
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=TradeJournal(settings.journal_db_path),
        ml_runner=ml_runner,  # type: ignore[arg-type]
    )

    action = sync_initial_ea_mode(bridge, ctrl)
    assert action == "RESUME"
    cmd = bridge.read_latest_command() if hasattr(bridge, "read_latest_command") else None
    if cmd is not None:
        assert cmd.action == "RESUME"
    else:
        raw_cmd = (settings.bridge_dir / "ea_command.json").read_text(encoding="utf-8")
        assert '"action": "RESUME"' in raw_cmd

    ctrl.runtime.mode = "pause"
    assert sync_initial_ea_mode(bridge, ctrl) == "PAUSE"


def test_configure_logging_mutes_noisy_pollers(monkeypatch, tmp_path) -> None:
    import logging
    from python.src import main as main_mod

    monkeypatch.setattr(main_mod, "PROJECT_ROOT", tmp_path)
    main_mod._configure_logging()
    for name in ("apscheduler", "httpx", "httpcore"):
        assert logging.getLogger(name).level == logging.WARNING


def test_build_application_schedules_retrain_weekdays_only(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        journal_db_path=tmp_path / "journal.db",
        runtime_state_path=tmp_path / "runtime_state.json",
        calendar_cache_path=tmp_path / "calendar_cache.json",
        telegram_bot_token="123456:TESTTOKEN",
    )
    ctrl = TelegramController(
        settings=settings,
        bridge=Mt5Bridge(settings.bridge_dir),
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=TradeJournal(settings.journal_db_path),
        ml_runner=SimpleNamespace(is_mode_verified=lambda mode: True),  # type: ignore[arg-type]
    )
    app = ctrl.build_application()
    retrain_jobs = [j for j in app.job_queue.jobs() if j.name == "scheduled_ml_retrain_job"]
    assert len(retrain_jobs) == 1
    # In APScheduler CronTrigger, days=(1,2,3,4,5) maps to mon,tue,wed,thu,fri
    trigger_str = str(retrain_jobs[0].job.trigger)
    assert "mon,tue,wed,thu,fri" in trigger_str
    assert retrain_jobs[0].job.misfire_grace_time == 14400
    assert retrain_jobs[0].job.coalesce is True


def _make_ea_state(
    ts: int,
    balance: float,
    equity: float,
    daily_pnl_usd: float = 0.0,
    daily_halt: bool = False,
):
    from python.src.schemas import EaState

    return EaState(
        updated_at_unix=ts,
        symbol="XAUUSDc",
        digits=3,
        bid=3700.0,
        ask=3700.2,
        spread_usd=0.20,
        currency="USC",
        balance=balance,
        equity=equity,
        free_margin=equity,
        daily_pnl_usd=daily_pnl_usd,
        paused=False,
        daily_halt=daily_halt,
        hmr_blackout=False,
    )


def test_weekly_2x_profit_reminder_fires_once_and_persists_across_restart(tmp_path) -> None:
    from datetime import datetime, timezone

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        journal_db_path=tmp_path / "journal.db",
        runtime_state_path=tmp_path / "runtime_state.json",
        calendar_cache_path=tmp_path / "calendar_cache.json",
        telegram_allowed_user_ids=[12345],
    )
    bridge = Mt5Bridge(settings.bridge_dir)
    journal = TradeJournal(settings.journal_db_path)
    ml_runner = SimpleNamespace(is_mode_verified=lambda mode: True)

    sent: list[str] = []

    async def fake_broadcast(ctx, text, reply_markup=None):  # noqa: ARG001
        sent.append(text)

    ctrl = TelegramController(
        settings=settings,
        bridge=bridge,
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=journal,
        ml_runner=ml_runner,  # type: ignore[arg-type]
    )
    ctrl._broadcast = fake_broadcast  # type: ignore[method-assign]

    mon_utc = datetime(2026, 12, 7, 8, 0, tzinfo=timezone.utc)
    st_start = _make_ea_state(int(mon_utc.timestamp()), balance=4000.0, equity=4000.0)
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), st_start, now_utc=mon_utc))
    assert len(sent) == 0
    assert ctrl.runtime.weekly_start_balance == 4000.0

    # Hit 2.025x on Friday -> fires once
    fri_utc = datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc)
    st_2x = _make_ea_state(int(fri_utc.timestamp()), balance=8100.0, equity=8100.0)
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), st_2x, now_utc=fri_utc))
    assert len(sent) == 1
    assert "WEEKLY 2x TARGET HIT" in sent[0]
    assert "more than enough" in sent[0]

    # Repeat poll in same week -> no duplicate
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), st_2x, now_utc=fri_utc))
    assert len(sent) == 1

    # Restart -> still no duplicate in same ISO week
    ctrl_restarted = TelegramController(
        settings=settings,
        bridge=bridge,
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=journal,
        ml_runner=ml_runner,  # type: ignore[arg-type]
    )
    ctrl_restarted._broadcast = fake_broadcast  # type: ignore[method-assign]
    asyncio.run(ctrl_restarted._check_profit_and_drawdown_alerts(SimpleNamespace(), st_2x, now_utc=fri_utc))
    assert len(sent) == 1

    # Next ISO week Monday -> re-anchors to 8100, does NOT alert at 8500, DOES alert at 16200
    next_mon = datetime(2026, 12, 14, 8, 0, tzinfo=timezone.utc)
    st_next_w = _make_ea_state(int(next_mon.timestamp()), balance=8500.0, equity=8500.0)
    asyncio.run(ctrl_restarted._check_profit_and_drawdown_alerts(SimpleNamespace(), st_next_w, now_utc=next_mon))
    assert len(sent) == 1
    assert ctrl_restarted.runtime.weekly_start_balance == 8500.0

    st_next_2x = _make_ea_state(int(next_mon.timestamp()) + 3600, balance=17000.0, equity=17000.0)
    asyncio.run(ctrl_restarted._check_profit_and_drawdown_alerts(SimpleNamespace(), st_next_2x, now_utc=next_mon))
    assert len(sent) == 2


def test_daily_drawdown_tiers_peak_giveback_and_halt_alerts(tmp_path) -> None:
    from datetime import datetime, timezone

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        journal_db_path=tmp_path / "journal.db",
        runtime_state_path=tmp_path / "runtime_state.json",
        calendar_cache_path=tmp_path / "calendar_cache.json",
        telegram_allowed_user_ids=[12345],
    )
    ctrl = TelegramController(
        settings=settings,
        bridge=Mt5Bridge(settings.bridge_dir),
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=TradeJournal(settings.journal_db_path),
        ml_runner=SimpleNamespace(is_mode_verified=lambda mode: True),  # type: ignore[arg-type]
    )
    sent: list[str] = []

    async def fake_broadcast(ctx, text, reply_markup=None):  # noqa: ARG001
        sent.append(text)

    ctrl._broadcast = fake_broadcast  # type: ignore[method-assign]

    day1 = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)
    # Day start 5000 -> drop -6% (-300)
    st_dd5 = _make_ea_state(int(day1.timestamp()), balance=5000.0, equity=4700.0, daily_pnl_usd=-300.0)
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), st_dd5, now_utc=day1))
    assert len(sent) == 1
    assert "DAILY DRAWDOWN -6.0%" in sent[0]
    assert "Tier -5%" in sent[0]

    # Repeat -6% -> no duplicate
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), st_dd5, now_utc=day1))
    assert len(sent) == 1

    # Drop -11% (-550) -> fires Tier -10%
    st_dd10 = _make_ea_state(int(day1.timestamp()) + 60, balance=5000.0, equity=4450.0, daily_pnl_usd=-550.0)
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), st_dd10, now_utc=day1))
    assert len(sent) == 2
    assert "Tier -10%" in sent[1]

    # Halt tripped -> fires once
    st_halt = _make_ea_state(int(day1.timestamp()) + 120, balance=4250.0, equity=4250.0, daily_pnl_usd=-750.0, daily_halt=True)
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), st_halt, now_utc=day1))
    assert len(sent) == 3
    assert "DAILY DRAWDOWN HALT TRIGGERED" in sent[2]

    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), st_halt, now_utc=day1))
    assert len(sent) == 3

    # Day 2: jump directly to -12% -> single alert for highest crossed tier (-10%)
    day2 = datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc)
    st_jump = _make_ea_state(int(day2.timestamp()), balance=5000.0, equity=4400.0, daily_pnl_usd=-600.0)
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), st_jump, now_utc=day2))
    assert len(sent) == 4
    assert "Tier -10%" in sent[3]

    # Day 3: rally realized balance to 8000 (peak), then drop to 7100 (-11.25% from peak) -> peak giveback warn
    day3 = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)
    st_d3_start = _make_ea_state(int(day3.timestamp()), balance=5000.0, equity=5000.0, daily_pnl_usd=0.0)
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), st_d3_start, now_utc=day3))
    st_d3_peak = _make_ea_state(int(day3.timestamp()) + 60, balance=8000.0, equity=8000.0, daily_pnl_usd=3000.0)
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), st_d3_peak, now_utc=day3))
    assert len(sent) == 4
    st_d3_giveback = _make_ea_state(int(day3.timestamp()) + 120, balance=7100.0, equity=7100.0, daily_pnl_usd=2100.0)
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), st_d3_giveback, now_utc=day3))
    assert len(sent) == 5
    assert "INTRADAY PROFIT GIVEBACK -11.2%" in sent[4]


def test_build_application_schedules_saturday_weekly_audit_job(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        journal_db_path=tmp_path / "journal.db",
        runtime_state_path=tmp_path / "runtime_state.json",
        calendar_cache_path=tmp_path / "calendar_cache.json",
        telegram_bot_token="123456:TESTTOKEN",
    )
    ctrl = TelegramController(
        settings=settings,
        bridge=Mt5Bridge(settings.bridge_dir),
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=TradeJournal(settings.journal_db_path),
        ml_runner=SimpleNamespace(is_mode_verified=lambda mode: True),  # type: ignore[arg-type]
    )
    app = ctrl.build_application()
    audit_jobs = [j for j in app.job_queue.jobs() if j.name == "scheduled_weekly_audit_job"]
    assert len(audit_jobs) == 1
    trigger_str = str(audit_jobs[0].job.trigger)
    assert "day_of_week='sat'" in trigger_str
    assert "hour='2'" in trigger_str
    assert audit_jobs[0].job.misfire_grace_time == 14400
    assert audit_jobs[0].job.coalesce is True


def test_scheduled_weekly_audit_job_broadcasts_and_saves_markdown(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        journal_db_path=tmp_path / "journal.db",
        runtime_state_path=tmp_path / "runtime_state.json",
        calendar_cache_path=tmp_path / "calendar_cache.json",
        telegram_allowed_user_ids=[12345],
    )
    bridge = Mt5Bridge(settings.bridge_dir)
    journal = TradeJournal(settings.journal_db_path)
    ctrl = TelegramController(
        settings=settings,
        bridge=bridge,
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=journal,
        ml_runner=SimpleNamespace(is_mode_verified=lambda mode: True),  # type: ignore[arg-type]
    )
    sent: list[str] = []

    async def fake_broadcast(ctx, text, reply_markup=None):  # noqa: ARG001
        sent.append(text)

    ctrl._broadcast = fake_broadcast  # type: ignore[method-assign]
    asyncio.run(ctrl.scheduled_weekly_audit_job(SimpleNamespace()))  # type: ignore[arg-type]
    assert len(sent) == 1
    assert "WEEKLY EA AUDIT" in sent[0]
    saved_files = list((tmp_path / "weekly_audits").glob("audit_*.md"))
    assert len(saved_files) == 1


def test_cmd_audit_replies_with_scorecard(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        journal_db_path=tmp_path / "journal.db",
        runtime_state_path=tmp_path / "runtime_state.json",
        calendar_cache_path=tmp_path / "calendar_cache.json",
        telegram_allowed_user_ids=[12345],
    )
    ctrl = TelegramController(
        settings=settings,
        bridge=Mt5Bridge(settings.bridge_dir),
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=TradeJournal(settings.journal_db_path),
        ml_runner=SimpleNamespace(is_mode_verified=lambda mode: True),  # type: ignore[arg-type]
    )
    reply_mock = AsyncMock()
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=12345),
        message=SimpleNamespace(reply_text=reply_mock),
    )
    asyncio.run(ctrl.cmd_audit(update, SimpleNamespace()))  # type: ignore[arg-type]
    reply_mock.assert_awaited_once()
    assert "WEEKLY EA AUDIT" in reply_mock.call_args.args[0]


def test_weekly_2x_auto_pause_toggle_and_keep_chasing_callback(tmp_path) -> None:
    from datetime import datetime, timezone

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        ml_models_dir=tmp_path / "models",
        journal_db_path=tmp_path / "journal.db",
        runtime_state_path=tmp_path / "runtime_state.json",
        calendar_cache_path=tmp_path / "calendar_cache.json",
        telegram_allowed_user_ids=[12345],
        default_execution_mode="auto",
    )
    bridge = Mt5Bridge(settings.bridge_dir)
    bridge.ensure_dir()
    ctrl = TelegramController(
        settings=settings,
        bridge=bridge,
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=TradeJournal(settings.journal_db_path),
        ml_runner=SimpleNamespace(is_mode_verified=lambda mode: True),  # type: ignore[arg-type]
    )
    sent: list[str] = []

    async def fake_broadcast(ctx, text, reply_markup=None):  # noqa: ARG001
        sent.append(text)

    ctrl._broadcast = fake_broadcast  # type: ignore[method-assign]
    assert ctrl.runtime.weekly_auto_pause_at_2x is False

    # Toggle ON via callback
    q_toggle = SimpleNamespace(
        data="menu:toggle_auto_pause_2x",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(reply_text=AsyncMock()),
    )
    u_toggle = SimpleNamespace(effective_user=SimpleNamespace(id=12345), callback_query=q_toggle)
    asyncio.run(ctrl.handle_callback(u_toggle, SimpleNamespace()))  # type: ignore[arg-type]
    assert ctrl.runtime.weekly_auto_pause_at_2x is True

    # Hit 2x -> auto-pauses EA and switches mode to pause
    mon = datetime(2026, 12, 14, 8, 0, tzinfo=timezone.utc)
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), _make_ea_state(int(mon.timestamp()), 4000.0, 4000.0), now_utc=mon))
    fri = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    asyncio.run(ctrl._check_profit_and_drawdown_alerts(SimpleNamespace(), _make_ea_state(int(fri.timestamp()), 8200.0, 8200.0), now_utc=fri))
    assert ctrl.runtime.mode == "pause"
    assert '"action": "PAUSE"' in (settings.bridge_dir / "ea_command.json").read_text(encoding="utf-8")
    assert "Auto-paused EA to protect your 2x flip" in sent[0]

    # Test menu:keep_chasing callback
    ctrl.runtime.mode = "auto"
    q_keep = SimpleNamespace(
        data="menu:keep_chasing",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(reply_text=AsyncMock()),
    )
    u_keep = SimpleNamespace(effective_user=SimpleNamespace(id=12345), callback_query=q_keep)
    asyncio.run(ctrl.handle_callback(u_keep, SimpleNamespace()))  # type: ignore[arg-type]
    assert ctrl.runtime.mode == "auto"
    assert "Keep Chasing Confirmed" in q_keep.edit_message_text.call_args.args[0]


def test_macro_line_in_analysis_caption_and_smc_card(tmp_path: Path) -> None:
    from python.src.schemas import MacroContext, SmcSnapshot, TimeframeStructure

    ctrl = _make_controller(tmp_path, default_mode="auto")
    market, report = _sample_market_and_report()
    d1_struct = TimeframeStructure(
        timeframe="D1", trend="BULLISH", last_event="BOS_UP",
        swing_high=3950.0, swing_low=3780.0, premium_discount_ratio=0.35,
    )
    h4_struct = TimeframeStructure(
        timeframe="H4", trend="BULLISH", last_event="BOS_UP",
        swing_high=3900.0, swing_low=3820.0, premium_discount_ratio=0.30,
    )
    smc_with_macro = SmcSnapshot(
        symbol="XAUUSDm",
        current_price=3844.0,
        atr_h1_14=12.0,
        h4=h4_struct,
        h1=h4_struct,
        m15=h4_struct,
        d1=d1_struct,
        macro=MacroContext(
            d1_trend="BULLISH",
            d1_ema_bias="BULLISH",
            d1_pd=0.35,
            h4_trend="BULLISH",
            h4_pd=0.30,
            macro_bias="BULLISH",
            h4_ote_side="BUY_OTE",
            h4_ote_low=3837.12,
            h4_ote_high=3850.56,
            h4_second_bottom=True,
            h4_second_top=False,
        ),
        htf_aligned_bias="BULLISH",
    )
    report_with_macro = report.model_copy(update={"smc_snapshot": smc_with_macro})
    caption = ctrl._format_analysis_caption(report_with_macro, "■ INTRADAY_MODE + V3 SMC · BRIEF")
    assert len(caption) <= 1024
    assert "<b>MACRO</b>" in caption
    assert "BUY_OTE" in caption
    assert "2ndBtm" in caption

    full_report = ctrl._format_report(report_with_macro, "■ FULL BRIEF")
    assert "<b>MACRO</b>" in full_report
    assert "D1 <code>BULLISH</code>" in full_report


def test_stats_account_switcher_callbacks(tmp_path: Path) -> None:
    import asyncio
    from types import SimpleNamespace
    from python.src.bridge import Mt5Bridge
    from python.src.config import Settings
    from python.src.journal import TradeJournal
    from python.src.schemas import EaClosedDeal
    from python.src.telegram_bot import TelegramController

    settings = Settings(
        _env_file=None,
        bridge_dir=tmp_path / "bridge",
        journal_db_path=tmp_path / "journal.db",
        telegram_allowed_user_ids=[12345],
    )
    bridge = Mt5Bridge(settings.bridge_dir)
    bridge.ensure_dir()
    journal = TradeJournal(settings.journal_db_path)
    journal.sync_closed_deals(
        "XAUUSDc",
        [EaClosedDeal(pos_id=101, side="BUY", volume=0.40, close_price=3680.0, net_pnl=500.0, closed_at=1796800100, magic=20261114)],
        active_tickets=set(),
        account_id="160223958",
    )
    journal.sync_closed_deals(
        "XAUUSDc",
        [EaClosedDeal(pos_id=102, side="SELL", volume=0.30, close_price=3690.0, net_pnl=-100.0, closed_at=1796800200, magic=20261114)],
        active_tickets=set(),
        account_id="443104369",
    )

    class _Feed:
        symbol = "XAUUSDc"
        def get_account_login(self) -> str:
            return "443104369"
        def fetch_closed_deals(self, days=None):
            return [], set()

    ctrl = TelegramController(
        settings=settings,
        bridge=bridge,
        analyst=SimpleNamespace(),  # type: ignore[arg-type]
        journal=journal,
        ml_runner=SimpleNamespace(mt5_feed=_Feed()),  # type: ignore[arg-type]
    )
    ctrl.runtime.account_currency = "USC"

    kb_all = ctrl._stats_keyboard(selected_account=None)
    cbs = [btn.callback_data for row in kb_all.inline_keyboard for btn in row]
    assert "stats:all" in cbs
    assert "stats:acct:160223958" in cbs
    assert "stats:acct:443104369" in cbs

    edited: list[tuple[str, object]] = []

    class _DummyQuery:
        def __init__(self, data: str) -> None:
            self.data = data
            self.message = SimpleNamespace(chat_id=12345)
        async def answer(self, *args, **kwargs):
            return None
        async def edit_message_text(self, text: str, reply_markup=None, **kwargs):
            edited.append((text, reply_markup))

    update_acct = SimpleNamespace(effective_user=SimpleNamespace(id=12345), callback_query=_DummyQuery("stats:acct:160223958"))
    asyncio.run(ctrl.handle_callback(update_acct, SimpleNamespace()))  # type: ignore[arg-type]
    assert "SCOPE</b>     <code>#160223958</code>" in edited[-1][0]
    assert "+500.00 USC" in edited[-1][0]

    update_all = SimpleNamespace(effective_user=SimpleNamespace(id=12345), callback_query=_DummyQuery("stats:all"))
    asyncio.run(ctrl.handle_callback(update_all, SimpleNamespace()))  # type: ignore[arg-type]
    assert "ALL ACCOUNTS (2)" in edited[-1][0]
    assert "+400.00 USC" in edited[-1][0]


def test_watch_ea_state_job_mtime_gating(tmp_path: Path) -> None:
    import json
    import time as _time
    from unittest.mock import MagicMock

    settings = Settings(
        _env_file=None,
        mt5_common_files_dir=tmp_path / "bridge",
        journal_db_path=tmp_path / "journal.db",
        runtime_state_path=tmp_path / "runtime_state.json",
        telegram_bot_token="123:test",
        telegram_allowed_user_ids=[12345],
    )
    bridge = Mt5Bridge(settings.bridge_dir)
    bridge.ensure_dir()
    state_data = {
        "updated_at_unix": int(_time.time()),
        "symbol": "XAUUSDc",
        "digits": 3,
        "bid": 3600.0,
        "ask": 3600.2,
        "spread_usd": 0.2,
        "currency": "USC",
        "balance": 3000.0,
        "equity": 3000.0,
        "free_margin": 3000.0,
        "daily_pnl_usd": 0.0,
        "paused": False,
        "daily_halt": False,
        "hmr_blackout": False,
        "positions": [],
        "pending_orders": [],
        "closed_deals": [],
    }
    bridge.state_path.write_text(json.dumps(state_data), encoding="utf-8")

    ctrl = TelegramController(
        settings=settings,
        bridge=bridge,
        analyst=MagicMock(),
        journal=TradeJournal(settings.journal_db_path),
    )
    real_read = bridge.read_ea_state
    read_spy = MagicMock(side_effect=real_read)
    ctrl.bridge.read_ea_state = read_spy  # type: ignore[method-assign]
    ctx = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))

    # 1st call: reads and initializes
    asyncio.run(ctrl.watch_ea_state_job(ctx))  # type: ignore[arg-type]
    assert read_spy.call_count == 1

    # 2nd call with unchanged file: skipped via mtime+size check
    asyncio.run(ctrl.watch_ea_state_job(ctx))  # type: ignore[arg-type]
    assert read_spy.call_count == 1

    # Rewrite with updated payload (different size/mtime): triggers read immediately
    state_data["equity"] = 3050.55
    state_data["updated_at_unix"] = int(_time.time()) + 1
    bridge.state_path.write_text(json.dumps(state_data), encoding="utf-8")
    asyncio.run(ctrl.watch_ea_state_job(ctx))  # type: ignore[arg-type]
    assert read_spy.call_count == 2








