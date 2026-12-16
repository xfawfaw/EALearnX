"""Main entrypoint for the EA-LearningX Python AI & Telegram control service."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from .analyst import GoldAnalyst
from .bridge import Mt5Bridge
from .config import PROJECT_ROOT, Settings
from .data_feeds import MarketDataFeeds
from .journal import TradeJournal
from .ml_engine import MlSignalRunner
from .mt5_feed import Mt5Feed
from .telegram_bot import TelegramController


def _configure_logging() -> None:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "bot.log"

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler = RotatingFileHandler(
        log_file, maxBytes=2 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(file_handler)
    if sys.stdout is not None:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        root.addHandler(stream_handler)

    for noisy in ("apscheduler", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def sync_initial_ea_mode(bridge: Mt5Bridge, controller: TelegramController) -> str:
    """Sync MT5 EA pause/resume state from restored controller runtime mode."""
    action = "PAUSE" if controller.runtime.mode == "pause" else "RESUME"
    bridge.send_command(action)
    return action


logger = logging.getLogger("ea_learningx")


def main() -> None:
    """Initialize bridge, feeds, journal, Gemini 4 Hydrogen analyst, and Telegram bot."""
    _configure_logging()
    settings = Settings()
    if not settings.telegram_allowed_user_ids:
        logger.warning(
            "TELEGRAM_ALLOWED_USER_IDS is empty; all Telegram commands will be rejected for safety."
        )

    bridge = Mt5Bridge(settings.bridge_dir)
    bridge.ensure_dir()

    journal = TradeJournal(settings.journal_db_path)

    logger.info("MT5 Common Files bridge directory: %s", settings.bridge_dir)
    logger.info("Journal DB: %s", settings.journal_db_path)

    feeds = MarketDataFeeds(
        finnhub_api_key=settings.finnhub_api_key,
        cache_path=settings.calendar_cache_path,
    )
    mt5_feed = Mt5Feed(symbol=settings.mt5_symbol)
    try:
        acct_id = mt5_feed.get_account_login()
        deals, active_tickets = mt5_feed.fetch_closed_deals()
        if deals:
            ea_state = bridge.read_ea_state()
            if ea_state is not None:
                active_tickets.update(p.ticket for p in ea_state.positions)
            journal.sync_closed_deals(
                settings.mt5_symbol, deals, active_tickets=active_tickets, account_id=acct_id
            )
            logger.info("Reconciled %d MT5 historical exit deals into journal.db (acct=%s)", len(deals), acct_id or "unknown")
    except Exception as exc:
        logger.warning("Startup MT5 journal reconciliation skipped: %s", exc)
    ml_runner = MlSignalRunner(
        settings=settings,
        mt5_feed=mt5_feed,
        feeds=feeds,
        bridge=bridge,
    )
    analyst = GoldAnalyst(settings=settings, feeds=feeds, journal=journal)
    controller = TelegramController(
        settings=settings,
        bridge=bridge,
        analyst=analyst,
        journal=journal,
        ml_runner=ml_runner,
    )
    sync_initial_ea_mode(bridge, controller)
    logger.info(
        "Model: %s | Mode: %s | Strategy=%s | Interval=%dm | KillZone=%s | MinConfluence=%d/5 | MinRR=1:%.1f",
        settings.gemini_model,
        controller.runtime.mode,
        controller.runtime.strategy_mode,
        settings.analysis_interval_minutes,
        settings.require_killzone,
        settings.min_confluence_score,
        settings.min_rr_ratio,
    )

    app = controller.build_application()
    logger.info("EA-LearningX Telegram & AI service running. Press Ctrl+C to stop.")
    app.run_polling()


if __name__ == "__main__":
    main()
