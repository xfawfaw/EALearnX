"""Configuration management for EA-LearningX."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from .schemas import StrategyMode

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def default_mt5_common_dir() -> Path:
    """Resolve the default MT5 Common\\Files\\EA-LearningX path on Windows."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "MetaQuotes" / "Terminal" / "Common" / "Files" / "EA-LearningX"
    return Path.home() / "AppData" / "Roaming" / "MetaQuotes" / "Terminal" / "Common" / "Files" / "EA-LearningX"


class Settings(BaseSettings):
    """Application settings loaded from .env and environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini AI
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["gemini-3.1-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]
    )
    gemini_use_search_grounding: bool = False
    gemini_timeout_seconds: float = Field(default=20.0, ge=5.0, le=120.0)

    # Telegram Bot
    telegram_bot_token: str = ""
    telegram_allowed_user_ids: Annotated[list[int], NoDecode] = Field(default_factory=list)

    # MT5 Bridge & Symbol
    mt5_symbol: str = Field(default="XAUUSDm")
    mt5_common_files_dir: Path | None = None

    # Execution & Risk Controls
    default_execution_mode: Literal["auto", "confirm", "pause"] = "confirm"
    analysis_interval_minutes: int = Field(default=15, ge=5, le=240)
    signal_ttl_minutes: int = Field(default=45, ge=5, le=480)
    min_confidence: float = Field(default=0.70, ge=0.0, le=1.0)
    min_rr_ratio: float = Field(default=1.6, ge=1.0, le=10.0)
    min_confluence_score: int = Field(default=4, ge=1, le=5)
    require_killzone: bool = True
    allow_counter_h4: bool = False

    # ML & HMM / XGBoost Engine
    default_strategy_mode: StrategyMode = "INTRADAY_MODE"
    ml_models_dir: Path = Field(default=PROJECT_ROOT / "data" / "models")
    ml_nightly_retrain_modes: str = "INTRADAY_MODE"
    ml_spread_cost_usd: float = Field(default=0.30, ge=0.0)
    ml_min_profit_factor: float = Field(default=1.05, ge=1.0)
    ml_min_oos_trades: int = Field(default=12, ge=1)
    ml_m15_bars: int = Field(default=12000, ge=500)
    ml_m5_bars: int = Field(default=30000, ge=1000)
    ml_poll_interval_seconds: int = Field(default=1, ge=1, le=300)
    ml_state_watch_interval_seconds: int = Field(default=2, ge=1, le=60)
    ml_retrain_hour_utc: int = Field(default=22, ge=0, le=23)
    ml_min_sl_usd: float = Field(default=8.5, ge=0.0)
    ml_max_sl_usd: float = Field(default=15.0, gt=0.0)
    ml_tiered_min_sl_usd: float = Field(default=6.0, ge=0.0)
    ml_tiered_sl_prob_boost: float = Field(default=0.04, ge=0.0, le=0.30)
    ml_pre_be_timestop_minutes: int = Field(default=30, ge=0, le=240)
    ml_cent_lot_min: float = Field(default=0.38, gt=0.0)
    ml_cent_lot_max: float = Field(default=0.48, gt=0.0)
    ml_lot_scale_base_equity: float = Field(default=3000.0, ge=0.0)
    ml_lot_scale_min_mult: float = Field(default=0.50, gt=0.0)
    ml_lot_scale_max_mult: float = Field(default=1.50, gt=0.0)
    ml_lot_hard_cap: float = Field(default=0.72, gt=0.0)
    ml_max_risk_per_trade_pct: float = Field(default=12.0, ge=0.0, le=25.0)
    ml_smc_gate_enabled: bool = True
    ml_htf_ema_veto: bool = Field(default=False)
    ml_killzone_threshold_floor: float = Field(default=0.41, ge=0.0, le=0.95)
    ml_killzone_threshold_cap: float = Field(default=0.42, ge=0.0, le=0.95)
    ml_off_killzone_threshold_boost: float = Field(default=0.02, ge=0.0, le=0.30)
    ml_min_prob_gap: float = Field(default=0.04, ge=0.0, le=0.50)
    ml_ny_min_prob_gap: float = Field(default=0.10, ge=0.0, le=0.50)
    ml_recency_decay: float = Field(default=1.0, ge=0.0, le=5.0)
    ml_flash_spike_atr_mult: float = Field(default=2.8, ge=0.0, le=10.0)
    ml_loss_cooldown_minutes: int = Field(default=30, ge=0, le=240)
    ml_sleeve2_enabled: bool = Field(default=True)
    ml_sleeve2_min_prob: float = Field(default=0.40, ge=0.0, le=0.95)
    ml_sleeve2_min_gap: float = Field(default=0.03, ge=0.0, le=0.50)
    ml_h4_ranging_veto: bool = Field(default=True)
    ml_block_ny_counter_trend: bool = Field(default=True)
    ml_sleeve2_allow_layer: bool = Field(default=True)

    # Exness HMR Guard & Post-News Continuation Module
    hmr_pre_news_minutes: int = Field(default=15, ge=0, le=120)
    hmr_post_news_minutes: int = Field(default=10, ge=0, le=120)
    news_trader_enabled: bool = True
    news_max_risk_pct: float = Field(default=6.0, gt=0.0, le=10.0)
    news_lead_brief_minutes: int = Field(default=35, ge=5, le=120)

    # Weekly Profit Milestone & Daily Drawdown Alerts
    weekly_profit_target_mult: float = Field(default=2.0, ge=1.1, le=20.0)
    weekly_auto_pause_at_2x: bool = False
    daily_drawdown_warn_pcts: Annotated[list[float], NoDecode] = Field(
        default_factory=lambda: [5.0, 10.0]
    )
    daily_peak_giveback_warn_pct: float = Field(default=10.0, ge=0.0, le=50.0)
    weekly_audit_enabled: bool = True
    weekly_audit_hour_utc: int = Field(default=2, ge=0, le=23)  # 02:00 UTC = 09:00 WIB Saturday

    # Journal DB & Persistent Runtime Caches
    journal_db_path: Path = Field(default=PROJECT_ROOT / "data" / "journal.db")
    runtime_state_path: Path = Field(default=PROJECT_ROOT / "data" / "runtime_state.json")
    calendar_cache_path: Path = Field(default=PROJECT_ROOT / "data" / "calendar_cache.json")

    # Optional external API
    finnhub_api_key: str = ""

    @field_validator("telegram_allowed_user_ids", mode="before")
    @classmethod
    def _parse_allowed_ids(cls, value: object) -> list[int]:
        if value is None or value == "":
            return []
        if isinstance(value, int):
            return [value]
        if isinstance(value, list):
            return [int(v) for v in value]
        if isinstance(value, str):
            return [int(part.strip()) for part in value.split(",") if part.strip()]
        raise ValueError("Invalid TELEGRAM_ALLOWED_USER_IDS format")

    @field_validator("gemini_fallback_models", mode="before")
    @classmethod
    def _parse_fallback_models(cls, value: object) -> list[str]:
        if value is None or value == "":
            return ["gemini-3.1-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        raise ValueError("Invalid GEMINI_FALLBACK_MODELS format")

    @field_validator("daily_drawdown_warn_pcts", mode="before")
    @classmethod
    def _parse_dd_warn_pcts(cls, value: object) -> list[float]:
        if value is None or value == "":
            return [5.0, 10.0]
        if isinstance(value, (int, float)):
            vals = [float(value)]
        elif isinstance(value, list):
            vals = [float(v) for v in value]
        elif isinstance(value, str):
            vals = [float(part.strip()) for part in value.split(",") if part.strip()]
        else:
            raise ValueError("Invalid DAILY_DRAWDOWN_WARN_PCTS format")
        cleaned = sorted({v for v in vals if v > 0.0})
        return cleaned or [5.0, 10.0]

    @field_validator("mt5_common_files_dir", mode="before")
    @classmethod
    def _parse_bridge_dir(cls, value: object) -> Path | None:
        if value is None or str(value).strip() == "":
            return None
        return Path(str(value).strip())

    @field_validator("default_strategy_mode", mode="before")
    @classmethod
    def _normalize_strategy_mode(cls, value: object) -> str:
        if value is None:
            return "INTRADAY_MODE"
        s = str(value).strip().upper()
        if s in {"M5_INTRADAY", "M15_PRECISION", "INTRADAY_MODE", ""}:
            return "INTRADAY_MODE"
        return s

    @field_validator("ml_models_dir", mode="before")
    @classmethod
    def _parse_models_dir(cls, value: object) -> Path:
        if value is None or str(value).strip() == "":
            return PROJECT_ROOT / "data" / "models"
        return Path(str(value).strip())

    def nightly_retrain_modes_list(self) -> list[StrategyMode]:
        return ["INTRADAY_MODE"]

    def compute_equity_lot_multiplier(self, equity: float | None) -> float:
        """Return bounded equity-proportional lot multiplier (0.50x..1.50x around base equity)."""
        if self.ml_lot_scale_base_equity <= 0.0 or equity is None or equity <= 0.0:
            return 1.0
        low = self.ml_lot_scale_min_mult
        high = max(low, self.ml_lot_scale_max_mult)
        return max(low, min(high, float(equity) / self.ml_lot_scale_base_equity))

    def estimate_scaled_lot(
        self,
        lot_scale: float,
        equity: float | None = None,
        sl_dist_usd: float | None = None,
    ) -> tuple[float, float]:
        """Return (estimated_lot, equity_multiplier) matching MQL5 CalculateLotSize."""
        mult = self.compute_equity_lot_multiplier(equity)
        clamped = max(0.0, min(1.0, float(lot_scale)))
        base = self.ml_cent_lot_min + clamped * max(0.0, self.ml_cent_lot_max - self.ml_cent_lot_min)
        est = round(min(self.ml_lot_hard_cap, max(0.02, base * mult)), 2)
        if (
            sl_dist_usd is not None
            and sl_dist_usd > 0.0
            and equity is not None
            and equity > 0.0
            and self.ml_max_risk_per_trade_pct > 0.0
        ):
            risk_cap_lot = (float(equity) * (self.ml_max_risk_per_trade_pct / 100.0)) / (float(sl_dist_usd) * 100.0)
            est = round(min(est, max(0.02, risk_cap_lot)), 2)
        return est, mult

    @property
    def bridge_dir(self) -> Path:
        """Return the resolved MT5 Common Files bridge directory."""
        return self.mt5_common_files_dir or default_mt5_common_dir()
