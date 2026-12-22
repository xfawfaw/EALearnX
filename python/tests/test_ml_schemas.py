from python.src.config import Settings
from python.src.schemas import EaSignalPayload, MlMetricsSummary, MlPrediction


def test_ea_signal_payload_has_max_hold_default_and_override():
    default_sig = EaSignalPayload(
        signal_id="sig1",
        generated_at_unix=1700000000,
        expires_at_unix=1700000900,
    )
    assert default_sig.max_hold_until_unix == 0
    assert default_sig.tp1_price == 0.0
    assert default_sig.trail_atr_usd == 0.0

    ml_sig = EaSignalPayload(
        signal_id="sig2",
        generated_at_unix=1700000000,
        expires_at_unix=1700000900,
        order_intent="MARKET_BUY",
        trade_allowed=True,
        sl_price=3840.0,
        tp_price=3870.0,
        tp1_price=3856.0,
        trail_atr_usd=6.0,
        max_hold_until_unix=1700028800,
        strategy_mode="INTRADAY_MODE",
        regime="TRENDING",
    )
    assert ml_sig.max_hold_until_unix == 1700028800
    assert ml_sig.tp1_price == 3856.0
    assert ml_sig.trail_atr_usd == 6.0
    assert ml_sig.strategy_mode == "INTRADAY_MODE"
    assert ml_sig.regime == "TRENDING"


def test_ml_models_and_settings_defaults(tmp_path):
    summary = MlMetricsSummary(
        mode="INTRADAY_MODE",
        trained_at_unix=1700000000,
        oos_trades=45,
        oos_win_rate=0.58,
        oos_profit_factor=1.38,
        oos_net_pnl_usd=18.5,
        chosen_threshold=0.55,
        verified_for_live=True,
    )
    pred = MlPrediction(
        mode="INTRADAY_MODE",
        bar_time_unix=1700000000,
        timeframe="M5",
        regime="TRENDING",
        regime_probs={"TRENDING": 0.82, "RANGING": 0.12, "VOLATILE": 0.06},
        prob_long=0.68,
        prob_short=0.22,
        threshold=0.55,
        order_intent="MARKET_BUY",
        confidence=68,
        entry_price=3850.0,
        sl_price=3845.5,
        tp_price=3856.75,
        max_hold_until_unix=1700007200,
        reason="M15 bull trend + M5 breakout",
        verified_for_live=True,
    )
    s = Settings(_env_file=None, ml_models_dir=tmp_path / "models")
    assert summary.verified_for_live is True
    assert summary.fail_reason == ""
    assert pred.order_intent == "MARKET_BUY"
    assert s.default_strategy_mode == "INTRADAY_MODE"
    assert s.nightly_retrain_modes_list() == ["INTRADAY_MODE"]
    assert s.mt5_symbol == "XAUUSDm"
    assert s.require_killzone is True
    assert s.ml_spread_cost_usd == 0.30
    assert s.ml_min_profit_factor == 1.05
    assert s.ml_min_oos_trades == 12
    assert s.ml_m15_bars == 12000
    assert s.ml_m5_bars == 30000
    assert s.ml_poll_interval_seconds == 1
    assert s.ml_state_watch_interval_seconds == 2
    assert s.ml_retrain_hour_utc == 22
    assert s.ml_min_sl_usd == 8.5
    assert s.ml_max_sl_usd == 15.0
    assert s.ml_tiered_min_sl_usd == 6.0
    assert s.ml_tiered_sl_prob_boost == 0.04
    assert s.ml_pre_be_timestop_minutes == 30
    assert s.ml_cent_lot_min == 0.42
    assert s.ml_cent_lot_max == 0.56
    assert s.ml_lot_scale_base_equity == 5000.0
    assert s.ml_lot_scale_min_mult == 0.50
    assert s.ml_lot_scale_max_mult == 1.50
    assert s.ml_lot_hard_cap == 0.84
    assert s.ml_smc_gate_enabled is True
    assert s.ml_htf_ema_veto is False
    assert s.ml_killzone_threshold_floor == 0.41
    assert s.ml_killzone_threshold_cap == 0.42
    assert s.ml_off_killzone_threshold_boost == 0.02
    assert s.ml_min_prob_gap == 0.04
    assert s.ml_ny_min_prob_gap == 0.10
    assert s.ml_recency_decay == 1.0
    assert s.ml_flash_spike_atr_mult == 2.8
    assert s.ml_loss_cooldown_minutes == 30
    assert s.ml_sleeve2_enabled is True
    assert s.ml_sleeve2_min_prob == 0.40
    assert s.ml_sleeve2_min_gap == 0.03
    assert s.ml_h4_ranging_veto is True
    assert s.ml_block_ny_counter_trend is True
    assert s.ml_sleeve2_allow_layer is True


def test_legacy_strategy_mode_normalizes_to_intraday_mode(tmp_path) -> None:
    for legacy in ("M5_INTRADAY", "m5_intraday", "M15_PRECISION", "m15_precision", "INTRADAY_MODE"):
        s = Settings(_env_file=None, ml_models_dir=tmp_path / "models", default_strategy_mode=legacy)
        assert s.default_strategy_mode == "INTRADAY_MODE"
        assert s.nightly_retrain_modes_list() == ["INTRADAY_MODE"]


def test_dynamic_equity_lot_scaling(tmp_path) -> None:
    s = Settings(_env_file=None, ml_models_dir=tmp_path / "models")
    assert s.compute_equity_lot_multiplier(None) == 1.0
    assert s.estimate_scaled_lot(0.0, None) == (0.42, 1.0)
    assert s.estimate_scaled_lot(1.0, None) == (0.56, 1.0)

    assert s.compute_equity_lot_multiplier(3500.0) == 0.70
    assert s.estimate_scaled_lot(0.0, 3500.0) == (0.29, 0.70)
    assert s.estimate_scaled_lot(1.0, 3500.0) == (0.39, 0.70)

    assert s.compute_equity_lot_multiplier(1500.0) == 0.50
    assert s.estimate_scaled_lot(0.0, 1500.0) == (0.21, 0.50)
    assert s.estimate_scaled_lot(1.0, 1500.0) == (0.28, 0.50)

    assert s.compute_equity_lot_multiplier(6000.0) == 1.20
    assert s.estimate_scaled_lot(0.0, 6000.0) == (0.50, 1.20)
    assert s.estimate_scaled_lot(1.0, 6000.0) == (0.67, 1.20)

    assert s.compute_equity_lot_multiplier(9000.0) == 1.50
    assert s.estimate_scaled_lot(0.0, 9000.0) == (0.63, 1.50)
    assert s.estimate_scaled_lot(1.0, 9000.0) == (0.84, 1.50)

    s_disabled = Settings(_env_file=None, ml_models_dir=tmp_path / "models", ml_lot_scale_base_equity=0.0)
    assert s_disabled.compute_equity_lot_multiplier(9000.0) == 1.0


def test_estimate_scaled_lot_wide_sl_risk_cap(tmp_path) -> None:
    s = Settings(_env_file=None, ml_models_dir=tmp_path / "models")
    assert s.ml_max_risk_per_trade_pct == 9.0
    # Equity 5000 USC, 9% = 450 USC max risk; SL=$15 -> 450/(15*100) = 0.30 lot (caps 0.56)
    assert s.estimate_scaled_lot(1.0, 5000.0, sl_dist_usd=15.0) == (0.30, 1.0)
    # Normal SL=$8.50 -> 450/(8.5*100) = 0.529 -> caps 0.56 to 0.53; SL=$7.50 -> 0.60 > 0.56 so stays 0.56
    assert s.estimate_scaled_lot(1.0, 5000.0, sl_dist_usd=8.5) == (0.53, 1.0)
    assert s.estimate_scaled_lot(1.0, 5000.0, sl_dist_usd=7.5) == (0.56, 1.0)


def test_alert_settings_defaults_and_csv_parsing(tmp_path) -> None:
    s = Settings(_env_file=None, ml_models_dir=tmp_path / "models")
    assert s.weekly_profit_target_mult == 2.0
    assert s.weekly_auto_pause_at_2x is False
    assert s.daily_drawdown_warn_pcts == [5.0, 10.0]
    assert s.daily_peak_giveback_warn_pct == 10.0

    s_custom = Settings(
        _env_file=None,
        ml_models_dir=tmp_path / "models",
        daily_drawdown_warn_pcts="12, 4, 8, 8",
    )
    assert s_custom.daily_drawdown_warn_pcts == [4.0, 8.0, 12.0]
