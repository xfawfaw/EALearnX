"""CLI to fetch live Exness XAUUSD history from MT5, train & walk-forward validate Intraday Mode."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.src.config import Settings
from python.src.ml_trainer import train_and_validate_mode
from python.src.mt5_feed import Mt5Feed


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & OOS-validate EA-LearningX Intraday Mode ML bundle.")
    parser.add_argument("--symbol", default=None, help="MT5 symbol name (defaults to settings.mt5_symbol)")
    parser.add_argument("--models-dir", type=Path, default=None, help="Output directory for .joblib bundles")
    args = parser.parse_args()

    settings = Settings()
    symbol = args.symbol or settings.mt5_symbol
    models_dir = args.models_dir or settings.ml_models_dir
    feed = Mt5Feed(symbol=symbol)

    try:
        m15_df = feed.fetch_closed_bars("M15", settings.ml_m15_bars)
        m5_df = feed.fetch_closed_bars("M5", settings.ml_m5_bars)
        h1_df = feed.fetch_closed_bars("H1", 3500)
        h4_df = feed.fetch_closed_bars("H4", 1000)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR fetching MT5 history ({symbol}): {exc}", file=sys.stderr)
        return 1
    finally:
        feed.shutdown()

    print(f"Symbol: {symbol} | Closed bars: M15={len(m15_df)} | M5={len(m5_df)} | H1={len(h1_df)} | H4={len(h4_df)}")
    print(
        f"Finalized Rules: V3_SMC={settings.ml_smc_gate_enabled} | Th(KZ/Off)={settings.ml_killzone_threshold_floor:.2f}/{settings.ml_killzone_threshold_floor + settings.ml_off_killzone_threshold_boost:.2f} | "
        f"B2_Layer=True | Lots={settings.ml_cent_lot_min:.2f}-{settings.ml_cent_lot_max:.2f} | "
        f"SL=${settings.ml_tiered_min_sl_usd:.2f}/${settings.ml_min_sl_usd:.2f}-${settings.ml_max_sl_usd:.2f} | "
        f"Gap={settings.ml_min_prob_gap:.2f}/NY={settings.ml_ny_min_prob_gap:.2f} | Decay={settings.ml_recency_decay:.1f} | PreBE_TS={settings.ml_pre_be_timestop_minutes}m | "
        f"Sleeve2={settings.ml_sleeve2_enabled}({settings.ml_sleeve2_min_prob:.2f}/{settings.ml_sleeve2_min_gap:.2f}, Layer={settings.ml_sleeve2_allow_layer}) | "
        f"H4RangeVeto={settings.ml_h4_ranging_veto} | BlockNYCT={settings.ml_block_ny_counter_trend}"
    )
    print(f"Models output dir : {models_dir}")
    print("-" * 78)

    common_cfg = {
        "models_dir": models_dir,
        "spread_cost_usd": settings.ml_spread_cost_usd,
        "min_pf": settings.ml_min_profit_factor,
        "min_trades": settings.ml_min_oos_trades,
        "require_killzone": settings.require_killzone,
        "min_sl_usd": settings.ml_min_sl_usd,
        "max_sl_usd": settings.ml_max_sl_usd,
        "tiered_min_sl_usd": settings.ml_tiered_min_sl_usd,
        "tiered_sl_prob_boost": settings.ml_tiered_sl_prob_boost,
        "pre_be_timestop_minutes": settings.ml_pre_be_timestop_minutes,
        "h1_df": h1_df,
        "h4_df": h4_df,
        "smc_gate_enabled": settings.ml_smc_gate_enabled,
        "use_htf_veto": settings.ml_htf_ema_veto,
        "killzone_threshold_floor": settings.ml_killzone_threshold_floor,
        "killzone_threshold_cap": settings.ml_killzone_threshold_cap,
        "off_killzone_threshold_boost": settings.ml_off_killzone_threshold_boost,
        "min_prob_gap": settings.ml_min_prob_gap,
        "ny_min_prob_gap": settings.ml_ny_min_prob_gap,
        "recency_decay": settings.ml_recency_decay,
        "flash_spike_atr_mult": settings.ml_flash_spike_atr_mult,
        "loss_cooldown_minutes": settings.ml_loss_cooldown_minutes,
        "sleeve2_enabled": settings.ml_sleeve2_enabled,
        "sleeve2_min_prob": settings.ml_sleeve2_min_prob,
        "sleeve2_min_gap": settings.ml_sleeve2_min_gap,
        "h4_ranging_veto": settings.ml_h4_ranging_veto,
        "block_ny_counter_trend": settings.ml_block_ny_counter_trend,
        "sleeve2_allow_layer": settings.ml_sleeve2_allow_layer,
        "b2_layering": True,
        "cent_lot_min": settings.ml_cent_lot_min,
        "cent_lot_max": settings.ml_cent_lot_max,
    }
    b_intraday = train_and_validate_mode(mode="INTRADAY_MODE", df=m5_df, htf_df=m15_df, **common_cfg)

    for b in (b_intraday,):
        m = b.metrics
        status = "VERIFIED" if m.verified_for_live else f"UNVERIFIED ({m.fail_reason})"
        off_th = round(min(0.95, m.chosen_threshold + settings.ml_off_killzone_threshold_boost), 2)
        print(
            f"{m.mode:<15} | OOS Trades={m.oos_trades:<4d} | WR={m.oos_win_rate * 100:5.1f}% | "
            f"PF={m.oos_profit_factor:5.2f} | Net({settings.ml_cent_lot_min:.2f}-{settings.ml_cent_lot_max:.2f})={m.oos_net_pnl_usd:+8.2f} | "
            f"Th={m.chosen_threshold:.2f}/{off_th:.2f} | {status}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
