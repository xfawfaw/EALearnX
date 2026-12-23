# EA-LearningX

**Autonomous Gold (`XAUUSD` / `XAUUSDc`) trading system for Exness MetaTrader 5** combining a calibrated **XGBoost + GaussianHMM** ML engine, **V3 Institutional SMC Gate**, **MQL5 split-TP / Break-Even execution**, and a **Telegram remote control panel**.

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MetaTrader 5](https://img.shields.io/badge/MQL5-Exness_MT5-1E88E5)](mql5/Experts/EA_LearningX_Gold.mq5)
[![ML](https://img.shields.io/badge/ML-XGBoost_%2B_HMM-FF6F00)](python/src/ml_trainer.py)
[![Tests](https://img.shields.io/badge/Pytest-101_Passing-2EA44F)](python/tests/)
[![Platform](https://img.shields.io/badge/OS-Windows_PowerShell-0078D6?logo=windows&logoColor=white)](scripts/start_background.ps1)

[Architecture](#architecture) · [Strategy A++](#strategy-a) · [News Module](#post-news-continuation-module) · [Kill-Zones](#kill-zones--sessions) · [Weekly Audit & Alerts](#weekly-audit--proactive-alerts) · [Quickstart](#quickstart) · [Silent Background Mode](#silent-background-mode) · [Reference](#interactive-reference)

---

## Architecture

```mermaid
flowchart LR
    MT5["Exness MT5 Desktop<br/>(EA_LearningX_Gold.mq5)"] -->|"ea_state.json<br/>market_context.json"| IPC["Common Files IPC Bridge<br/>(EA-LearningX)"]
    IPC -->|"ai_signal.json<br/>ea_command.json"| MT5
    MT5 -.->|"Closed Bars & Deal History"| FEED["Mt5Feed & Full-History Sync<br/>(mt5_feed.py)"]
    FEED --> ML["ML Engine (INTRADAY_MODE)<br/>(41 Features + 3-State HMM + XGBoost)"]
    ML --> SMC["V3 SMC Gate<br/>(Live H1 P/D + OB/FVG/Sweep/CHoCH)"]
    SMC -->|"Validated Signal"| IPC
    FEED --> DB["SQLite Journal<br/>(data/journal.db)"]
    IPC --> TG["Telegram Controller<br/>(telegram_bot.py)"]
    DB --> TG
    GEMINI["Gemini Macro Analyst<br/>(Read-Only RSS + Calendar)"] --> TG
    NEWS["Post-News Continuation<br/>(news_trader.py · <=6% Risk)"] --> TG
    FEED -.->|"HMR Calendar & Price"| NEWS
```

- **MQL5 Execution Layer** ([EA_LearningX_Gold.mq5](mql5/Experts/EA_LearningX_Gold.mq5)): Tick + `2s` timer loop handling `MARKET_BUY`, `MARKET_SELL`, `BUY_LIMIT`, and `SELL_LIMIT` with live fill-price re-anchoring of `SL/TP1/TP2`, Variant E split-TP, Break-Even lock, `30m` pre-BE time-stop, **Max Entry-Drift Guard (`$1.50`)**, **Friday Pre-Close Flatten (`20:30 UTC` / `03:30 WIB`)**, **Triple-Tier Daily Halt (`15%` realized balance loss, `20%` emergency floating drawdown, OR `15%` intraday realized peak-balance giveback)** persisted in MT5 `GlobalVariable` (`LX_DAY_HALT`, cleared at UTC midnight or explicit `/unlock_halt`), persisted `g_paused_by_user` + 48-bit hashed command dedup across chart timeframe switches, dynamic equity-scaled Cent lots (`0.38–0.48 × clamp(Eq/3000, 0.50, 1.50)`, hard cap `0.72`, hard per-trade risk cap `InpMaxRiskPerTradePct = 12.0%`), `risk_lot_override` support, `Keep #<ticket>` protection, and Exness HMR blackout guard.
- **ML + V3 SMC Engine** ([ml_engine.py](python/src/ml_engine.py), [ml_trainer.py](python/src/ml_trainer.py), [smc.py](python/src/smc.py)): Computes 41 causal TA/SMC/HTF features + 3 forward-filtered `GaussianHMM` regime probabilities, scores Long/Short with **Symmetric Logit-Prior Calibrated `XGBoost` + Exponential Recency Decay (`ml_recency_decay = 1.0`)**, applies the tiered regime-gated `$6.00` SL floor (`Block RANGING` + `+0.04` prob boost below `$8.50`), and gates live auto-execution behind **3-fold purged expanding walk-forward OOS validation** (`30,000` M5 bars ≈ 5 months, spread-adjusted `$0.30`, `PF >= 1.05`, `OOS trades >= 12`) with automatic rollback.
- **Full-History Exness Sync & Watchdogs** ([mt5_feed.py](python/src/mt5_feed.py), [journal.py](python/src/journal.py), [telegram_bot.py](python/src/telegram_bot.py)): Reconciles complete MT5 `history_deals_get` exit deals (`profit + swap + commission + fee`) into `data/journal.db` with `signal_id ↔ ticket` attribution, BUY/SELL breakdown, and slippage tracking; syncs startup `PAUSE`/`RESUME` from persisted `data/runtime_state.json` (`sync_initial_ea_mode`), runs weekday-only nightly ML retrains (`Mon–Fri 22:00 UTC`), mutes `apscheduler`/`httpx` log noise, emits **Weekly 2x Profit Flip + Daily Minus / Peak-Giveback / Halt Telegram alerts**, and maintains disk-cached HMR calendar (`data/calendar_cache.json`) with stale-calendar and MT5-heartbeat watchdogs.
- **Read-Only Macro Analyst** ([analyst.py](python/src/analyst.py)): Synthesizes ForexFactory calendar + Yahoo/Investing RSS headlines + SMC map for Telegram `/analyze` briefs without overriding ML execution.

---

## Strategy A++

> [!TIP]
> **Active Strategy:** **`[■ Intraday Mode]`** (`INTRADAY_MODE`, sole strategy) + **`Auto`** + **`KillZone: ON`** in Telegram.

Live **Intraday Mode** (`INTRADAY_MODE`, M5 trigger + M15 HTF + H1/H4 structure) runs with:
- **Live `H1 P/D` & Institutional `0.75× ATR` SMC Gate (P1):** `evaluate_smc_ml_gate()` evaluates current closed M15 `px` inside the H1 swing range (`[swing_low, swing_high]`) and requires price within **`0.75× M15 ATR`** of an unmitigated **Volumetric/Displacement OB (`rvol >= 1.10`)**, **Breaker Block**, or **FVG** (or local Sweep/CHoCH, or London `07:00–12:00 UTC` PDH/PDL/Asia Judas `KeyRaid` with-trend only; un-swept liquidity pools do not trigger), with a **`0.50× M15 ATR` Opposing Headwind Veto** blocking entries straight into opposing OBs/FVGs.
- **H4 Ranging Chop Veto (`ml_h4_ranging_veto = True`):** Blocks fresh Sleeve 1 and Sleeve 2 entries whenever causal H4 market structure is `RANGING`, keeping capital out of low-follow-through consolidation chop.
- **NY Counter-Trend Guard (`ml_block_ny_counter_trend = True`):** Disables Sleeve 1 `inst_counter` reversal entries during `12:00–19:00 UTC` (NY session), while keeping trend continuation and London counter-trend reversals active.
- **Flash-Spike Guard & Loss-Only Cooldown:** Blocks fresh entries on extreme **`TR >= 2.8× ATR`** flash-candle spikes (`ml_flash_spike_atr_mult = 2.8`) and enforces a **`30 min` Loss-Only Same-Side Cooldown** (`ml_loss_cooldown_minutes = 30`) after a losing or manual-close exit without delaying winning continuations.
- **No Lagging M15 EMA Hard Veto (`ml_htf_ema_veto = False`):** `htf_ema_21_50_diff` remains an ML input feature, while directional structure gating is handled cleanly by the V3 SMC Gate.
- **Tiered Regime-Gated SL Window & Time-Stop:** Standard window **`$8.50–$15.00`** (`th = 0.42` in Kill-Zone). Tighter **`$6.00–$8.49`** setups are allowed **only** when HMM regime `!= RANGING` (`VOLATILE`/`TRENDING`) **and** winning ML probability `>= th + 0.04` (`0.46`). Blocks `< $6.00` and `> $15.00`; closes un-BE'd underwater positions after **`30 min`** (`InpPreBeTimeStopMin = 30`).
- **Variant E Split-TP + B2 Layering (`TP1Done`-Gated):** Closes `50%` at TP1 (`0.90× ATR`, `+$0.30` Break-Even lock on runner), trails the remaining `50%` runner by `1.25 × ATR`, and allows up to `4` stacked same-side layers only once existing positions have both hit TP1 (`tp1_done`) and locked Break-Even (preventing premature layering on manual early BE).
- **Session-Aware ML Gap Guard (`0.04` / NY `0.10`):** Requires `|P(win) - P(opp)| >= 0.04` in London & NY Late (`ml_min_prob_gap = 0.04`), tightening to **`>= 0.10`** during `12:00–17:00 UTC` (`19:00–00:00 WIB`, `ml_ny_min_prob_gap = 0.10`) to filter NY session chop while preserving high-conviction breakouts.
- **Sleeve 2 Trend-Continuation Momentum (`S2-E` — `ml_sleeve2_enabled = True`, `ml_sleeve2_allow_layer = True`):** When Sleeve 1 does not fire (e.g. one-way trend waterfalls blocked by `H1 P/D`, NY `0.10` gap, or NY counter-trend guard), [sleeve2.py](python/src/sleeve2.py) triggers a Kill-Zone entry on a fresh **QQE MOD (`6,5,3`)** momentum flip aligned with **Supertrend (`20, hl2, 3.8`)**, **H1 trend**, M5 candle body, and light ML directional agreement (`P(win) >= 0.40`, `gap >= 0.03`). When `ml_sleeve2_allow_layer = True`, Sleeve 2 can also add TP1+BE-gated same-side Kill-Zone layers (subject to the same 4-layer cap, H4 ranging veto, and spread guards).
- **Dynamic Equity-Scaled Cent Lots (Option A++):** Base **`0.38–0.48`** Cent lots (`60%` SMC confluence + `40%` ML edge) multiplied by `clamp(Equity / 3000.0, 0.50, 1.50)` — auto-scaling from `0.19–0.24` in drawdown, `0.38–0.48` at `3,000 USC`, up to **`0.57–0.72`** hard cap at `4,500+ USC`, capped at **`<= 12.0%` equity risk per trade** (`InpMaxRiskPerTradePct` / `ml_max_risk_per_trade_pct`) on wide stops and displayed live on MT5 (`Scale: X.XXx`) and Telegram.

| Parameter | `INTRADAY_MODE` (`Intraday Mode` — Live) |
|---|---|
| **Trigger / HTF** | `M5` closed bars + `M15` HTF features + `H1`/`H4` structure |
| **SL / TP1 / Layer TP1** | `1.5× ATR` / `0.90× ATR` / `1.25× ATR` |
| **Runner TP2 / Trail** | `6.0× ATR` / `1.25× ATR` (`+$0.30` BE) |
| **Max Hold (`H`)** | `24` bars (`2h`) |
| **OOS Gate** | `PF >= 1.05`, `trades >= 12` |

---

## Post-News Continuation Module

Implemented in [news_trader.py](python/src/news_trader.py) for high-impact USD releases (`CPI`, `FOMC`, `NFP`, `PPI`, `PCE`):

- **`T-35m` Automated Battle Plan:** Clusters same-minute USD releases, checks follow-up releases within `60m`, and sends a Telegram briefing combining ForexFactory forecast/previous, RSS macro sentiment, and the live H4/H1/M15 SMC map (`◈ News Plan` / `/news`).
- **`T+10m` to `T+55m` Continuation Scanner:** Waits for the Exness HMR blackout (`15m` pre / `10m` post) to clear and spread/wick volatility to stabilize before scanning for post-news continuation setups.
- **Strict Risk Caps:** Strictly **Confirm-only** (never auto-executes) and capped at **`<= 6%` equity risk** (`news_max_risk_pct = 6.0`) via `risk_lot_override`.

---

## Kill-Zones & Sessions

Configured in [sessions.py](python/src/sessions.py) (`REQUIRE_KILLZONE=true`):

| Window | UTC | WIB (`UTC+7`) | Behavior |
|---|---|---|---|
| **London Kill Zone** | `07:00 – 11:00` | `14:00 – 18:00` | **Active** (`th = 0.42`, `+0.04` in `$6.00–$8.49` SL tier) |
| **Pre-NY Lull** | `11:00 – 12:00` | `18:00 – 19:00` | Blocked when `KillZone: ON` |
| **NY / Overlap Kill Zone** | `12:00 – 19:00` | `19:00 – 02:00` | **Active** (`th = 0.42`, `gap >= 0.10` for `19:00–00:00 WIB`, `0.04` for `00:00–02:00 WIB`) |
| **Daily Rollover Block** | `21:00 – 23:00` | `04:00 – 06:00` | Blocked (spread spike guard) |
| **Friday Late Guard** | `>= 15:00` Fri | `>= 22:00` Fri | Blocked (pre-weekend liquidity & gap guard) |
| **Weekend Closed** | Fri `21:55` – Sun `22:00` | Sat `04:55` – Mon `05:00` | Market closed |
| **Exness HMR News Guard** | `15m` pre / `10m` post | `15m` pre / `10m` post | High-impact USD news blackout |

---

## Weekly Audit & Proactive Alerts

- **Weekly `2x` Profit Flip Reminder:** Tracks realized `balance` against the UTC ISO-week Monday anchor (persisted in `data/runtime_state.json`). Fires **once per week** when `balance >= weekly_start_balance * 2.0` (`weekly_profit_target_mult = 2.0`) with **`⏸ Pause for Week`** / **`▶ Keep Chasing`** buttons, plus an optional **`2x Auto-Pause: ON/OFF`** toggle (`weekly_auto_pause_at_2x = False` by default).
- **Daily Minus, Peak-Giveback & Halt Alerts:** Fires **once per tier per UTC day** on floating daily minus (`-5%` / `-10%` via `daily_drawdown_warn_pcts`), intraday realized profit-giveback (`-10%` from intraday peak via `daily_peak_giveback_warn_pct`), and `🛑` when the EA's daily halt trips.
- **Weekly Performance Audit CLI ([weekly_audit.py](scripts/weekly_audit.py)) & Saturday Telegram Delivery:** Automatically reconciles MT5 deals, archives the markdown report to `data/weekly_audits/`, and broadcasts a mobile HTML scorecard (including **Live-vs-OOS Drift** tracking) to Telegram every **Saturday at `09:00 WIB` (`02:00 UTC`)** (or anytime via `/audit`). Manual CLI:
  ```powershell
  .\.venv\Scripts\python.exe scripts\weekly_audit.py --save
  ```

---

## Quickstart

> [!WARNING]
> Algorithmic `XAUUSD` trading carries substantial financial risk, especially around high-impact news and Exness HMR dynamic leverage windows. Always validate on **`Exness-MT5Trial`** demo before using real capital. Option A++ dynamic lots (`0.38–0.48` scaled by equity) are hard-capped at **`12.0%` risk per trade** (`InpMaxRiskPerTradePct = 12.0`) on wide stops, and the **Triple-Tier Daily Halt** trips at **`15%` realized balance loss** (`InpMaxDailyLossPct = 15.0`), **`20%` emergency floating drawdown** (`InpEmergencyFloatLossPct = 20.0`), or **`15%` intraday realized peak-balance giveback** (`InpPeakGivebackHaltPct = 15.0`), persisting until UTC midnight or `/unlock_halt`.

### 1. Configure `.env`
Copy [`.env.example`](.env.example) to `.env` and set your credentials:
- `GEMINI_API_KEY` — Google AI Studio key (read-only macro & SMC brief)
- `TELEGRAM_BOT_TOKEN` — From `@BotFather`
- `TELEGRAM_ALLOWED_USER_IDS` — Numeric Telegram ID from `@userinfobot`
- `MT5_SYMBOL` — `XAUUSDm` (Demo Standard) or `XAUUSDc` (Real Cent)
- `DEFAULT_EXECUTION_MODE` — `pause` (safe standby on boot)

### 2. Compile & Attach the MQL5 EA
```powershell
.\scripts\compile_ea.ps1
```
In **Exness MT5 Desktop**:
1. Enable **Algo Trading** (`Tools -> Options -> Expert Advisors -> Allow algorithmic trading`).
2. Open an `XAUUSD` / `XAUUSDm` / `XAUUSDc` chart (`M15` or `M5`).
3. Drag **`EA_LearningX_Gold`** onto the chart (when upgrading inputs, right-click chart -> **Expert List** -> **Properties** -> **Reset**).

### 3. Train & OOS-Validate ML Models
With Exness MT5 open and logged in:
```powershell
.\.venv\Scripts\python.exe .\scripts\train_ml.py
```

### 4. Start Silently in Background
```powershell
.\scripts\start_background.ps1
```
*(Or run interactively in the foreground via `.\scripts\run_bot.ps1`.)*

### 5. Resume & Monitor
- In **Telegram**: verify **`[■ Intraday Mode]`**, **`KillZone: ON`**, and tap **`Auto`** (saved to `data/runtime_state.json`, so `Auto`, strategy, and Kill-Zone preferences persist across restarts).
- On **MT5 Android**: log into the same Exness account to monitor open trades, `SL`, `BE`, and partial `TP` fills.

---

## Silent Background Mode

[start_background.ps1](scripts/start_background.ps1) launches the bot headlessly via `.venv\Scripts\pythonw.exe` (`-WindowStyle Hidden`) after calling [stop_bot.ps1](scripts/stop_bot.ps1) so there are zero Telegram `409 Conflict` errors. Once started, **you can close PowerShell and your IDE** and the service stays running independently as long as Windows and MT5 remain open.

| Task | Command |
|---|---|
| **Start / Restart silently** | `.\scripts\start_background.ps1` |
| **Run weekly performance audit** | `.\.venv\Scripts\python.exe scripts\weekly_audit.py --save` |
| **Tail live logs** | `Get-Content .\logs\bot.log -Tail 20 -Wait` |
| **Stop background bot** | `.\scripts\stop_bot.ps1` |
| **Install Windows boot autostart** | `.\scripts\install_autostart.ps1` |
| **Remove Windows boot autostart** | `.\scripts\uninstall_autostart.ps1` |

---

## Interactive Reference

<details>
<summary><b>📱 Telegram Control Panel &amp; Slash Commands</b></summary>

| Control / Command | Purpose |
|---|---|
| `Auto` / `Confirm` / `Stop` | Switch execution mode (`/mode auto\|confirm\|pause`, persisted in `runtime_state.json`) |
| `Intraday Mode` | Single active ML strategy (`INTRADAY_MODE`, persisted in `runtime_state.json`) |
| `◈ Status` (`/status`) | Live bid/ask, balance, equity, daily PnL, and open positions |
| `◈ SMC Chart` (`/smc`) | Rendered chart card with H4/H1/M15 structure & OB/FVG/Liquidity zones |
| `◈ Stats` (`/stats`) | Reconciles full MT5 deal history; shows WR%, PF, realized PnL, BUY/SELL split, slippage, closed/open count |
| `/audit` | On-demand weekly EA scorecard (also sent automatically every Saturday `09:00 WIB` / `02:00 UTC`) |
| `◈ News Plan` (`/news`) | Macro Battle Plan & post-HMR continuation setups (`Confirm-only`, `<= 6%` risk) |
| `▸ Analyze Now` (`/analyze`) | Read-only Gemini macro/news + SMC briefing |
| `◈ ML Models` / `↻ Retrain ML` | Inspect OOS metrics or trigger live walk-forward retraining |
| `◐ KillZone: ON` (`/session on\|off`) | Toggle London/NY Kill-Zone gating |
| `■ Keep #<ticket>` | Pin a position so ML/time-stop logic leaves it untouched |
| `▪ Move BE` (`/be`) / `/unlock_halt` / `× Close All` | Move to Break-Even, clear persisted daily halt, or emergency close all |

</details>

<details>
<summary><b>⚙️ Key Configuration Defaults (.env &amp; MQL5)</b></summary>

| Setting | Default | Source |
|---|---|---|
| `ml_cent_lot_min` / `ml_cent_lot_max` / `ml_lot_hard_cap` | `0.38` / `0.48` / `0.72` | [config.py](python/src/config.py) |
| `ml_max_risk_per_trade_pct` / `InpMaxRiskPerTradePct` | `12.0%` | [config.py](python/src/config.py) / [EA_LearningX_Gold.mq5](mql5/Experts/EA_LearningX_Gold.mq5) |
| `ml_lot_scale_base_equity` / `min_mult` / `max_mult` | `3000.0` / `0.50x` / `1.50x` | [config.py](python/src/config.py) |
| `InpMinSplitLot` / `InpBaseLotMax` / `InpMaxLotSize` | `0.38` / `0.48` / `0.72` | [EA_LearningX_Gold.mq5](mql5/Experts/EA_LearningX_Gold.mq5) |
| `InpLotScaleBaseEq` / `MinMult` / `MaxMult` | `3000.0` / `0.50x` / `1.50x` | [EA_LearningX_Gold.mq5](mql5/Experts/EA_LearningX_Gold.mq5) |
| `ml_min_sl_usd` / `ml_tiered_min_sl_usd` / `ml_max_sl_usd` | `$8.50` / `$6.00` (`+0.04` prob, `NoRANGING`) / `$15.00` | [config.py](python/src/config.py) |
| `ml_pre_be_timestop_minutes` / `InpPreBeTimeStopMin` | `30` min | [config.py](python/src/config.py) / [EA_LearningX_Gold.mq5](mql5/Experts/EA_LearningX_Gold.mq5) |
| `InpMaxDailyLossPct` / `EmergencyFloat` / `PeakGiveback` | `15.0%` realized / `20.0%` floating / `15.0%` peak giveback | [EA_LearningX_Gold.mq5](mql5/Experts/EA_LearningX_Gold.mq5) |
| `weekly_profit_target_mult` / `weekly_auto_pause_at_2x` | `2.0x` / `False` | [config.py](python/src/config.py) |
| `InpMaxEntryDriftUSD` / `InpFridayFlattenHourUTC` | `$1.50` / `20:30 UTC` | [EA_LearningX_Gold.mq5](mql5/Experts/EA_LearningX_Gold.mq5) |
| `weekly_audit_enabled` / `weekly_audit_hour_utc` | `True` / `2` (`09:00 WIB` Sat) | [config.py](python/src/config.py) |
| `daily_drawdown_warn_pcts` / `daily_peak_giveback_warn_pct` | `[5.0%, 10.0%]` / `10.0%` | [config.py](python/src/config.py) |
| `news_trader_enabled` / `news_max_risk_pct` / `news_lead_brief_minutes` | `True` / `6.0%` / `35` min | [config.py](python/src/config.py) |
| `ml_htf_ema_veto` | `False` | [config.py](python/src/config.py) |
| `ml_killzone_threshold_floor` / `cap` | `0.41` / `0.42` | [config.py](python/src/config.py) |
| `ml_off_killzone_threshold_boost` | `+0.02` | [config.py](python/src/config.py) |
| `ml_min_prob_gap` / `ml_ny_min_prob_gap` | `0.04` / `0.10` | [config.py](python/src/config.py) |
| `ml_sleeve2_enabled` / `min_prob` / `min_gap` / `allow_layer` | `True` / `0.40` / `0.03` / `True` | [config.py](python/src/config.py) |
| `ml_h4_ranging_veto` / `ml_block_ny_counter_trend` | `True` / `True` | [config.py](python/src/config.py) |

</details>

<details>
<summary><b>📁 Repository Structure &amp; Test Suite</b></summary>

```text
EA-LearningX/
├── mql5/
│   ├── Experts/EA_LearningX_Gold.mq5   # Native MT5 execution & Variant E / BE / Risk EA
│   └── Include/JsonLite.mqh            # Lightweight MQL5 JSON parser
├── python/
│   ├── src/
│   │   ├── main.py                     # Service entrypoint + startup MT5 journal sync
│   │   ├── config.py                   # Pydantic Settings & strategy parameters
│   │   ├── mt5_feed.py                 # Closed-bar & full-history deal feed
│   │   ├── ml_features.py              # 41 causal TA/SMC/HTF features
│   │   ├── ml_regime.py                # Forward-filtered 3-state GaussianHMM
│   │   ├── ml_trainer.py               # Triple-Barrier + calibrated XGBoost + OOS gate
│   │   ├── ml_engine.py                # Live inference, SL floor & SMC orchestration
│   │   ├── smc.py                      # H4/H1/M15 structure, OB/FVG/Sweeps & live H1 P/D
│   │   ├── sessions.py                 # London/NY Kill-Zones, rollover & weekend blocks
│   │   ├── journal.py                  # SQLite trade & signal persistence
│   │   ├── weekly_audit.py             # Weekly scorecard & Markdown/HTML report engine
│   │   ├── analyst.py                  # Read-only Gemini macro & news brief
│   │   ├── chart_card.py               # Telegram chart image renderer
│   │   ├── bridge.py                   # Atomic Common\Files JSON IPC
│   │   ├── data_feeds.py               # ForexFactory calendar + RSS + disk cache + HMR
│   │   ├── news_trader.py              # T-35m Battle Plan & <=6% post-news continuation
│   │   ├── schemas.py                  # Pydantic IPC & ML schemas
│   │   └── telegram_bot.py             # Inline keyboard UI, alerts & commands
│   └── tests/                          # 97 unit & integration tests
├── scripts/
│   ├── compile_ea.ps1                  # MetaEditor64 compile & deploy to MT5 terminal
│   ├── train_ml.py                     # CLI walk-forward trainer & OOS validator
│   ├── weekly_audit.py                 # Weekly performance & health audit CLI
│   ├── start_background.ps1            # Detached silent pythonw.exe launcher
│   ├── run_bot.ps1                     # Foreground interactive launcher
│   ├── stop_bot.ps1                    # Stop running bot processes
│   ├── install_autostart.ps1           # Windows Startup shortcuts installer
│   └── uninstall_autostart.ps1         # Windows Startup shortcuts remover
├── .env.example
└── requirements.txt
```

Run the test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

</details>
