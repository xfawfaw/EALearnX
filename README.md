# EA-LearningX

**Autonomous Gold (`XAUUSD` / `XAUUSDc`) trading system for Exness MetaTrader 5** combining a calibrated **XGBoost + GaussianHMM** ML engine, **V3 Institutional SMC Gate**, **MQL5 split-TP / Break-Even execution**, and a **Telegram remote control panel**.

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MetaTrader 5](https://img.shields.io/badge/MQL5-Exness_MT5-1E88E5)](mql5/Experts/EA_LearningX_Gold.mq5)
[![ML](https://img.shields.io/badge/ML-XGBoost_%2B_HMM-FF6F00)](python/src/ml_trainer.py)
[![Tests](https://img.shields.io/badge/Pytest-67_Passing-2EA44F)](python/tests/)
[![Platform](https://img.shields.io/badge/OS-Windows_PowerShell-0078D6?logo=windows&logoColor=white)](scripts/start_background.ps1)

[Architecture](#architecture) · [Strategy A++](#strategy-a) · [Kill-Zones](#kill-zones--sessions) · [Quickstart](#quickstart) · [Silent Background Mode](#silent-background-mode) · [Reference](#interactive-reference)

---

## Architecture

```mermaid
flowchart LR
    MT5["Exness MT5 Desktop<br/>(EA_LearningX_Gold.mq5)"] -->|"ea_state.json<br/>market_context.json"| IPC["Common Files IPC Bridge<br/>(EA-LearningX)"]
    IPC -->|"ai_signal.json<br/>ea_command.json"| MT5
    MT5 -.->|"Closed Bars & Deal History"| FEED["Mt5Feed & Full-History Sync<br/>(mt5_feed.py)"]
    FEED --> ML["ML Engine (M5_INTRADAY / M15_PRECISION)<br/>(41 Features + 3-State HMM + XGBoost)"]
    ML --> SMC["V3 SMC Gate<br/>(Live H1 P/D + OB/FVG/Sweep/CHoCH)"]
    SMC -->|"Validated Signal"| IPC
    FEED --> DB["SQLite Journal<br/>(data/journal.db)"]
    IPC --> TG["Telegram Controller<br/>(telegram_bot.py)"]
    DB --> TG
    GEMINI["Gemini Macro Analyst<br/>(Read-Only RSS + Calendar)"] --> TG
```

- **MQL5 Execution Layer** ([EA_LearningX_Gold.mq5](mql5/Experts/EA_LearningX_Gold.mq5)): Tick + `2s` timer loop handling `MARKET_BUY`, `MARKET_SELL`, `BUY_LIMIT`, and `SELL_LIMIT` with Variant E split-TP, Break-Even lock, `30m` pre-BE time-stop, `10%` daily loss halt, `Keep #<ticket>` protection, and Exness HMR blackout guard.
- **ML + V3 SMC Engine** ([ml_engine.py](python/src/ml_engine.py), [ml_trainer.py](python/src/ml_trainer.py), [smc.py](python/src/smc.py)): Computes 41 causal TA/SMC/HTF features + 3 forward-filtered `GaussianHMM` regime probabilities, scores Long/Short with calibrated `XGBoost` (`FrozenEstimator`), and gates live auto-execution behind spread-adjusted (`$0.30`) walk-forward OOS validation (`PF >= 1.05`, `OOS trades >= 12`) with automatic rollback.
- **Full-History Exness Sync** ([mt5_feed.py](python/src/mt5_feed.py), [journal.py](python/src/journal.py)): Reconciles complete MT5 `history_deals_get` exit deals (`profit + swap + commission + fee`) into `data/journal.db` on startup and `/stats` refresh so partial closes and >7-day trades never drift.
- **Read-Only Macro Analyst** ([analyst.py](python/src/analyst.py)): Synthesizes ForexFactory calendar + Yahoo/Investing RSS headlines + SMC map for Telegram `/analyze` briefs without overriding ML execution.

---

## Strategy A++

> [!TIP]
> **Recommended Active Strategy:** Select **`[■ M5 B2]`** (`M5_INTRADAY`) + **`Auto`** + **`KillZone: ON`** in Telegram. `M15_PRECISION` is kept available as a fallback but failed recent OOS validation (`PF 0.76 < 1.05`).

Live **Strategy A++** runs `M5_INTRADAY` with:
- **Live `H1 P/D` Pricing:** `evaluate_smc_ml_gate()` evaluates current closed M15 `px` inside the H1 swing range (`[swing_low, swing_high]`), eliminating 1-hour stale H1-close lockouts while keeping H1 structure strictly causal.
- **No Lagging M15 EMA Hard Veto (`ml_htf_ema_veto = False`):** `htf_ema_21_50_diff` remains an ML input feature, while directional structure gating is handled cleanly by the V3 SMC Gate.
- **Volatility SL Window & Time-Stop:** Rejects chop below **`$8.50`** SL (`ml_min_sl_usd = 8.5`) and spikes above **`$15.00`** (`ml_max_sl_usd = 15.0`); closes un-BE'd underwater positions after **`30 min`** (`InpPreBeTimeStopMin = 30`).
- **Variant E Split-TP + B2 Layering:** Closes `50%` at TP1 (`+$0.30` Break-Even lock on runner), trails the remaining `50%` runner by `1.5 × ATR`, and allows up to `4` stacked same-side layers once existing positions are at Break-Even.
- **Confluence-Scaled Cent Lots:** Scales `0.36–0.50` Cent lots by `60%` SMC confluence + `40%` ML probability edge (`InpMinSplitLot = 0.36`, `InpMaxLotSize = 0.50`).

| Parameter | `M5_INTRADAY` (`M5 B2` — Live) | `M15_PRECISION` (`M15 B2`) |
|---|---|---|
| **Trigger / HTF** | `M5` closed bars + `M15` HTF features | `M15` closed bars |
| **SL / TP1 / Layer TP1** | `1.5× ATR` / `1.5× ATR` / `1.25× ATR` | `1.5× ATR` / `1.5× ATR` / `1.25× ATR` |
| **Runner TP2 / Trail** | `4.0× ATR` / `1.5× ATR` (`+$0.30` BE) | `5.0× ATR` / `1.5× ATR` (`+$0.30` BE) |
| **Max Hold (`H`)** | `24` bars (`2h`) | `16` bars (`4h`) |
| **OOS Gate** | `PF >= 1.05`, `trades >= 12` | `PF >= 1.05`, `trades >= 12` |

---

## Kill-Zones & Sessions

Configured in [sessions.py](python/src/sessions.py) (`REQUIRE_KILLZONE=true`):

| Window | UTC | WIB (`UTC+7`) | Behavior |
|---|---|---|---|
| **London Kill Zone** | `07:00 – 11:00` | `14:00 – 18:00` | **Active** (`th = 0.41`) |
| **Pre-NY Lull** | `11:00 – 12:00` | `18:00 – 19:00` | Blocked when `KillZone: ON` |
| **NY / Overlap Kill Zone** | `12:00 – 19:00` | `19:00 – 02:00` | **Active** (`th = 0.41`) |
| **Daily Rollover Block** | `21:00 – 23:00` | `04:00 – 06:00` | Blocked (spread spike guard) |
| **Friday Late Guard** | `>= 19:00` Fri | `>= 02:00` Sat | Blocked (weekend gap guard) |
| **Weekend Closed** | Fri `21:55` – Sun `22:00` | Sat `04:55` – Mon `05:00` | Market closed |
| **Exness HMR News Guard** | `15m` pre / `10m` post | `15m` pre / `10m` post | High-impact USD news blackout |

---

## Quickstart

> [!WARNING]
> Algorithmic `XAUUSD` trading carries substantial financial risk, especially around high-impact news and Exness HMR dynamic leverage windows. Always validate on **`Exness-MT5Trial`** demo before using real capital. On a `~5,000 USC` Cent balance with `0.43–0.50` lots, a single `$11.50` stop-loss (`-495` to `-575 USC`) can reach the default `10%` daily loss halt (`InpMaxDailyLossPct = 10.0`).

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
- In **Telegram**: select **`[■ M5 B2]`**, verify **`KillZone: ON`**, and tap **`Auto`**.
- On **MT5 Android**: log into the same Exness account to monitor open trades, `SL`, `BE`, and partial `TP` fills.

---

## Silent Background Mode

[start_background.ps1](scripts/start_background.ps1) launches the bot headlessly via `.venv\Scripts\pythonw.exe` (`-WindowStyle Hidden`) after calling [stop_bot.ps1](scripts/stop_bot.ps1) so there are zero Telegram `409 Conflict` errors. Once started, **you can close PowerShell and your IDE** and the service stays running independently as long as Windows and MT5 remain open.

| Task | Command |
|---|---|
| **Start / Restart silently** | `.\scripts\start_background.ps1` |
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
| `Auto` / `Confirm` / `Stop` | Switch execution mode (`/mode auto\|confirm\|pause`) |
| `M15 B2` / `M5 B2` | Switch active ML strategy (`M5 B2` recommended) |
| `◈ Status` (`/status`) | Live bid/ask, balance, equity, daily PnL, and open positions |
| `◈ SMC Chart` (`/smc`) | Rendered chart card with H4/H1/M15 structure & OB/FVG/Liquidity zones |
| `◈ Stats` (`/stats`) | Reconciles full MT5 deal history and shows WR%, PF, realized PnL, closed/open count |
| `▸ Analyze Now` (`/analyze`) | Read-only Gemini macro/news + SMC briefing |
| `◈ ML Models` / `↻ Retrain ML` | Inspect OOS metrics or trigger live walk-forward retraining |
| `◐ KillZone: ON` (`/session on\|off`) | Toggle London/NY Kill-Zone gating |
| `■ Keep #<ticket>` | Pin a position so ML/time-stop logic leaves it untouched |
| `▪ Move BE` (`/be`) / `× Close All` (`/close_all`) | Move active positions to Break-Even or emergency close all |

</details>

<details>
<summary><b>⚙️ Key Configuration Defaults (.env &amp; MQL5)</b></summary>

| Setting | Default | Source |
|---|---|---|
| `ml_cent_lot_min` / `ml_cent_lot_max` | `0.36` / `0.50` | [config.py](python/src/config.py) |
| `InpMinSplitLot` / `InpMaxLotSize` | `0.36` / `0.50` | [EA_LearningX_Gold.mq5](mql5/Experts/EA_LearningX_Gold.mq5) |
| `ml_min_sl_usd` / `ml_max_sl_usd` | `$8.50` / `$15.00` | [config.py](python/src/config.py) |
| `ml_pre_be_timestop_minutes` / `InpPreBeTimeStopMin` | `30` min | [config.py](python/src/config.py) / [EA_LearningX_Gold.mq5](mql5/Experts/EA_LearningX_Gold.mq5) |
| `InpMaxDailyLossPct` | `10.0%` | [EA_LearningX_Gold.mq5](mql5/Experts/EA_LearningX_Gold.mq5) |
| `ml_htf_ema_veto` | `False` | [config.py](python/src/config.py) |
| `ml_killzone_threshold_floor` / `cap` | `0.41` / `0.42` | [config.py](python/src/config.py) |
| `ml_off_killzone_threshold_boost` | `+0.02` | [config.py](python/src/config.py) |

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
│   │   ├── analyst.py                  # Read-only Gemini macro & news brief
│   │   ├── chart_card.py               # Telegram chart image renderer
│   │   ├── bridge.py                   # Atomic Common\Files JSON IPC
│   │   ├── data_feeds.py               # ForexFactory calendar + RSS + HMR blackout
│   │   ├── schemas.py                  # Pydantic IPC & ML schemas
│   │   └── telegram_bot.py             # Inline keyboard UI, alerts & commands
│   └── tests/                          # 67 unit & integration tests
├── scripts/
│   ├── compile_ea.ps1                  # MetaEditor64 compile & deploy to MT5 terminal
│   ├── train_ml.py                     # CLI walk-forward trainer & OOS validator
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
