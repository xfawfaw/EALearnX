"""Phase 3 Read-Only Shadow Logger for M5 ERL Sweep -> IFVG/MSS Limit Retest (2.0R).

Tracks live closed M5 bars from Exness MT5 and logs hypothetical passive limit fills
(LONG on Bid, SHORT on Ask + live spread) and causal CFTC Disaggregated Gold (088691)
mm_wow_delta alignment into an isolated SQLite DB: data/research/shadow_m5_ifvg.db.

STRICT READ-ONLY ISOLATION:
- NEVER sends MT5 orders or writes to MT5 Common Files IPC.
- NEVER modifies data/journal.db, data/runtime_state.json, data/models/, or python/src/.
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.research_scalping import (  # noqa: E402
    RESEARCH_DIR,
    TF_SECONDS,
    _pf_and_wr,
    build_htf_features,
    fetch_or_load_cftc_cot,
    generate_model_a_sweep_mss_ifvg,
    prepare_base_dataframe,
)

DEFAULT_DB_PATH = RESEARCH_DIR / "shadow_m5_ifvg.db"
DEFAULT_LOG_PATH = PROJECT_ROOT / "logs" / "shadow_m5_ifvg.log"
COT_CACHE_PATH = RESEARCH_DIR / "cftc_gold_disagg.json"
COT_REFRESH_SECONDS = 12 * 3600
LIMIT_TTL_BARS = 3
MAX_HOLD_BARS = 20
REPLAY_CAP_BARS = 20
TARGET_RR = 2.0

# Phase 3 Promotion Gate thresholds
GATE_MIN_TRADES = 60
GATE_MIN_PF = 1.25
GATE_MIN_MEAN_R = 0.10
GATE_MIN_DIR_GAP = 0.25

logger = logging.getLogger("shadow_m5_ifvg")


def _configure_logging(log_path: Path = DEFAULT_LOG_PATH, console: bool = False) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    fh = RotatingFileHandler(log_path, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(fh)
    if console and sys.stdout is not None:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        root.addHandler(sh)


def _read_env_symbol() -> str | None:
    env_sym = os.environ.get("MT5_SYMBOL", "").strip()
    if env_sym:
        return env_sym
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return None
    for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("MT5_SYMBOL="):
            val = s.split("=", 1)[1].strip().strip('"').strip("'")
            if val:
                return val
    return None


def resolve_mt5_symbol(mt5: Any, requested: str | None = None) -> tuple[str, float, float]:
    """Select first available Gold symbol and return (symbol, point, live_spread_usd)."""
    candidates: list[str] = []
    if requested:
        candidates.append(requested)
    else:
        env_sym = _read_env_symbol()
        if env_sym:
            candidates.append(env_sym)
        for fallback in ("XAUUSDc", "XAUUSDm", "XAUUSD"):
            if fallback not in candidates:
                candidates.append(fallback)

    for sym in candidates:
        if mt5.symbol_select(sym, True):
            info = mt5.symbol_info(sym)
            if info is not None and float(info.point) > 0.0:
                pt = float(info.point)
                sp_usd = float(info.spread) * pt
                if sp_usd <= 0.0 and float(info.ask) > float(info.bid) > 0.0:
                    sp_usd = float(info.ask) - float(info.bid)
                return sym, pt, round(max(0.0, sp_usd), 4)
    raise RuntimeError(f"None of the candidate symbols could be selected in MT5: {candidates}")


def _bar_spread_usd(row_spread: float, point: float, fallback_spread_usd: float) -> float:
    sp = float(row_spread) * float(point) if (point > 0.0 and row_spread > 0.0) else 0.0
    if sp > 0.0:
        return round(sp, 4)
    return round(max(0.0, fallback_spread_usd), 4)


def _session_label(close_time_unix: int) -> str:
    hr = datetime.fromtimestamp(int(close_time_unix), tz=timezone.utc).hour
    return "LONDON" if 7 <= hr < 11 else "NY"


def _effective_spread_for_bar(row: pd.Series, point: float, live_spread_usd: float) -> float:
    if "spread_usd" in row.index and pd.notna(row["spread_usd"]) and float(row["spread_usd"]) > 0.0:
        return float(row["spread_usd"])
    raw_sp = float(row["spread"]) if ("spread" in row.index and pd.notna(row["spread"])) else 0.0
    return _bar_spread_usd(raw_sp, point, live_spread_usd)


class ShadowEngine:
    """Pure, testable SQLite-backed state machine for read-only M5 IFVG shadow tracking."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH, symbol: str = "XAUUSDm", point: float = 0.001) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.symbol = symbol
        self.point = float(point)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS shadow_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS shadow_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    sig_close_time INTEGER NOT NULL,
                    side TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    session TEXT NOT NULL,
                    entry_limit REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    tp_price REAL NOT NULL,
                    sl_dist REAL NOT NULL,
                    rr REAL NOT NULL,
                    signal_spread_usd REAL NOT NULL,
                    h1_trend TEXT NOT NULL,
                    h1_pd REAL NOT NULL,
                    cot_mm_net REAL NOT NULL,
                    cot_mm_wow REAL NOT NULL,
                    cot_mm_z52 REAL NOT NULL,
                    cot_aligned INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    bars_waited INTEGER NOT NULL DEFAULT 0,
                    bars_held INTEGER NOT NULL DEFAULT 0,
                    fill_time INTEGER,
                    fill_price REAL,
                    fill_spread_usd REAL,
                    exit_time INTEGER,
                    exit_price REAL,
                    exit_spread_usd REAL,
                    exit_reason TEXT,
                    net_usd REAL,
                    r_mult REAL,
                    UNIQUE(symbol, sig_close_time, side)
                );
                """
            )

    def get_state(self, key: str, default: str | None = None) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM shadow_state WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row is not None else default

    def set_state(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO shadow_state (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def _insert_pending_signal(
        self,
        conn: sqlite3.Connection,
        sig_close_time: int,
        side: str,
        tag: str,
        entry_limit: float,
        sl_price: float,
        tp_price: float,
        sl_dist: float,
        rr: float,
        signal_spread_usd: float,
        h1_trend: str,
        h1_pd: float,
        cot_mm_net: float,
        cot_mm_wow: float,
        cot_mm_z52: float,
    ) -> bool:
        cot_aligned = 1 if ((side == "LONG" and cot_mm_wow > 0) or (side == "SHORT" and cot_mm_wow < 0)) else 0
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO shadow_signals (
                symbol, sig_close_time, side, tag, session,
                entry_limit, sl_price, tp_price, sl_dist, rr, signal_spread_usd,
                h1_trend, h1_pd, cot_mm_net, cot_mm_wow, cot_mm_z52, cot_aligned,
                status, bars_waited, bars_held
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', 0, 0)
            """,
            (
                self.symbol,
                int(sig_close_time),
                side,
                tag,
                _session_label(sig_close_time),
                float(entry_limit),
                float(sl_price),
                float(tp_price),
                float(sl_dist),
                float(rr),
                float(signal_spread_usd),
                h1_trend,
                float(h1_pd),
                float(cot_mm_net),
                float(cot_mm_wow),
                float(cot_mm_z52),
                cot_aligned,
            ),
        )
        return cur.rowcount > 0

    def _advance_open_positions(
        self,
        conn: sqlite3.Connection,
        bar_close_time: int,
        b_high: float,
        b_low: float,
        b_close: float,
        sp: float,
    ) -> int:
        closed_count = 0
        rows = conn.execute(
            "SELECT * FROM shadow_signals WHERE symbol = ? AND status = 'OPEN'",
            (self.symbol,),
        ).fetchall()
        for r in rows:
            side = str(r["side"])
            fill_price = float(r["fill_price"])
            sl_price = float(r["sl_price"])
            tp_price = float(r["tp_price"])
            sl_dist = float(r["sl_dist"])
            bars_held = int(r["bars_held"]) + 1

            exit_reason: str | None = None
            exit_price: float | None = None
            if side == "LONG":
                sl_hit = b_low <= sl_price
                tp_hit = b_high >= tp_price
                if sl_hit:
                    exit_reason, exit_price = "SL", sl_price
                elif tp_hit:
                    exit_reason, exit_price = "TP", tp_price
                elif bars_held >= MAX_HOLD_BARS:
                    exit_reason, exit_price = "TIME", b_close
            else:
                sl_hit = (b_high + sp) >= sl_price
                tp_hit = (b_low + sp) <= tp_price
                if sl_hit:
                    exit_reason, exit_price = "SL", sl_price
                elif tp_hit:
                    exit_reason, exit_price = "TP", tp_price
                elif bars_held >= MAX_HOLD_BARS:
                    exit_reason, exit_price = "TIME", b_close + sp

            if exit_reason is not None and exit_price is not None:
                net_usd = (exit_price - fill_price) if side == "LONG" else (fill_price - exit_price)
                r_mult = net_usd / max(sl_dist, 1e-6)
                conn.execute(
                    """
                    UPDATE shadow_signals
                    SET status = 'CLOSED', bars_held = ?, exit_time = ?, exit_price = ?,
                        exit_spread_usd = ?, exit_reason = ?, net_usd = ?, r_mult = ?
                    WHERE id = ?
                    """,
                    (
                        bars_held,
                        int(bar_close_time),
                        round(exit_price, 4),
                        round(sp, 4),
                        exit_reason,
                        round(net_usd, 4),
                        round(r_mult, 4),
                        int(r["id"]),
                    ),
                )
                closed_count += 1
            else:
                conn.execute(
                    "UPDATE shadow_signals SET bars_held = ? WHERE id = ?",
                    (bars_held, int(r["id"])),
                )
        return closed_count

    def _advance_pending_orders(
        self,
        conn: sqlite3.Connection,
        bar_close_time: int,
        b_high: float,
        b_low: float,
        sp: float,
    ) -> tuple[int, int, int]:
        filled = expired = fill_bar_sl = 0
        rows = conn.execute(
            "SELECT * FROM shadow_signals WHERE symbol = ? AND status = 'PENDING'",
            (self.symbol,),
        ).fetchall()
        for r in rows:
            side = str(r["side"])
            entry_limit = float(r["entry_limit"])
            sl_price = float(r["sl_price"])
            sl_dist = float(r["sl_dist"])
            bars_waited = int(r["bars_waited"]) + 1

            is_filled = (b_low <= entry_limit - sp) if side == "LONG" else (b_high >= entry_limit + 0.01)
            if is_filled:
                # Conservative fill-bar rule: check SL only (skip ambiguous same-bar TP)
                sl_hit = (b_low <= sl_price) if side == "LONG" else ((b_high + sp) >= sl_price)
                if sl_hit:
                    net_usd = (sl_price - entry_limit) if side == "LONG" else (entry_limit - sl_price)
                    r_mult = net_usd / max(sl_dist, 1e-6)
                    conn.execute(
                        """
                        UPDATE shadow_signals
                        SET status = 'CLOSED', bars_waited = ?, bars_held = 0,
                            fill_time = ?, fill_price = ?, fill_spread_usd = ?,
                            exit_time = ?, exit_price = ?, exit_spread_usd = ?,
                            exit_reason = 'SL', net_usd = ?, r_mult = ?
                        WHERE id = ?
                        """,
                        (
                            bars_waited,
                            int(bar_close_time),
                            round(entry_limit, 4),
                            round(sp, 4),
                            int(bar_close_time),
                            round(sl_price, 4),
                            round(sp, 4),
                            round(net_usd, 4),
                            round(r_mult, 4),
                            int(r["id"]),
                        ),
                    )
                    filled += 1
                    fill_bar_sl += 1
                else:
                    conn.execute(
                        """
                        UPDATE shadow_signals
                        SET status = 'OPEN', bars_waited = ?, bars_held = 0,
                            fill_time = ?, fill_price = ?, fill_spread_usd = ?
                        WHERE id = ?
                        """,
                        (
                            bars_waited,
                            int(bar_close_time),
                            round(entry_limit, 4),
                            round(sp, 4),
                            int(r["id"]),
                        ),
                    )
                    filled += 1
            elif bars_waited >= LIMIT_TTL_BARS:
                conn.execute(
                    "UPDATE shadow_signals SET status = 'EXPIRED', bars_waited = ? WHERE id = ?",
                    (bars_waited, int(r["id"])),
                )
                expired += 1
            else:
                conn.execute(
                    "UPDATE shadow_signals SET bars_waited = ? WHERE id = ?",
                    (bars_waited, int(r["id"])),
                )
        return filled, expired, fill_bar_sl

    def process_closed_bar_snapshot(
        self,
        m5_df: pd.DataFrame,
        m15_df: pd.DataFrame,
        h1_df: pd.DataFrame,
        cot_df: pd.DataFrame,
        live_spread_usd: float,
        detect_signals: bool = True,
        signal_detector: Callable[[pd.DataFrame], list[Any]] | None = None,
    ) -> dict[str, Any]:
        """Process newly closed M5 bars idempotently and detect fresh signal on latest closed bar."""
        if m5_df.empty:
            return {"processed_bars": 0, "new_signals": 0, "filled": 0, "closed": 0, "expired": 0}

        m5 = m5_df.sort_values("close_time").drop_duplicates("close_time").reset_index(drop=True)
        latest_ct = int(m5["close_time"].iloc[-1])
        last_seen_raw = self.get_state("last_bar_close_time")
        last_seen = int(last_seen_raw) if last_seen_raw is not None else None

        if last_seen is not None and latest_ct <= last_seen:
            return {
                "processed_bars": 0,
                "latest_close_time": latest_ct,
                "new_signals": 0,
                "filled": 0,
                "closed": 0,
                "expired": 0,
                "skipped_idempotent": True,
            }

        if last_seen is None:
            # Fresh boot: settle nothing retroactively and only detect on latest closed bar
            replay_df = m5.iloc[-1:]
        else:
            replay_df = m5[m5["close_time"] > last_seen].tail(REPLAY_CAP_BARS)

        total_filled = total_closed = total_expired = total_fill_sl = new_signals = 0
        with self._connect() as conn:
            for _, row in replay_df.iterrows():
                ct = int(row["close_time"])
                b_high = float(row["high"])
                b_low = float(row["low"])
                b_close = float(row["close"])
                sp = _effective_spread_for_bar(row, self.point, live_spread_usd)
                # Step A: advance existing OPEN trades first
                total_closed += self._advance_open_positions(conn, ct, b_high, b_low, b_close, sp)
                # Step B: advance existing PENDING limit orders (skip newly created signal on same bar)
                f_n, e_n, fsl_n = self._advance_pending_orders(conn, ct, b_high, b_low, sp)
                total_filled += f_n
                total_expired += e_n
                total_fill_sl += fsl_n

            # Step C: detect new Kill-Zone M5 signal ONLY on the latest closed bar
            if detect_signals:
                if signal_detector is not None:
                    candidates = signal_detector(m5)
                else:
                    h1_feat, m15_feat = build_htf_features(h1_df, m15_df)
                    base_df = prepare_base_dataframe(m5, h1_feat, m15_feat, cot_df, "M5")
                    all_sigs = generate_model_a_sweep_mss_ifvg(base_df, "M5", rr=TARGET_RR, end_offset=0)
                    last_idx = len(base_df) - 1
                    candidates = [s for s in all_sigs if s.bar_idx == last_idx and s.in_kz]

                latest_row = m5.iloc[-1]
                sig_sp = _effective_spread_for_bar(latest_row, self.point, live_spread_usd)
                for s in candidates:
                    inserted = self._insert_pending_signal(
                        conn=conn,
                        sig_close_time=latest_ct,
                        side=s.side,
                        tag=s.tag,
                        entry_limit=s.entry_price,
                        sl_price=s.sl_price,
                        tp_price=s.tp_price,
                        sl_dist=s.sl_dist,
                        rr=s.rr,
                        signal_spread_usd=sig_sp,
                        h1_trend=s.h1_trend,
                        h1_pd=s.h1_pd,
                        cot_mm_net=s.cot_mm_net,
                        cot_mm_wow=s.cot_mm_wow,
                        cot_mm_z52=s.cot_mm_z52,
                    )
                    if inserted:
                        new_signals += 1
                        logger.info(
                            "NEW SHADOW PENDING %s %s (%s) @ %.3f SL=%.3f TP=%.3f (dist=$%.2f, sp=$%.3f, H1=%s, COT_wow=%+.0f)",
                            self.symbol,
                            s.side,
                            s.tag,
                            s.entry_price,
                            s.sl_price,
                            s.tp_price,
                            s.sl_dist,
                            sig_sp,
                            s.h1_trend,
                            s.cot_mm_wow,
                        )

            conn.execute(
                "INSERT INTO shadow_state (key, value) VALUES ('last_bar_close_time', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(latest_ct),),
            )

        return {
            "processed_bars": int(len(replay_df)),
            "latest_close_time": latest_ct,
            "new_signals": new_signals,
            "filled": total_filled,
            "fill_bar_sl": total_fill_sl,
            "closed": total_closed + total_fill_sl,
            "expired": total_expired,
            "skipped_idempotent": False,
        }


def _non_overlapping_slice_metrics(rows: list[sqlite3.Row]) -> dict[str, Any]:
    """Compute sequential non-overlapping portfolio metrics from closed shadow rows."""
    ordered = sorted(rows, key=lambda r: (int(r["fill_time"] or 0), int(r["id"])))
    taken: list[sqlite3.Row] = []
    busy_until = -1
    for r in ordered:
        ft = int(r["fill_time"] or 0)
        et = int(r["exit_time"] or ft)
        if ft < busy_until:
            continue
        taken.append(r)
        busy_until = et

    pnls = [float(r["net_usd"]) for r in taken]
    rmults = [float(r["r_mult"]) for r in taken]
    wr, pf, net_usd = _pf_and_wr(pnls)
    mean_r = float(np.mean(rmults)) if rmults else 0.0
    sum_r = float(np.sum(rmults)) if rmults else 0.0
    avg_sp = float(np.mean([float(r["fill_spread_usd"] or r["signal_spread_usd"]) for r in taken])) if taken else 0.0
    return {
        "n": len(taken),
        "n_raw_closed": len(rows),
        "wr_pct": round(wr * 100.0, 1),
        "pf": round(pf, 2),
        "mean_r": round(mean_r, 3),
        "sum_r": round(sum_r, 2),
        "net_usd": round(net_usd, 2),
        "avg_spread_usd": round(avg_sp, 3),
    }


def evaluate_promotion_gate(all_kz: dict[str, Any], short_kz: dict[str, Any], long_kz: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Phase 3 forward shadow promotion gate."""
    n_short = int(short_kz["n"])
    n_all = int(all_kz["n"])
    if n_short < GATE_MIN_TRADES:
        return {
            "status": "COLLECTING",
            "reason": f"Need {GATE_MIN_TRADES} non-overlapping SHORT fills (have {n_short}; ALL={n_all}).",
        }
    pf_s = float(short_kz["pf"])
    pf_l = float(long_kz["pf"])
    mean_r_s = float(short_kz["mean_r"])
    gap = round(pf_s - pf_l, 2)
    checks = {
        "pf_short_ge_1.25": pf_s >= GATE_MIN_PF,
        "mean_r_short_ge_0.10": mean_r_s >= GATE_MIN_MEAN_R,
        "short_minus_long_ge_0.25": (long_kz["n"] >= 15 and gap >= GATE_MIN_DIR_GAP),
    }
    passed = all(checks.values())
    return {
        "status": "PASS" if passed else "FAIL",
        "pf_gap_short_minus_long": gap,
        "checks": checks,
        "reason": "All Phase 3 shadow gates passed — ready for small Cent demo review." if passed else "Failed forward promotion gate thresholds.",
    }


def build_report(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Build full read-only Phase 3 shadow scorecard directly from SQLite (no MT5 needed)."""
    if not db_path.exists():
        return {"exists": False, "db_path": str(db_path)}

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        all_rows = conn.execute("SELECT * FROM shadow_signals ORDER BY sig_close_time ASC").fetchall()
        last_ct_row = conn.execute("SELECT value FROM shadow_state WHERE key = 'last_bar_close_time'").fetchone()
    finally:
        conn.close()

    status_counts: dict[str, int] = {"PENDING": 0, "OPEN": 0, "CLOSED": 0, "EXPIRED": 0}
    for r in all_rows:
        st = str(r["status"])
        status_counts[st] = status_counts.get(st, 0) + 1

    closed = [r for r in all_rows if r["status"] == "CLOSED"]
    attempts = status_counts["OPEN"] + status_counts["CLOSED"] + status_counts["EXPIRED"]
    fills = status_counts["OPEN"] + status_counts["CLOSED"]
    fill_rate = round(fills / attempts * 100.0, 1) if attempts > 0 else 0.0

    slices = {
        "ALL_KZ": _non_overlapping_slice_metrics(closed),
        "SHORT_ONLY_KZ": _non_overlapping_slice_metrics([r for r in closed if r["side"] == "SHORT"]),
        "LONG_ONLY_KZ": _non_overlapping_slice_metrics([r for r in closed if r["side"] == "LONG"]),
        "ALL_KZ_COT_ALIGNED": _non_overlapping_slice_metrics([r for r in closed if int(r["cot_aligned"]) == 1]),
        "SHORT_KZ_COT_ALIGNED": _non_overlapping_slice_metrics([r for r in closed if r["side"] == "SHORT" and int(r["cot_aligned"]) == 1]),
        "COT_OPPOSED": _non_overlapping_slice_metrics([r for r in closed if int(r["cot_aligned"]) == 0]),
        "A_IFVG": _non_overlapping_slice_metrics([r for r in closed if r["tag"] == "A_IFVG"]),
        "A_MSS_FVG": _non_overlapping_slice_metrics([r for r in closed if r["tag"] == "A_MSS_FVG"]),
        "LONDON_07_11": _non_overlapping_slice_metrics([r for r in closed if r["session"] == "LONDON"]),
        "NY_12_16": _non_overlapping_slice_metrics([r for r in closed if r["session"] == "NY"]),
    }
    obs_spreads = [float(r["signal_spread_usd"]) for r in all_rows]
    gate = evaluate_promotion_gate(slices["ALL_KZ"], slices["SHORT_ONLY_KZ"], slices["LONG_ONLY_KZ"])

    return {
        "exists": True,
        "db_path": str(db_path),
        "last_bar_close_time": int(last_ct_row["value"]) if last_ct_row else None,
        "status_counts": status_counts,
        "fill_rate_pct": fill_rate,
        "avg_signal_spread_usd": round(float(np.mean(obs_spreads)), 3) if obs_spreads else 0.0,
        "slices": slices,
        "gate": gate,
    }


def print_report(rep: dict[str, Any]) -> None:
    if not rep.get("exists"):
        print(f"Shadow DB not found yet: {rep['db_path']}")
        return
    last_ct = rep.get("last_bar_close_time")
    last_str = datetime.fromtimestamp(last_ct, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if last_ct else "none"
    sc = rep["status_counts"]
    print(f"=== Phase 3 M5 IFVG Shadow Scorecard ({rep['db_path']}) ===")
    print(f"Last M5 Bar: {last_str} | Status: PENDING={sc['PENDING']} OPEN={sc['OPEN']} CLOSED={sc['CLOSED']} EXPIRED={sc['EXPIRED']}")
    print(f"Fill Rate: {rep['fill_rate_pct']:.1f}% | Avg Observed Signal Spread: ${rep['avg_signal_spread_usd']:.3f}")
    print("-" * 92)
    for k, m in rep["slices"].items():
        print(
            f"{k:<22} | n={m['n']:>3d} (raw {m['n_raw_closed']:>3d}) | WR={m['wr_pct']:>5.1f}% | "
            f"PF={m['pf']:>4.2f} | meanR={m['mean_r']:>+6.3f} | sumR={m['sum_r']:>+6.2f} | "
            f"Net=${m['net_usd']:>+7.2f} | sp=${m['avg_spread_usd']:.3f}"
        )
    print("-" * 92)
    g = rep["gate"]
    print(f"PROMOTION GATE: [{g['status']}] {g['reason']}")


def _refresh_cot_if_stale(engine: ShadowEngine) -> pd.DataFrame:
    now_u = int(time.time())
    last_ref_raw = engine.get_state("last_cot_refresh_utc")
    last_ref = int(last_ref_raw) if last_ref_raw is not None else 0
    is_stale = (not COT_CACHE_PATH.exists()) or (now_u - last_ref >= COT_REFRESH_SECONDS)
    if is_stale:
        try:
            cot_df = fetch_or_load_cftc_cot(refresh=True)
            engine.set_state("last_cot_refresh_utc", str(now_u))
            logger.info("Refreshed CFTC COT cache (%d rows, latest=%s)", len(cot_df), cot_df["report_date"].iloc[-1])
            return cot_df
        except Exception as exc:  # noqa: BLE001
            logger.warning("CFTC refresh failed (%s); falling back to cached file.", exc)
    return fetch_or_load_cftc_cot(refresh=False)


def _fetch_mt5_df(mt5: Any, symbol: str, tf_val: int, tf_name: str, count: int) -> pd.DataFrame:
    rates = mt5.copy_rates_from_pos(symbol, tf_val, 1, count)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"MT5 returned no bars for {symbol} {tf_name}: {mt5.last_error()}")
    df = pd.DataFrame(rates).rename(columns={"time": "open_time", "tick_volume": "volume"})
    df = df[["open_time", "open", "high", "low", "close", "volume", "spread"]].copy()
    df["open_time"] = df["open_time"].astype(np.int64)
    df["close_time"] = df["open_time"] + TF_SECONDS[tf_name]
    return df.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)


def run_live(once: bool, poll_seconds: int, requested_symbol: str | None, db_path: Path) -> int:
    import MetaTrader5 as mt5

    if not mt5.initialize():
        logger.error("MT5 initialize failed: %s", mt5.last_error())
        return 1

    try:
        symbol, point, live_spread = resolve_mt5_symbol(mt5, requested_symbol)
        engine = ShadowEngine(db_path=db_path, symbol=symbol, point=point)
        cot_df = _refresh_cot_if_stale(engine)
        logger.info("Shadow logger attached (READ-ONLY) symbol=%s point=%.5f spread=$%.3f db=%s", symbol, point, live_spread, db_path)

        last_peek_open: int | None = None
        while True:
            try:
                info = mt5.symbol_info(symbol)
                if info is not None:
                    live_spread = float(info.spread) * point
                    if live_spread <= 0.0 and float(info.ask) > float(info.bid) > 0.0:
                        live_spread = float(info.ask) - float(info.bid)

                peek = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 1, 1)
                if peek is None or len(peek) == 0:
                    logger.warning("MT5 peek returned empty for %s; retrying...", symbol)
                    if once:
                        return 1
                    time.sleep(poll_seconds)
                    continue

                bar_open_ts = int(peek[0]["time"])
                if once or last_peek_open is None or bar_open_ts != last_peek_open:
                    cot_df = _refresh_cot_if_stale(engine)
                    m5_df = _fetch_mt5_df(mt5, symbol, mt5.TIMEFRAME_M5, "M5", 600)
                    m15_df = _fetch_mt5_df(mt5, symbol, mt5.TIMEFRAME_M15, "M15", 250)
                    h1_df = _fetch_mt5_df(mt5, symbol, mt5.TIMEFRAME_H1, "H1", 200)
                    res = engine.process_closed_bar_snapshot(
                        m5_df=m5_df,
                        m15_df=m15_df,
                        h1_df=h1_df,
                        cot_df=cot_df,
                        live_spread_usd=live_spread,
                    )
                    last_peek_open = bar_open_ts
                    ct_str = datetime.fromtimestamp(int(m5_df["close_time"].iloc[-1]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                    msg = (
                        f"Sync {symbol} bar={ct_str} spread=${live_spread:.3f} | "
                        f"proc={res['processed_bars']} new={res['new_signals']} "
                        f"fill={res['filled']} closed={res['closed']} exp={res['expired']}"
                    )
                    if once:
                        print(msg)
                    logger.info(msg)

                if once:
                    return 0
            except Exception as exc:  # noqa: BLE001
                logger.exception("Shadow loop error: %s", exc)
                if once:
                    return 1
            time.sleep(max(5, poll_seconds))
    finally:
        mt5.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only Phase 3 M5 IFVG shadow logger.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="Run a single MT5 sync & exit.")
    mode.add_argument("--run", action="store_true", help="Run continuous read-only polling loop.")
    mode.add_argument("--report", action="store_true", help="Print promotion gate scorecard from SQLite.")
    parser.add_argument("--symbol", default=None, help="Optional MT5 symbol override.")
    parser.add_argument("--poll-seconds", type=int, default=15, help="Poll interval for --run mode.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path.")
    args = parser.parse_args()

    if args.report:
        print_report(build_report(args.db_path))
        return 0

    _configure_logging(console=args.once)
    return run_live(once=args.once, poll_seconds=args.poll_seconds, requested_symbol=args.symbol, db_path=args.db_path)


if __name__ == "__main__":
    raise SystemExit(main())
