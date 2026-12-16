"""SQLite signal & trade journal for tracking confluence quality and win rate."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .schemas import AnalysisReport, EaClosedDeal, EaPosition, EaSignalPayload, MlPrediction


@dataclass
class JournalStats:
    """Aggregated signal & trade performance metrics."""

    total_analyses: int
    actionable_signals: int
    trades_opened: int
    trades_closed: int
    be_triggered_count: int
    wins: int
    losses: int
    win_rate_pct: float
    net_realized_pnl: float
    profit_factor: float = 0.0
    buy_wins: int = 0
    buy_losses: int = 0
    sell_wins: int = 0
    sell_losses: int = 0
    avg_slippage_usd: float = 0.0


class TradeJournal:
    """Persists signals and MT5 ticket lifecycles in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS signals (
                    signal_id TEXT PRIMARY KEY,
                    created_at INTEGER NOT NULL,
                    bias TEXT NOT NULL,
                    order_intent TEXT NOT NULL,
                    trade_allowed INTEGER NOT NULL,
                    confluence_score INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    sentiment_score REAL NOT NULL,
                    session_name TEXT NOT NULL,
                    limit_price REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    tp_price REAL NOT NULL,
                    validation_note TEXT NOT NULL,
                    macro_h4_trend TEXT NOT NULL DEFAULT '',
                    macro_d1_trend TEXT NOT NULL DEFAULT '',
                    macro_h4_pd REAL NOT NULL DEFAULT 0.5,
                    macro_in_ote INTEGER NOT NULL DEFAULT 0,
                    macro_has_sweep INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS trades (
                    ticket INTEGER PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    volume REAL NOT NULL,
                    open_price REAL NOT NULL,
                    sl REAL NOT NULL,
                    tp REAL NOT NULL,
                    opened_at INTEGER NOT NULL,
                    be_applied INTEGER NOT NULL DEFAULT 0,
                    last_profit REAL NOT NULL DEFAULT 0.0,
                    closed_at INTEGER,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    signal_id TEXT NOT NULL DEFAULT '',
                    expected_price REAL NOT NULL DEFAULT 0.0,
                    source TEXT NOT NULL DEFAULT 'EA',
                    account_id TEXT NOT NULL DEFAULT ''
                );
                """
            )
            for col_ddl in (
                "ALTER TABLE trades ADD COLUMN signal_id TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE trades ADD COLUMN expected_price REAL NOT NULL DEFAULT 0.0",
                "ALTER TABLE trades ADD COLUMN source TEXT NOT NULL DEFAULT 'EA'",
                "ALTER TABLE trades ADD COLUMN account_id TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE signals ADD COLUMN macro_h4_trend TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE signals ADD COLUMN macro_d1_trend TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE signals ADD COLUMN macro_h4_pd REAL NOT NULL DEFAULT 0.5",
                "ALTER TABLE signals ADD COLUMN macro_in_ote INTEGER NOT NULL DEFAULT 0",
                "ALTER TABLE signals ADD COLUMN macro_has_sweep INTEGER NOT NULL DEFAULT 0",
            ):
                try:
                    conn.execute(col_ddl)
                except sqlite3.OperationalError:
                    pass

    def record_analysis(self, report: AnalysisReport) -> None:
        """Log every analysis cycle and its confluence outcome."""
        d = report.decision
        s = report.signal
        session_name = report.session_status.session_name if report.session_status else "UNKNOWN"
        m = report.smc_snapshot.macro if report.smc_snapshot is not None else None
        h4_tr = m.h4_trend if m is not None else ""
        d1_tr = m.d1_trend if (m is not None and report.smc_snapshot is not None and report.smc_snapshot.d1 is not None) else ""
        h4_pd = m.h4_pd if m is not None else 0.5
        if m is not None and d.order_intent in {"MARKET_BUY", "BUY_LIMIT"}:
            in_ote = 1 if m.h4_pd <= 0.382 else 0
            has_sweep = 1 if m.h4_second_bottom else 0
        elif m is not None and d.order_intent in {"MARKET_SELL", "SELL_LIMIT"}:
            in_ote = 1 if m.h4_pd >= 0.618 else 0
            has_sweep = 1 if m.h4_second_top else 0
        else:
            in_ote = 1 if (m is not None and m.h4_ote_side != "MID_RANGE") else 0
            has_sweep = 1 if (m is not None and (m.h4_second_bottom or m.h4_second_top)) else 0
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO signals (
                    signal_id, created_at, bias, order_intent, trade_allowed,
                    confluence_score, confidence, sentiment_score, session_name,
                    limit_price, sl_price, tp_price, validation_note,
                    macro_h4_trend, macro_d1_trend, macro_h4_pd, macro_in_ote, macro_has_sweep
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    s.signal_id,
                    s.generated_at_unix,
                    d.bias,
                    d.order_intent,
                    1 if s.trade_allowed else 0,
                    report.confluence_score,
                    d.confidence,
                    d.news_sentiment_score,
                    session_name,
                    s.limit_price,
                    s.sl_price,
                    s.tp_price,
                    report.validation_note,
                    h4_tr,
                    d1_tr,
                    h4_pd,
                    in_ote,
                    has_sweep,
                ),
            )

    def record_ml_signal(
        self,
        pred: MlPrediction,
        sig: EaSignalPayload,
        session_name: str = "UNKNOWN",
    ) -> None:
        """Log every closed-bar ML signal evaluation into the signals table."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO signals (
                    signal_id, created_at, bias, order_intent, trade_allowed,
                    confluence_score, confidence, sentiment_score, session_name,
                    limit_price, sl_price, tp_price, validation_note,
                    macro_h4_trend, macro_d1_trend, macro_h4_pd, macro_in_ote, macro_has_sweep
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sig.signal_id,
                    sig.generated_at_unix,
                    sig.bias,
                    sig.order_intent,
                    1 if sig.trade_allowed else 0,
                    0,
                    sig.confidence,
                    0.0,
                    session_name,
                    sig.limit_price,
                    sig.sl_price,
                    sig.tp_price,
                    f"[{pred.mode}/{pred.regime}] {sig.reason}",
                    pred.macro_h4_trend,
                    pred.macro_d1_trend,
                    pred.macro_h4_pd,
                    1 if pred.macro_in_ote else 0,
                    1 if pred.macro_has_sweep else 0,
                ),
            )

    def upsert_open_position(self, symbol: str, pos: EaPosition, account_id: str = "") -> None:
        """Record or update an active MT5 position, attributing signal_id & expected price if available."""
        now = int(time.time())
        signal_id = ""
        expected_price = 0.0
        with self._connect() as conn:
            if pos.comment.startswith("LX_") and len(pos.comment) > 3:
                sig_suffix = pos.comment[3:]
                row = conn.execute(
                    "SELECT signal_id, limit_price FROM signals WHERE signal_id LIKE ? ORDER BY created_at DESC LIMIT 1",
                    (f"%{sig_suffix}",),
                ).fetchone()
                if row is not None:
                    signal_id = str(row[0] or "")
                    expected_price = float(row[1] or 0.0)

            conn.execute(
                """
                INSERT INTO trades (
                    ticket, symbol, side, volume, open_price, sl, tp, opened_at, be_applied, last_profit, status, signal_id, expected_price, source, account_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, 'EA', ?)
                ON CONFLICT(ticket) DO UPDATE SET
                    sl = excluded.sl,
                    tp = excluded.tp,
                    be_applied = MAX(trades.be_applied, excluded.be_applied),
                    last_profit = excluded.last_profit,
                    status = 'OPEN',
                    source = 'EA',
                    account_id = CASE WHEN trades.account_id = '' THEN excluded.account_id ELSE trades.account_id END,
                    signal_id = CASE WHEN trades.signal_id = '' THEN excluded.signal_id ELSE trades.signal_id END,
                    expected_price = CASE WHEN trades.expected_price = 0.0 THEN excluded.expected_price ELSE trades.expected_price END
                """,
                (
                    pos.ticket,
                    symbol,
                    pos.type,
                    pos.volume,
                    pos.open_price,
                    pos.sl,
                    pos.tp,
                    now,
                    1 if pos.be_applied else 0,
                    pos.profit,
                    signal_id,
                    expected_price,
                    account_id,
                ),
            )

    def mark_position_closed(self, ticket: int) -> None:
        """Mark a previously open ticket as closed."""
        now = int(time.time())
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE trades
                SET status = 'CLOSED', closed_at = ?
                WHERE ticket = ? AND status = 'OPEN'
                """,
                (now, ticket),
            )

    def sync_closed_deals(
        self,
        symbol: str,
        deals: list[EaClosedDeal],
        active_tickets: set[int] | None = None,
        account_id: str = "",
    ) -> None:
        """Reconcile exact MT5 closed deal profit/swap/commission into SQLite, summing partial closes."""
        if not deals:
            return
        active = active_tickets or set()
        grouped: dict[int, list[EaClosedDeal]] = {}
        for d in deals:
            grouped.setdefault(d.pos_id, []).append(d)

        with self._connect() as conn:
            for pos_id, grp in grouped.items():
                if pos_id in active:
                    continue
                total_pnl = round(sum(d.net_pnl for d in grp), 2)
                latest = max(grp, key=lambda d: d.closed_at)
                total_vol = round(sum(d.volume for d in grp), 2)
                magics = [d.magic for d in grp if d.magic is not None]
                deal_source = ("MANUAL" if all(m == 0 for m in magics) else "EA") if magics else None
                if deal_source is not None:
                    updated = conn.execute(
                        """
                        UPDATE trades
                        SET last_profit = ?, closed_at = ?, status = 'CLOSED', source = ?,
                            account_id = CASE WHEN account_id = '' THEN ? ELSE account_id END
                        WHERE ticket = ?
                        """,
                        (total_pnl, latest.closed_at, deal_source, account_id, pos_id),
                    ).rowcount
                else:
                    updated = conn.execute(
                        """
                        UPDATE trades
                        SET last_profit = ?, closed_at = ?, status = 'CLOSED',
                            account_id = CASE WHEN account_id = '' THEN ? ELSE account_id END
                        WHERE ticket = ?
                        """,
                        (total_pnl, latest.closed_at, account_id, pos_id),
                    ).rowcount
                if updated == 0:
                    conn.execute(
                        """
                        INSERT INTO trades (
                            ticket, symbol, side, volume, open_price, sl, tp,
                            opened_at, be_applied, last_profit, closed_at, status, source, account_id
                        ) VALUES (?, ?, ?, ?, ?, 0.0, 0.0, ?, 0, ?, ?, 'CLOSED', ?, ?)
                        """,
                        (
                            pos_id,
                            symbol,
                            latest.side,
                            total_vol,
                            latest.close_price,
                            latest.closed_at,
                            total_pnl,
                            latest.closed_at,
                            deal_source if deal_source is not None else "EA",
                            account_id,
                        ),
                    )

    def list_accounts(self) -> list[str]:
        """Return distinct non-empty MT5 account IDs ordered by most recent activity."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT account_id
                FROM trades
                WHERE account_id != ''
                GROUP BY account_id
                ORDER BY MAX(COALESCE(closed_at, opened_at)) DESC
                """
            ).fetchall()
        return [str(r[0]) for r in rows]

    def get_stats(
        self,
        source: Literal["EA", "MANUAL"] | None = None,
        account_id: str | None = None,
    ) -> JournalStats:
        """Compute journal statistics for /stats command, optionally filtered by source and account_id."""
        clauses: list[str] = []
        params_list: list[str] = []
        if source is not None:
            clauses.append("source = ?")
            params_list.append(source)
        if account_id is not None:
            clauses.append("account_id = ?")
            params_list.append(account_id)
        extra_and = (" AND " + " AND ".join(clauses)) if clauses else ""
        extra_where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params = tuple(params_list)
        with self._connect() as conn:
            total_analyses = conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
            actionable = conn.execute(
                "SELECT COUNT(*) FROM signals WHERE order_intent != 'NONE'"
            ).fetchone()[0]
            opened = conn.execute(f"SELECT COUNT(*) FROM trades{extra_where}", params).fetchone()[0]
            closed = conn.execute(
                f"SELECT COUNT(*) FROM trades WHERE status = 'CLOSED'{extra_and}", params
            ).fetchone()[0]
            be_count = conn.execute(
                f"SELECT COUNT(*) FROM trades WHERE be_applied = 1{extra_and}", params
            ).fetchone()[0]
            wins = conn.execute(
                f"SELECT COUNT(*) FROM trades WHERE status = 'CLOSED' AND last_profit > 0{extra_and}",
                params,
            ).fetchone()[0]
            losses = conn.execute(
                f"SELECT COUNT(*) FROM trades WHERE status = 'CLOSED' AND last_profit <= 0{extra_and}",
                params,
            ).fetchone()[0]
            net_pnl = conn.execute(
                f"SELECT COALESCE(SUM(last_profit), 0.0) FROM trades WHERE status = 'CLOSED'{extra_and}",
                params,
            ).fetchone()[0]
            gross_win = conn.execute(
                f"SELECT COALESCE(SUM(last_profit), 0.0) FROM trades WHERE status = 'CLOSED' AND last_profit > 0{extra_and}",
                params,
            ).fetchone()[0]
            gross_loss = conn.execute(
                f"SELECT COALESCE(ABS(SUM(last_profit)), 0.0) FROM trades WHERE status = 'CLOSED' AND last_profit <= 0{extra_and}",
                params,
            ).fetchone()[0]
            buy_wins = conn.execute(
                f"SELECT COUNT(*) FROM trades WHERE status = 'CLOSED' AND side = 'BUY' AND last_profit > 0{extra_and}",
                params,
            ).fetchone()[0]
            buy_losses = conn.execute(
                f"SELECT COUNT(*) FROM trades WHERE status = 'CLOSED' AND side = 'BUY' AND last_profit <= 0{extra_and}",
                params,
            ).fetchone()[0]
            sell_wins = conn.execute(
                f"SELECT COUNT(*) FROM trades WHERE status = 'CLOSED' AND side = 'SELL' AND last_profit > 0{extra_and}",
                params,
            ).fetchone()[0]
            sell_losses = conn.execute(
                f"SELECT COUNT(*) FROM trades WHERE status = 'CLOSED' AND side = 'SELL' AND last_profit <= 0{extra_and}",
                params,
            ).fetchone()[0]
            avg_slip = conn.execute(
                f"SELECT COALESCE(AVG(ABS(open_price - expected_price)), 0.0) FROM trades WHERE expected_price > 0.0 AND open_price > 0.0{extra_and}",
                params,
            ).fetchone()[0]

        win_rate = (wins / closed * 100.0) if closed > 0 else 0.0
        pf = (float(gross_win) / float(gross_loss)) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
        return JournalStats(
            total_analyses=total_analyses,
            actionable_signals=actionable,
            trades_opened=opened,
            trades_closed=closed,
            be_triggered_count=be_count,
            wins=wins,
            losses=losses,
            win_rate_pct=round(win_rate, 1),
            net_realized_pnl=round(float(net_pnl), 2),
            profit_factor=round(pf, 2),
            buy_wins=buy_wins,
            buy_losses=buy_losses,
            sell_wins=sell_wins,
            sell_losses=sell_losses,
            avg_slippage_usd=round(float(avg_slip), 2),
        )

    def get_closed_pnl_since(self, since_unix: int) -> float:
        """Return sum of closed trade PnL opened on or after since_unix (UTC)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(last_profit), 0.0) FROM trades WHERE status = 'CLOSED' AND opened_at >= ?",
                (int(since_unix),),
            ).fetchone()
            return float(row[0]) if row and row[0] is not None else 0.0

    def format_learning_context(self, limit_trades: int = 8, limit_signals: int = 5) -> str:
        """Build a compact self-learning feedback block from past closed EA trades and setups."""
        stats = self.get_stats(source="EA")
        with self._connect() as conn:
            side_rows = conn.execute(
                """
                SELECT side,
                       COUNT(*) AS total,
                       SUM(CASE WHEN last_profit > 0 THEN 1 ELSE 0 END) AS wins,
                       COALESCE(SUM(last_profit), 0.0) AS pnl
                FROM trades
                WHERE status = 'CLOSED' AND source = 'EA'
                GROUP BY side
                """
            ).fetchall()
            recent_trades = conn.execute(
                """
                SELECT ticket, side, volume, open_price, last_profit, be_applied
                FROM trades
                WHERE status = 'CLOSED' AND source = 'EA'
                ORDER BY COALESCE(closed_at, opened_at) DESC
                LIMIT ?
                """,
                (limit_trades,),
            ).fetchall()
            recent_signals = conn.execute(
                """
                SELECT bias, order_intent, confluence_score, session_name, validation_note
                FROM signals
                WHERE order_intent != 'NONE'
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit_signals,),
            ).fetchall()

        if stats.trades_closed == 0 and not recent_signals:
            return "No closed trades or actionable history recorded yet (fresh journal baseline)."

        lines = [
            (
                f"Overall Closed Performance: {stats.wins}W/{stats.losses}L "
                f"({stats.win_rate_pct:.1f}%), BE triggered={stats.be_triggered_count}, "
                f"Net PnL=${stats.net_realized_pnl:+.2f}"
            )
        ]
        if side_rows:
            side_parts = [
                f"{side}: {wins}/{total} wins (${pnl:+.2f})"
                for side, total, wins, pnl in side_rows
            ]
            lines.append("By Side: " + " | ".join(side_parts))
        if recent_trades:
            lines.append("Recent Closed Trades (newest->oldest):")
            for ticket, side, vol, op, pnl, be in recent_trades:
                outcome = "WIN" if pnl > 0 else "LOSS"
                lines.append(
                    f"  - #{ticket} {side} {vol:.2f}@{op:.2f} -> {outcome} (${pnl:+.2f}, BE={'yes' if be else 'no'})"
                )
        if recent_signals:
            lines.append("Recent Actionable Setups (newest->oldest):")
            for bias, intent, score, sess, note in recent_signals:
                lines.append(
                    f"  - {intent} ({bias}) in {sess} | Score={score}/5 | {note}"
                )
        return "\n".join(lines)
