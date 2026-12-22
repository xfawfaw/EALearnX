"""Tests for scripts/weekly_audit.py."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

from scripts.weekly_audit import generate_weekly_report, summarize_trades


def _ts(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(dt.datetime(year, month, day, hour, minute, tzinfo=dt.timezone.utc).timestamp())


def test_summarize_trades_metrics() -> None:
    rows = [
        {"last_profit": 200.0, "be_applied": 1},
        {"last_profit": -100.0, "be_applied": 0},
        {"last_profit": 300.0, "be_applied": 1},
    ]
    s = summarize_trades("Test", rows, r_multiples=[2.0, -1.0, 3.0])
    assert s.count == 3
    assert s.wins == 2
    assert s.losses == 1
    assert round(s.win_rate_pct, 1) == 66.7
    assert s.net_pnl == 400.0
    assert s.profit_factor == 5.0
    assert s.max_dd_usc == 100.0
    assert round(s.total_r, 2) == 4.00
    assert s.be_count == 2


def test_generate_weekly_report_separates_manual_and_buckets(tmp_path: Path) -> None:
    db_path = tmp_path / "journal.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE signals (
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
            validation_note TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE trades (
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
            expected_price REAL NOT NULL DEFAULT 0.0
        )
        """
    )
    # Two allowed signals: B1 (gap=0.20) and B2 (gap=0.02)
    conn.execute(
        "INSERT INTO signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("sig_b1", _ts(2026, 12, 7, 8, 0), "BULLISH", "MARKET_BUY", 1, 5, 0.55, 0.0, "LONDON_KILLZONE", 3700.0, 3690.0, 3725.0, "P(L)=0.55/P(S)=0.35 (th=0.42)"),
    )
    conn.execute(
        "INSERT INTO signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("sig_b2", _ts(2026, 12, 7, 15, 0), "BEARISH", "MARKET_SELL", 1, 5, 0.44, 0.0, "NY_OVERLAP_KILLZONE", 3710.0, 3720.0, 3685.0, "P(L)=0.42/P(S)=0.44 (th=0.42) | B2-Layer(TP1 1.25x)"),
    )
    conn.execute(
        "INSERT INTO signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("sig_blk", _ts(2026, 12, 7, 2, 0), "NEUTRAL", "NONE", 0, 0, 0.30, 0.0, "ASIAN_SESSION", 0.0, 0.0, 0.0, "Outside kill zone: Asian"),
    )
    # EA trades + 1 manual trade
    conn.execute(
        "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (101, "XAUUSDc", "BUY", 0.50, 3700.0, 3700.3, 3725.0, _ts(2026, 12, 7, 8, 1), 1, 500.0, _ts(2026, 12, 7, 8, 30), "CLOSED", "sig_b1", 3700.0),
    )
    conn.execute(
        "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (102, "XAUUSDc", "SELL", 0.50, 3710.0, 3720.0, 3685.0, _ts(2026, 12, 7, 15, 1), 0, -500.0, _ts(2026, 12, 7, 15, 10), "CLOSED", "sig_b2", 3710.0),
    )
    conn.execute(
        "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (103, "XAUUSDc", "BUY", 0.50, 3715.0, 0.0, 0.0, _ts(2026, 12, 7, 16, 0), 0, -40.0, _ts(2026, 12, 7, 16, 0), "CLOSED", "", 0.0),
    )
    conn.commit()
    conn.close()

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "intraday_mode_metrics.json").write_text(
        json.dumps({"verified_for_live": True, "oos_trades": 20, "oos_win_rate": 0.65, "oos_profit_factor": 2.1, "chosen_threshold": 0.42}),
        encoding="utf-8",
    )

    report = generate_weekly_report(
        db_path=db_path,
        start_date=dt.date(2026, 12, 7),
        end_date=dt.date(2026, 12, 12),
        models_dir=models_dir,
    )
    assert "| This Week (All) | 3 (1/2) | 33.3% | -40.00 |" in report
    assert "| This Week (EA-Only) | 2 (1/1) | 50.0% | +0.00 |" in report
    assert "Excluded 1 manual/untagged trade(s): #103" in report
    assert "| gap>=0.15 |" in report
    assert "| gap<0.06 |" in report
    assert "| B1 |" in report
    assert "| B2 |" in report
    assert "low sample <30" in report


def test_format_weekly_audit_html_compact_and_accurate(tmp_path: Path) -> None:
    from python.src.weekly_audit import format_weekly_audit_html

    db_path = tmp_path / "journal.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE signals (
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
            validation_note TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE trades (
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
            expected_price REAL NOT NULL DEFAULT 0.0
        )
        """
    )
    # Empty week check
    empty_html = format_weekly_audit_html(db_path=db_path, start_date=dt.date(2026, 12, 7), end_date=dt.date(2026, 12, 12))
    assert "WEEKLY EA AUDIT" in empty_html
    assert "No EA trades recorded this week." in empty_html

    # Populated week
    conn.execute(
        "INSERT INTO signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("sig_b1", _ts(2026, 12, 7, 8, 0), "BULLISH", "MARKET_BUY", 1, 5, 0.55, 0.0, "LONDON_KILLZONE", 3700.0, 3690.0, 3725.0, "P(L)=0.55/P(S)=0.35 (th=0.42)"),
    )
    conn.execute(
        "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (101, "XAUUSDc", "BUY", 0.50, 3700.0, 3700.3, 3725.0, _ts(2026, 12, 7, 8, 1), 1, 500.0, _ts(2026, 12, 7, 8, 30), "CLOSED", "sig_b1", 3700.0),
    )
    conn.execute(
        "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (102, "XAUUSDc", "BUY", 0.50, 3715.0, 0.0, 0.0, _ts(2026, 12, 7, 16, 0), 0, -25.0, _ts(2026, 12, 7, 16, 0), "CLOSED", "", 0.0),
    )
    conn.commit()
    conn.close()

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "intraday_mode_metrics.json").write_text(
        json.dumps({"verified_for_live": True, "oos_trades": 23, "oos_win_rate": 0.69, "oos_profit_factor": 10.51, "chosen_threshold": 0.42}),
        encoding="utf-8",
    )

    msg = format_weekly_audit_html(
        db_path=db_path,
        start_date=dt.date(2026, 12, 7),
        end_date=dt.date(2026, 12, 12),
        currency="USC",
        models_dir=models_dir,
    )
    assert len(msg) < 4096
    assert "+500.00 USC" in msg
    assert "Excluded 1 manual trade(s)" in msg
    assert "low-n" in msg
    assert "DRIFT" in msg

    md = generate_weekly_report(
        db_path=db_path,
        start_date=dt.date(2026, 12, 7),
        end_date=dt.date(2026, 12, 12),
        models_dir=models_dir,
    )
    assert "Live vs OOS Drift (Intraday):" in md


def test_weekly_audit_includes_macro_shadow_breakdowns_when_tagged(tmp_path: Path) -> None:
    db_path = tmp_path / "journal_macro.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE signals (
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
        CREATE TABLE trades (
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
            expected_price REAL NOT NULL DEFAULT 0.0
        );
        """
    )
    conn.execute(
        "INSERT INTO signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("sig_m1", _ts(2026, 12, 7, 8, 0), "BULLISH", "MARKET_BUY", 1, 0, 0.55, 0.0, "LONDON_KILLZONE", 3700.0, 3690.0, 3725.0, "P(L)=0.55/P(S)=0.35", "BULLISH", "BULLISH", 0.25, 1, 1),
    )
    conn.execute(
        "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (201, "XAUUSDc", "BUY", 0.50, 3700.0, 3700.3, 3725.0, _ts(2026, 12, 7, 8, 1), 1, 250.0, _ts(2026, 12, 7, 8, 30), "CLOSED", "sig_m1", 3700.0),
    )
    conn.commit()
    conn.close()

    md = generate_weekly_report(
        db_path=db_path,
        start_date=dt.date(2026, 12, 7),
        end_date=dt.date(2026, 12, 12),
    )
    assert "### By H4 Macro Alignment (Shadow)" in md
    assert "| WITH_H4 |" in md
    assert "### By Fib OTE / Sweep (Shadow)" in md
    assert "| OTE_OR_SWEEP |" in md


def test_weekly_audit_uses_explicit_source_column_for_manual_trades(tmp_path: Path) -> None:
    from python.src.weekly_audit import format_weekly_audit_html

    db_path = tmp_path / "journal_src.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE signals (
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
            validation_note TEXT NOT NULL
        );
        CREATE TABLE trades (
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
            source TEXT NOT NULL DEFAULT 'EA'
        );
        """
    )
    conn.execute(
        "INSERT INTO signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("sig_ea1", _ts(2026, 12, 7, 8, 0), "BULLISH", "MARKET_BUY", 1, 0, 0.55, 0.0, "LONDON_KILLZONE", 3700.0, 3690.0, 3725.0, "P(L)=0.55/P(S)=0.35"),
    )
    conn.execute(
        "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (301, "XAUUSDc", "BUY", 0.40, 3700.0, 3690.0, 3725.0, _ts(2026, 12, 7, 8, 1), 1, 300.0, _ts(2026, 12, 7, 8, 30), "CLOSED", "sig_ea1", 3700.0, "EA"),
    )
    # Manual trade WITH SL and TP set -> must still be isolated as MANUAL via source='MANUAL'
    conn.execute(
        "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (302, "XAUUSDc", "SELL", 0.25, 3710.0, 3720.0, 3690.0, _ts(2026, 12, 7, 14, 0), 0, -120.0, _ts(2026, 12, 7, 14, 20), "CLOSED", "", 0.0, "MANUAL"),
    )
    conn.commit()
    conn.close()

    md = generate_weekly_report(db_path=db_path, start_date=dt.date(2026, 12, 7), end_date=dt.date(2026, 12, 12))
    assert "| This Week (EA-Only) | 1 (1/0) | 100.0% | +300.00 |" in md
    assert "| This Week (Manual) | 1 (0/1) | 0.0% | -120.00 |" in md
    assert "Excluded 1 manual/untagged trade(s): #302" in md

    html_msg = format_weekly_audit_html(db_path=db_path, start_date=dt.date(2026, 12, 7), end_date=dt.date(2026, 12, 12), currency="USC")
    assert "Excluded 1 manual trade(s): 0W/1L" in html_msg


def test_weekly_audit_account_id_filter_and_multi_account_balance_guard(tmp_path: Path) -> None:
    from python.src.weekly_audit import format_weekly_audit_html

    db_path = tmp_path / "journal_multi.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE signals (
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
            validation_note TEXT NOT NULL
        );
        CREATE TABLE trades (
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
    conn.execute(
        "INSERT INTO signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("sig_a1", _ts(2026, 12, 15, 15, 0), "BEARISH", "MARKET_SELL", 1, 0, 0.57, 0.0, "NY_OVERLAP_KILLZONE", 3694.0, 3704.0, 3665.0, "P(L)=0.37/P(S)=0.57"),
    )
    conn.execute(
        "INSERT INTO signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("sig_a2", _ts(2026, 12, 17, 7, 0), "BEARISH", "MARKET_SELL", 1, 0, 0.47, 0.0, "LONDON_KILLZONE", 3682.0, 3688.0, 3658.0, "P(L)=0.39/P(S)=0.47"),
    )
    conn.execute(
        "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (401, "XAUUSDc", "SELL", 0.50, 3694.0, 3704.0, 3665.0, _ts(2026, 12, 15, 15, 1), 0, -500.0, _ts(2026, 12, 15, 15, 20), "CLOSED", "sig_a1", 3694.0, "EA", "111"),
    )
    conn.execute(
        "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (402, "XAUUSDc", "SELL", 0.25, 3682.0, 3688.0, 3658.0, _ts(2026, 12, 17, 7, 1), 0, -50.0, _ts(2026, 12, 17, 7, 30), "CLOSED", "sig_a2", 3682.0, "EA", "222"),
    )
    conn.commit()
    conn.close()

    ea_state = tmp_path / "ea_state.json"
    ea_state.write_text(json.dumps({"balance": 2950.0}), encoding="utf-8")

    # Unfiltered multi-account -> includes both, suppresses misleading single-account balance ROI
    md_all = generate_weekly_report(
        db_path=db_path,
        start_date=dt.date(2026, 12, 14),
        end_date=dt.date(2026, 12, 19),
        ea_state_path=ea_state,
    )
    assert "| This Week (EA-Only) | 2 (0/2) | 0.0% | -550.00 |" in md_all
    assert "Multi-account period (#111, #222)" in md_all
    assert "Account balance (est. week start -> end):" not in md_all

    # Filtered to account 222 -> isolates trade #402 and computes exact ROI (3000 -> 2950)
    md_222 = generate_weekly_report(
        db_path=db_path,
        start_date=dt.date(2026, 12, 14),
        end_date=dt.date(2026, 12, 19),
        ea_state_path=ea_state,
        account_id="222",
    )
    assert "[Acct #222]" in md_222
    assert "| This Week (EA-Only) | 1 (0/1) | 0.0% | -50.00 |" in md_222
    assert "`3000.00` -> `2950.00 USC`" in md_222

    html_222 = format_weekly_audit_html(
        db_path=db_path,
        start_date=dt.date(2026, 12, 14),
        end_date=dt.date(2026, 12, 19),
        ea_state_path=ea_state,
        account_id="222",
    )
    assert "#222" in html_222
    assert "3000.00 → 2950.00 USC" in html_222
