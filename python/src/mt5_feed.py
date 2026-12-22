"""Live MetaTrader 5 historical and closed-bar feed.

Provides deterministic closed-bar fetching starting at MT5 shift pos=1,
ensuring currently-forming bars are never leaked to causal inference pipelines.
Supports test-double injection for dependency injection and deterministic testing.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import pandas as pd

from python.src.ml_features import bars_to_dataframe
from python.src.schemas import EaClosedDeal, OhlcvBar

logger = logging.getLogger("mt5_feed")

TimeframeStr = Literal["M5", "M15", "H1", "H4", "D1"]


class Mt5Feed:
    """Historical and closed-bar feed communicating with MetaTrader5 terminal."""

    TIMEFRAME_MAP: dict[str, int] = {
        "M5": 5,
        "M15": 15,
        "H1": 16385,
        "H4": 16388,
        "D1": 16408,
    }

    def __init__(self, symbol: str = "XAUUSDm", mt5_module: Any | None = None) -> None:
        self.symbol = symbol
        self._mt5 = mt5_module
        self._initialized = False
        self._symbol_selected = False

    def _ensure_initialized(self) -> None:
        """Ensure MetaTrader5 connection is initialized and valid."""
        if self._mt5 is None:
            try:
                import MetaTrader5 as mt5_real

                if mt5_real is None:
                    raise ImportError("MetaTrader5 module is None")
                self._mt5 = mt5_real
            except (ImportError, Exception) as exc:
                raise RuntimeError(
                    f"MetaTrader5 package is not available or failed to import: {exc}"
                ) from exc

        if not self._initialized:
            init_ok = self._mt5.initialize()
            if not init_ok:
                err = getattr(self._mt5, "last_error", lambda: "unknown")()
                raise RuntimeError(f"MetaTrader5 initialize() failed: {err}")
            self._initialized = True

    def shutdown(self) -> None:
        """Shutdown MT5 connection if active."""
        if self._initialized and self._mt5 is not None:
            if hasattr(self._mt5, "shutdown"):
                try:
                    self._mt5.shutdown()
                except Exception as exc:
                    logger.warning("Error during MT5 shutdown: %s", exc)
            self._initialized = False
            self._symbol_selected = False

    def _reconnect(self) -> None:
        """Reset dead MT5 IPC session and re-initialize."""
        logger.warning("MT5 IPC error detected for '%s'; attempting automatic reconnect...", self.symbol)
        self.shutdown()
        self._initialized = False
        self._symbol_selected = False
        self._ensure_initialized()

    def _ensure_symbol_selected(self) -> bool:
        """Select self.symbol once per MT5 session instead of every IPC call."""
        if self._symbol_selected:
            return True
        if self._mt5.symbol_select(self.symbol, True):
            self._symbol_selected = True
            return True
        return False

    def fetch_latest_closed_bar_time(self, timeframe: TimeframeStr = "M5") -> int | None:
        """Fast 0.04ms peek of the latest closed bar timestamp (shift pos=1) without building a DataFrame."""
        try:
            self._ensure_initialized()
            tf_val = self._resolve_timeframe(timeframe)
            for attempt in range(2):
                if not self._ensure_symbol_selected():
                    if attempt == 0:
                        self._reconnect()
                        continue
                    return None
                rates = self._mt5.copy_rates_from_pos(self.symbol, tf_val, 1, 1)
                if rates is not None and len(rates) > 0:
                    row = rates[0]
                    if isinstance(row, dict):
                        return int(row.get("t", row.get("time", 0)))
                    if hasattr(row, "dtype") and getattr(row.dtype, "names", None):
                        names = row.dtype.names
                        return int(row["time"]) if "time" in names else int(row["t"])
                    t_attr = getattr(row, "t", getattr(row, "time", None))
                    if t_attr is not None:
                        return int(t_attr)
                    return int(row[0])
                if attempt == 0:
                    self._reconnect()
                    continue
                return None
            return None
        except Exception as exc:
            logger.debug("Fast closed-bar peek failed (%s): %s", timeframe, exc)
            return None

    def _resolve_timeframe(self, timeframe: TimeframeStr) -> int:
        """Resolve timeframe string ('M5', 'M15', 'H1') to MT5 timeframe integer constant."""
        tf_attr = f"TIMEFRAME_{timeframe}"
        if self._mt5 is not None and hasattr(self._mt5, tf_attr):
            return int(getattr(self._mt5, tf_attr))
        if timeframe in self.TIMEFRAME_MAP:
            return self.TIMEFRAME_MAP[timeframe]
        raise ValueError(
            f"Unsupported timeframe '{timeframe}'. Allowed timeframes: {list(self.TIMEFRAME_MAP.keys())}"
        )

    def fetch_closed_bars(self, timeframe: TimeframeStr, count: int) -> pd.DataFrame:
        """Fetch count closed bars starting strictly at start_pos=1.

        MT5 shift pos=0 is the currently forming unclosed candle.
        Requesting start_pos=1 guarantees only closed candles are retrieved.
        Automatically reconnects once on transient IPC disconnects (-10001).

        Returns DataFrame with schema: ['t', 'o', 'h', 'l', 'c', 'v']
        sorted ascending by 't' with duplicate timestamps dropped.
        """
        if count <= 0:
            raise ValueError(f"count must be a positive integer, got {count}")

        self._ensure_initialized()

        tf_val = self._resolve_timeframe(timeframe)

        rates = None
        for attempt in range(2):
            if not self._ensure_symbol_selected():
                err = getattr(self._mt5, "last_error", lambda: "unknown")()
                if attempt == 0:
                    try:
                        self._reconnect()
                        continue
                    except RuntimeError:
                        pass
                raise RuntimeError(
                    f"Failed to select symbol '{self.symbol}' in MetaTrader5: {err}"
                )

            rates = self._mt5.copy_rates_from_pos(self.symbol, tf_val, 1, count)
            if rates is not None and len(rates) > 0:
                break

            err = getattr(self._mt5, "last_error", lambda: "unknown")()
            if attempt == 0:
                try:
                    self._reconnect()
                    continue
                except RuntimeError:
                    pass
            raise RuntimeError(
                f"copy_rates_from_pos('{self.symbol}', {timeframe}, 1, {count}) returned None or empty: {err}"
            )

        bars = self._parse_rates_to_ohlcv(rates)
        df = bars_to_dataframe(bars)
        if df.empty:
            raise RuntimeError(
                f"No valid bars parsed for '{self.symbol}' ({timeframe})"
            )

        # Drop duplicate timestamps, keeping the last occurrence, and sort ascending by 't'
        df = df.drop_duplicates(subset=["t"], keep="last").sort_values("t").reset_index(drop=True)

        if not df["t"].is_monotonic_increasing:
            raise RuntimeError(
                f"Bar timestamps for '{self.symbol}' ({timeframe}) are not monotonic increasing after sorting"
            )

        return df

    def fetch_tick_spread(self) -> tuple[float, float, float]:
        """Fetch current (bid, ask, spread_usd) from MT5.

        Automatically reconnects once on transient IPC failure.
        Returns (0.0, 0.0, 0.0) safely on any error, missing tick, or disconnected terminal.
        """
        try:
            self._ensure_initialized()
            tick = None
            for attempt in range(2):
                if not self._ensure_symbol_selected():
                    if attempt == 0:
                        self._reconnect()
                        continue
                    return (0.0, 0.0, 0.0)

                tick = self._mt5.symbol_info_tick(self.symbol)
                if tick:
                    break
                if attempt == 0:
                    self._reconnect()
                    continue
                return (0.0, 0.0, 0.0)

            if not tick:
                return (0.0, 0.0, 0.0)

            bid = float(getattr(tick, "bid", 0.0))
            ask = float(getattr(tick, "ask", 0.0))
            if bid <= 0.0 or ask <= 0.0:
                return (0.0, 0.0, 0.0)

            spread = ask - bid
            return (bid, ask, spread)
        except Exception as exc:
            logger.debug("Safe tick/spread fetch failure: %s", exc)
            return (0.0, 0.0, 0.0)

    def get_account_login(self) -> str:
        """Return the active MT5 account login ID as a string, or '' if unavailable."""
        try:
            self._ensure_initialized()
            if not hasattr(self._mt5, "account_info"):
                return ""
            info = self._mt5.account_info()
            login = int(getattr(info, "login", 0) or 0) if info is not None else 0
            return str(login) if login > 0 else ""
        except Exception:  # noqa: BLE001
            return ""

    def fetch_closed_deals(self, days: int | None = None) -> tuple[list[EaClosedDeal], set[int]]:
        """Fetch historical exit deals for self.symbol and active open position tickets."""
        active_tickets: set[int] = set()
        try:
            self._ensure_initialized()
            if hasattr(self._mt5, "positions_get"):
                open_positions = self._mt5.positions_get(symbol=self.symbol)
                for p in open_positions or []:
                    ticket = int(getattr(p, "ticket", 0))
                    if ticket > 0:
                        active_tickets.add(ticket)

            date_to = datetime.now(timezone.utc) + timedelta(days=2)
            date_from = (
                datetime(2020, 1, 1, tzinfo=timezone.utc)
                if days is None
                else date_to - timedelta(days=days + 2)
            )
            raw_deals = None
            for attempt in range(2):
                raw_deals = self._mt5.history_deals_get(date_from, date_to)
                if raw_deals is not None:
                    break
                if attempt == 0:
                    self._reconnect()

            in_magic_by_pos: dict[int, int] = {}
            for d in raw_deals or []:
                if getattr(d, "symbol", "") != self.symbol:
                    continue
                if int(getattr(d, "entry", -1)) == 0:
                    pos_id = int(getattr(d, "position_id", 0))
                    if pos_id > 0:
                        in_magic_by_pos[pos_id] = int(getattr(d, "magic", 0))

            deals: list[EaClosedDeal] = []
            for d in raw_deals or []:
                if getattr(d, "symbol", "") != self.symbol:
                    continue
                if int(getattr(d, "entry", -1)) not in (1, 2):
                    continue
                pos_id = int(getattr(d, "position_id", 0))
                if pos_id <= 0:
                    continue
                dtype = int(getattr(d, "type", 0))
                orig_side = "BUY" if dtype == 1 else "SELL"
                net_pnl = round(
                    float(getattr(d, "profit", 0.0))
                    + float(getattr(d, "swap", 0.0))
                    + float(getattr(d, "commission", 0.0))
                    + float(getattr(d, "fee", 0.0)),
                    2,
                )
                deals.append(
                    EaClosedDeal(
                        pos_id=pos_id,
                        side=orig_side,
                        volume=float(getattr(d, "volume", 0.0)),
                        close_price=float(getattr(d, "price", 0.0)),
                        net_pnl=net_pnl,
                        closed_at=int(getattr(d, "time", 0)),
                        magic=in_magic_by_pos.get(pos_id, int(getattr(d, "magic", 0))),
                    )
                )
            return deals, active_tickets
        except Exception as exc:
            logger.debug("Failed to fetch closed MT5 deals: %s", exc)
            return [], active_tickets

    @staticmethod
    def _parse_rates_to_ohlcv(rates: Any) -> list[OhlcvBar]:
        """Convert various rate formats (numpy structured array, records, dicts) to list[OhlcvBar]."""
        bars: list[OhlcvBar] = []

        if isinstance(rates, pd.DataFrame):
            records = rates.to_dict(orient="records")
            return Mt5Feed._parse_rates_to_ohlcv(records)

        for row in rates:
            if isinstance(row, OhlcvBar):
                bars.append(row)
            elif isinstance(row, dict):
                bars.append(
                    OhlcvBar(
                        t=int(row.get("t", row.get("time", 0))),
                        o=float(row.get("o", row.get("open", 0.0))),
                        h=float(row.get("h", row.get("high", 0.0))),
                        l=float(row.get("l", row.get("low", 0.0))),
                        c=float(row.get("c", row.get("close", 0.0))),
                        v=int(row.get("v", row.get("tick_volume", row.get("volume", 0)))),
                    )
                )
            elif hasattr(row, "dtype") and getattr(row.dtype, "names", None):
                names = row.dtype.names
                t = int(row["time"]) if "time" in names else int(row["t"])
                o = float(row["open"]) if "open" in names else float(row["o"])
                h = float(row["high"]) if "high" in names else float(row["h"])
                l = float(row["low"]) if "low" in names else float(row["l"])
                c = float(row["close"]) if "close" in names else float(row["c"])
                v = int(
                    row["tick_volume"]
                    if "tick_volume" in names
                    else (row["volume"] if "volume" in names else row["v"])
                )
                bars.append(OhlcvBar(t=t, o=o, h=h, l=l, c=c, v=v))
            else:
                t = getattr(row, "t", getattr(row, "time", None))
                o = getattr(row, "o", getattr(row, "open", None))
                h = getattr(row, "h", getattr(row, "high", None))
                l = getattr(row, "l", getattr(row, "low", None))
                c = getattr(row, "c", getattr(row, "close", None))
                v = getattr(row, "v", getattr(row, "tick_volume", getattr(row, "volume", 0)))
                if t is not None and o is not None:
                    bars.append(
                        OhlcvBar(t=int(t), o=float(o), h=float(h), l=float(l), c=float(c), v=int(v))
                    )
                elif hasattr(row, "__getitem__"):
                    bars.append(
                        OhlcvBar(
                            t=int(row[0]),
                            o=float(row[1]),
                            h=float(row[2]),
                            l=float(row[3]),
                            c=float(row[4]),
                            v=int(row[5]),
                        )
                    )
                else:
                    raise ValueError(f"Unsupported rate record format: {type(row)}")

        return bars
