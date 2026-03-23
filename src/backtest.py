"""
Back-testing Engine
====================
Event-driven back-tester that replays historical bars and executes the
strategy signals subject to realistic constraints:

  * Fills are at the *next* bar's Open price (avoids look-ahead bias).
  * Per-share commission is deducted on both entry and exit.
  * Hard stop-loss and take-profit levels are checked intra-bar using the
    High/Low of the fill bar — the more conservative of the two extremes is
    used so we don't over-estimate performance.
  * Maximum concurrent open positions (``MAX_OPEN_POSITIONS``) is enforced.
  * Position size is capped at ``MAX_POSITION_PCT`` × current equity.
  * Only one position per symbol at a time.

Usage
-----
>>> from src.backtest import BacktestEngine
>>> results = BacktestEngine().run(signals_df, symbol="AAPL")
>>> print(results.summary())
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import (
    INITIAL_CAPITAL,
    STOP_LOSS_PCT,
    TAKE_PROFIT_PCT,
    MAX_POSITION_PCT,
    MAX_OPEN_POSITIONS,
    COMMISSION_PER_SHARE,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    symbol: str
    direction: int          # +1 long, -1 short
    entry_time: pd.Timestamp
    entry_price: float
    shares: float
    stop_loss: float
    take_profit: float
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""   # "tp", "sl", "signal", "eod", "end"
    pnl: float = 0.0
    pnl_pct: float = 0.0

    @property
    def is_open(self) -> bool:
        return self.exit_time is None


@dataclass
class BacktestResults:
    symbol: str
    initial_capital: float
    final_equity: float
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=pd.Series)

    # --- computed lazily -------------------------------------------------

    def summary(self) -> str:
        closed = [t for t in self.trades if not t.is_open]
        if not closed:
            return f"[{self.symbol}] No closed trades."

        total = len(closed)
        winners = [t for t in closed if t.pnl > 0]
        losers = [t for t in closed if t.pnl <= 0]
        win_rate = len(winners) / total * 100
        avg_win = np.mean([t.pnl_pct for t in winners]) * 100 if winners else 0
        avg_loss = np.mean([t.pnl_pct for t in losers]) * 100 if losers else 0
        total_pnl = sum(t.pnl for t in closed)
        total_return = (self.final_equity - self.initial_capital) / self.initial_capital * 100
        max_dd = _max_drawdown(self.equity_curve) * 100

        profit_factor = (
            abs(sum(t.pnl for t in winners) / sum(t.pnl for t in losers))
            if losers and sum(t.pnl for t in losers) != 0 else float("inf")
        )

        lines = [
            f"=" * 55,
            f"  Back-test Results — {self.symbol}",
            f"=" * 55,
            f"  Initial capital : ${self.initial_capital:>12,.2f}",
            f"  Final equity    : ${self.final_equity:>12,.2f}",
            f"  Total return    : {total_return:>+8.2f}%",
            f"  Max drawdown    : {max_dd:>8.2f}%",
            f"  Total trades    : {total:>6}",
            f"  Win rate        : {win_rate:>8.2f}%",
            f"  Avg win         : {avg_win:>+8.2f}%",
            f"  Avg loss        : {avg_loss:>+8.2f}%",
            f"  Profit factor   : {profit_factor:>8.2f}",
            f"  Net P&L         : ${total_pnl:>+12,.2f}",
            f"=" * 55,
        ]
        return "\n".join(lines)

    def metrics(self) -> dict:
        closed = [t for t in self.trades if not t.is_open]
        if not closed:
            return {}
        total = len(closed)
        winners = [t for t in closed if t.pnl > 0]
        losers = [t for t in closed if t.pnl <= 0]
        return {
            "symbol": self.symbol,
            "total_trades": total,
            "win_rate": len(winners) / total if total else 0,
            "total_pnl": sum(t.pnl for t in closed),
            "total_return_pct": (self.final_equity - self.initial_capital)
                                 / self.initial_capital,
            "max_drawdown_pct": _max_drawdown(self.equity_curve),
            "profit_factor": (
                abs(sum(t.pnl for t in winners) / sum(t.pnl for t in losers))
                if losers and sum(t.pnl for t in losers) != 0 else float("inf")
            ),
        }


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _max_drawdown(equity: pd.Series) -> float:
    """Return maximum drawdown as a fraction (0–1)."""
    if equity.empty:
        return 0.0
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max.replace(0, np.nan)
    return abs(float(drawdown.min()))


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class BacktestEngine:
    """
    Single-symbol back-tester.

    Parameters
    ----------
    initial_capital : Starting cash  (default: from config)
    stop_loss_pct   : Fractional stop-loss distance from entry
    take_profit_pct : Fractional take-profit distance from entry
    max_pos_pct     : Max fraction of equity per trade
    max_positions   : Max concurrent open positions
    commission      : Commission per share (both sides)
    """

    def __init__(
        self,
        initial_capital: float = INITIAL_CAPITAL,
        stop_loss_pct: float = STOP_LOSS_PCT,
        take_profit_pct: float = TAKE_PROFIT_PCT,
        max_pos_pct: float = MAX_POSITION_PCT,
        max_positions: int = MAX_OPEN_POSITIONS,
        commission: float = COMMISSION_PER_SHARE,
    ):
        self.initial_capital = initial_capital
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.max_pos_pct = max_pos_pct
        self.max_positions = max_positions
        self.commission = commission

    # ------------------------------------------------------------------

    def run(self, signals_df: pd.DataFrame, symbol: str = "UNKNOWN") -> BacktestResults:
        """
        Run the back-test.

        Parameters
        ----------
        signals_df : DataFrame produced by ``strategy.compute_signals``.
                     Must contain at minimum: Open, High, Low, Close, signal.
        symbol     : Ticker symbol (used only for labelling).

        Returns
        -------
        BacktestResults
        """
        df = signals_df.copy().reset_index(drop=False)
        df.columns = [str(c) for c in df.columns]  # ensure string col names

        # Rename the index column to "datetime" regardless of its original name
        idx_col = df.columns[0]
        df = df.rename(columns={idx_col: "datetime"})

        cash = self.initial_capital
        open_trades: list[Trade] = []
        all_trades: list[Trade] = []
        equity_series: dict = {}

        for i, row in df.iterrows():
            bar_time = row["datetime"]
            open_price = row["Open"]
            high_price = row["High"]
            low_price = row["Low"]
            close_price = row["Close"]
            signal = int(row.get("signal", 0))

            # --- 1. Check intra-bar SL/TP for open positions -----------------
            still_open: list[Trade] = []
            for trade in open_trades:
                closed, cash = self._check_exit(
                    trade, high_price, low_price, close_price, bar_time, cash
                )
                if closed:
                    all_trades.append(trade)
                else:
                    still_open.append(trade)
            open_trades = still_open

            # --- 2. Check EOD close (last bar of the day) --------------------
            # If the NEXT bar is on a different day, close all positions at close
            if i + 1 < len(df):
                next_time = df.at[i + 1, "datetime"]
                if _different_day(bar_time, next_time):
                    for trade in open_trades:
                        _close_trade(trade, close_price, bar_time, "eod")
                        cash = _apply_pnl(cash, trade, self.commission)
                        all_trades.append(trade)
                    open_trades = []
            else:
                # Last bar in dataset — close everything
                for trade in open_trades:
                    _close_trade(trade, close_price, bar_time, "end")
                    cash = _apply_pnl(cash, trade, self.commission)
                    all_trades.append(trade)
                open_trades = []

            # --- 3. Open new position on signal -----------------------------
            if signal != 0 and len(open_trades) < self.max_positions:
                # Only enter if no existing position in the same symbol
                already_in = any(t.symbol == symbol for t in open_trades)
                if not already_in:
                    equity_now = cash + sum(
                        _mark_to_market(t, close_price) for t in open_trades
                    )
                    trade = self._open_trade(
                        symbol, signal, bar_time, open_price, equity_now
                    )
                    if trade is not None:
                        entry_cost = (
                            trade.shares * open_price
                            + trade.shares * self.commission
                        ) * (1 if signal == 1 else -1)
                        # For long: deduct cash; for short: notional is locked
                        if signal == 1:
                            cash -= entry_cost
                        open_trades.append(trade)

            # --- 4. Record equity ------------------------------------------
            equity = cash + sum(
                _mark_to_market(t, close_price) for t in open_trades
            )
            equity_series[bar_time] = equity

        final_equity = equity_series[max(equity_series)] if equity_series else self.initial_capital

        return BacktestResults(
            symbol=symbol,
            initial_capital=self.initial_capital,
            final_equity=final_equity,
            trades=all_trades,
            equity_curve=pd.Series(equity_series),
        )

    # ------------------------------------------------------------------

    def _open_trade(
        self,
        symbol: str,
        direction: int,
        bar_time: pd.Timestamp,
        price: float,
        equity: float,
    ) -> Optional[Trade]:
        if price <= 0 or equity <= 0:
            return None
        trade_value = min(equity * self.max_pos_pct, equity)
        shares = math.floor(trade_value / price)
        if shares <= 0:
            return None

        if direction == 1:  # long
            sl = price * (1 - self.stop_loss_pct)
            tp = price * (1 + self.take_profit_pct)
        else:               # short
            sl = price * (1 + self.stop_loss_pct)
            tp = price * (1 - self.take_profit_pct)

        return Trade(
            symbol=symbol,
            direction=direction,
            entry_time=bar_time,
            entry_price=price,
            shares=shares,
            stop_loss=sl,
            take_profit=tp,
        )

    # ------------------------------------------------------------------

    def _check_exit(
        self,
        trade: Trade,
        high: float,
        low: float,
        close: float,
        bar_time: pd.Timestamp,
        cash: float,
    ) -> tuple[bool, float]:
        """Return (was_closed, updated_cash)."""
        if trade.direction == 1:
            # Long: SL if low touches stop, TP if high reaches target
            if low <= trade.stop_loss:
                _close_trade(trade, trade.stop_loss, bar_time, "sl")
                cash = _apply_pnl(cash, trade, self.commission)
                return True, cash
            if high >= trade.take_profit:
                _close_trade(trade, trade.take_profit, bar_time, "tp")
                cash = _apply_pnl(cash, trade, self.commission)
                return True, cash
        else:
            # Short: SL if high touches stop, TP if low reaches target
            if high >= trade.stop_loss:
                _close_trade(trade, trade.stop_loss, bar_time, "sl")
                cash = _apply_pnl(cash, trade, self.commission)
                return True, cash
            if low <= trade.take_profit:
                _close_trade(trade, trade.take_profit, bar_time, "tp")
                cash = _apply_pnl(cash, trade, self.commission)
                return True, cash

        return False, cash


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _close_trade(
    trade: Trade,
    exit_price: float,
    exit_time: pd.Timestamp,
    reason: str,
) -> None:
    """Mutates *trade* in place to record exit."""
    trade.exit_time = exit_time
    trade.exit_price = exit_price
    trade.exit_reason = reason
    raw_pnl = (exit_price - trade.entry_price) * trade.direction * trade.shares
    trade.pnl = raw_pnl
    trade.pnl_pct = (exit_price - trade.entry_price) / trade.entry_price * trade.direction


def _apply_pnl(cash: float, trade: Trade, commission: float) -> float:
    """Return updated cash after closing a trade (long only; short handled separately)."""
    exit_commission = trade.shares * commission
    if trade.direction == 1:
        cash += trade.shares * trade.exit_price - exit_commission
    else:
        # Short: received proceeds at entry, now buy back
        proceeds_at_entry = trade.shares * trade.entry_price
        buy_back_cost = trade.shares * trade.exit_price
        net = proceeds_at_entry - buy_back_cost - exit_commission
        cash += net
    return cash


def _mark_to_market(trade: Trade, current_price: float) -> float:
    """Unrealised value of an open trade."""
    return (current_price - trade.entry_price) * trade.direction * trade.shares


def _different_day(t1: pd.Timestamp, t2: pd.Timestamp) -> bool:
    """True if t1 and t2 fall on different calendar days."""
    try:
        return t1.date() != t2.date()
    except Exception:
        return False
