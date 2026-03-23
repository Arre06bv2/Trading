"""
Paper Trading Simulator  ($100 000 Demo Account)
==================================================
Simulates a live paper-trading session over recent intraday data.
All positions start from the configured ``INITIAL_CAPITAL`` ($100 000)
and the simulator replays each bar exactly as the back-tester does, but
prints a real-time trade journal to stdout so you can watch it unfold.

The session covers the most recent 60 days of 1-hour bars — the furthest
back yfinance provides intraday data — so results are as close to "live"
as possible without a real broker connection.

Usage (CLI)
-----------
    python run_paper_trading.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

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
from src.backtest import (
    Trade,
    _close_trade,
    _apply_pnl,
    _mark_to_market,
    _different_day,
)


class PaperTrader:
    """
    Paper-trading engine that mirrors ``BacktestEngine`` but logs every
    event to stdout and maintains a running portfolio view.

    Parameters
    ----------
    symbols         : List of ticker symbols to trade.
    initial_capital : Starting demo-account balance (default $100 000).
    stop_loss_pct   : Fractional stop distance from entry.
    take_profit_pct : Fractional take-profit distance from entry.
    max_pos_pct     : Max fraction of equity per single position.
    max_positions   : Max concurrent open positions across all symbols.
    commission      : Commission per share.
    verbose         : If True, print bar-by-bar updates.
    """

    def __init__(
        self,
        symbols: list[str],
        initial_capital: float = INITIAL_CAPITAL,
        stop_loss_pct: float = STOP_LOSS_PCT,
        take_profit_pct: float = TAKE_PROFIT_PCT,
        max_pos_pct: float = MAX_POSITION_PCT,
        max_positions: int = MAX_OPEN_POSITIONS,
        commission: float = COMMISSION_PER_SHARE,
        verbose: bool = True,
    ):
        self.symbols = symbols
        self.cash = initial_capital
        self.initial_capital = initial_capital
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.max_pos_pct = max_pos_pct
        self.max_positions = max_positions
        self.commission = commission
        self.verbose = verbose

        self.open_trades: list[Trade] = []
        self.closed_trades: list[Trade] = []
        self.equity_history: dict[pd.Timestamp, float] = {}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self, signals_by_symbol: dict[str, pd.DataFrame]) -> None:
        """
        Replay all bars across all symbols.

        Parameters
        ----------
        signals_by_symbol : {symbol: signals_df} where signals_df is the
                            output of ``strategy.compute_signals``.
        """
        # Build a merged timeline so we process bars in chronological order
        all_bars = []
        for sym, df in signals_by_symbol.items():
            tmp = df.copy().reset_index()
            tmp.columns = [str(c) for c in tmp.columns]
            idx_col = tmp.columns[0]
            tmp = tmp.rename(columns={idx_col: "datetime"})
            tmp["_symbol"] = sym
            all_bars.append(tmp)

        if not all_bars:
            print("No data available.")
            return

        combined = pd.concat(all_bars, ignore_index=True)
        combined = combined.sort_values("datetime").reset_index(drop=True)

        self._log_header()

        # Track last bar's close per symbol for accurate EOD exit pricing
        prev_close_by_sym: dict[str, float] = {}
        prev_time: Optional[pd.Timestamp] = None

        for idx, row in combined.iterrows():
            bar_time = row["datetime"]
            sym = row["_symbol"]
            open_p = row["Open"]
            high_p = row["High"]
            low_p = row["Low"]
            close_p = row["Close"]
            signal = int(row.get("signal", 0))

            # --- Intra-bar SL/TP check (must run first, before EOD close) ----
            self._check_exits(bar_time, high_p, low_p, close_p, sym)

            # --- EOD close: if this is the last bar of the day for 'sym' -----
            # Look at the next bar for the same symbol to see if it's a new day
            next_same_sym = combined[(combined.index > idx)
                                     & (combined["_symbol"] == sym)]
            if not next_same_sym.empty:
                next_sym_time = next_same_sym.iloc[0]["datetime"]
                if _different_day(bar_time, next_sym_time):
                    # Close all positions in this symbol at today's close
                    self._close_eod_for_symbol(bar_time, close_p, sym)
            else:
                # No more bars for this symbol — close at last price
                self._close_eod_for_symbol(bar_time, close_p, sym)

            # --- Open new position -------------------------------------------
            if signal != 0 and len(self.open_trades) < self.max_positions:
                already_in = any(t.symbol == sym for t in self.open_trades)
                if not already_in:
                    equity_now = self._equity(close_p, sym)
                    self._open(sym, signal, bar_time, open_p, equity_now)

            # --- Record equity -----------------------------------------------
            equity = self._equity(close_p, sym)
            self.equity_history[bar_time] = equity

            prev_close_by_sym[sym] = close_p
            prev_time = bar_time

        # Final close-out
        if self.open_trades:
            last_row = combined.iloc[-1]
            for trade in list(self.open_trades):
                _close_trade(trade, last_row["Close"], last_row["datetime"], "end")
                self.cash = _apply_pnl(self.cash, trade, self.commission)
                self.closed_trades.append(trade)
                self._log_close(trade)
            self.open_trades = []

        self._log_summary()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _equity(self, current_price: float, sym: str) -> float:
        mtm = sum(_mark_to_market(t, current_price)
                  for t in self.open_trades if t.symbol == sym)
        # Other open positions just use entry price as approximation
        other_mtm = sum(t.shares * t.entry_price * t.direction
                        for t in self.open_trades if t.symbol != sym)
        return self.cash + mtm + other_mtm

    def _open(
        self,
        sym: str,
        direction: int,
        bar_time: pd.Timestamp,
        price: float,
        equity: float,
    ) -> None:
        trade_value = min(equity * self.max_pos_pct, equity)
        shares = math.floor(trade_value / price)
        if shares <= 0 or price <= 0:
            return

        sl = price * (1 - self.stop_loss_pct) if direction == 1 else price * (1 + self.stop_loss_pct)
        tp = price * (1 + self.take_profit_pct) if direction == 1 else price * (1 - self.take_profit_pct)

        trade = Trade(
            symbol=sym,
            direction=direction,
            entry_time=bar_time,
            entry_price=price,
            shares=shares,
            stop_loss=sl,
            take_profit=tp,
        )

        if direction == 1:
            cost = shares * price + shares * self.commission
            self.cash -= cost

        self.open_trades.append(trade)
        self._log_open(trade)

    def _check_exits(
        self,
        bar_time: pd.Timestamp,
        high: float,
        low: float,
        close: float,
        sym: str,
    ) -> None:
        remaining = []
        for trade in self.open_trades:
            if trade.symbol != sym:
                remaining.append(trade)
                continue
            closed = False
            if trade.direction == 1:
                if low <= trade.stop_loss:
                    _close_trade(trade, trade.stop_loss, bar_time, "sl")
                    closed = True
                elif high >= trade.take_profit:
                    _close_trade(trade, trade.take_profit, bar_time, "tp")
                    closed = True
            else:
                if high >= trade.stop_loss:
                    _close_trade(trade, trade.stop_loss, bar_time, "sl")
                    closed = True
                elif low <= trade.take_profit:
                    _close_trade(trade, trade.take_profit, bar_time, "tp")
                    closed = True
            if closed:
                self.cash = _apply_pnl(self.cash, trade, self.commission)
                self.closed_trades.append(trade)
                self._log_close(trade)
            else:
                remaining.append(trade)
        self.open_trades = remaining

    def _close_eod_for_symbol(
        self,
        bar_time: pd.Timestamp,
        close: float,
        sym: str,
    ) -> None:
        """Close all open positions in *sym* at *close* (end of trading day)."""
        remaining = []
        for trade in self.open_trades:
            if trade.symbol == sym:
                _close_trade(trade, close, bar_time, "eod")
                self.cash = _apply_pnl(self.cash, trade, self.commission)
                self.closed_trades.append(trade)
                self._log_close(trade)
            else:
                remaining.append(trade)
        self.open_trades = remaining

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_header(self) -> None:
        if not self.verbose:
            return
        print("\n" + "=" * 70)
        print("  PAPER TRADING SESSION  —  Demo Account $100 000")
        print("=" * 70)
        print(f"  Symbols      : {', '.join(self.symbols)}")
        print(f"  Stop-loss    : {self.stop_loss_pct*100:.1f}%")
        print(f"  Take-profit  : {self.take_profit_pct*100:.1f}%")
        print(f"  Max pos size : {self.max_pos_pct*100:.0f}% of equity")
        print(f"  Max positions: {self.max_positions}")
        print("=" * 70 + "\n")

    def _log_open(self, t: Trade) -> None:
        if not self.verbose:
            return
        side = "LONG " if t.direction == 1 else "SHORT"
        print(
            f"  OPEN  {side}  {t.symbol:5s}  {t.entry_time}  "
            f"price=${t.entry_price:>8.2f}  shares={t.shares:>5.0f}  "
            f"SL=${t.stop_loss:.2f}  TP=${t.take_profit:.2f}"
        )

    def _log_close(self, t: Trade) -> None:
        if not self.verbose:
            return
        side = "LONG " if t.direction == 1 else "SHORT"
        sign = "+" if t.pnl >= 0 else ""
        print(
            f"  CLOSE {side}  {t.symbol:5s}  {t.exit_time}  "
            f"price=${t.exit_price:>8.2f}  "
            f"PnL={sign}${t.pnl:>8.2f} ({sign}{t.pnl_pct*100:.2f}%)  "
            f"[{t.exit_reason}]"
        )

    def _log_summary(self) -> None:
        # Summary is always shown regardless of verbose setting
        trades = self.closed_trades
        equity_vals = list(self.equity_history.values())
        final_equity = equity_vals[-1] if equity_vals else self.initial_capital

        winners = [t for t in trades if t.pnl > 0]
        losers = [t for t in trades if t.pnl <= 0]
        total = len(trades)
        win_rate = len(winners) / total * 100 if total else 0.0
        total_return = (final_equity - self.initial_capital) / self.initial_capital * 100

        import numpy as np
        eq_series = pd.Series(equity_vals)
        roll_max = eq_series.cummax()
        drawdowns = (eq_series - roll_max) / roll_max.replace(0, pd.NA)
        max_dd = abs(float(drawdowns.min(skipna=True))) * 100 if not eq_series.empty else 0

        print("\n" + "=" * 70)
        print("  PAPER TRADING SUMMARY")
        print("=" * 70)
        print(f"  Initial capital : ${self.initial_capital:>12,.2f}")
        print(f"  Final equity    : ${final_equity:>12,.2f}")
        print(f"  Total return    : {total_return:>+8.2f}%")
        print(f"  Max drawdown    : {max_dd:>8.2f}%")
        print(f"  Total trades    : {total:>6}")
        print(f"  Win rate        : {win_rate:>8.2f}%")
        if winners:
            avg_win = sum(t.pnl_pct for t in winners) / len(winners) * 100
            print(f"  Avg win         : {avg_win:>+8.2f}%")
        if losers:
            avg_loss = sum(t.pnl_pct for t in losers) / len(losers) * 100
            print(f"  Avg loss        : {avg_loss:>+8.2f}%")
        print("=" * 70 + "\n")

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def equity_curve(self) -> pd.Series:
        return pd.Series(self.equity_history)
