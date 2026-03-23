"""
run_paper_trading.py
=====================
Run a paper-trading session with a $100 000 demo account.

The session uses the most-recent 60 days of 1-hour intraday bars
(the maximum yfinance provides for the 1h interval) and replays them
bar-by-bar, printing every trade entry, exit, and a final summary.

Usage
-----
    python run_paper_trading.py [--symbols AAPL MSFT ...] [--quiet]

Examples
--------
    python run_paper_trading.py
    python run_paper_trading.py --symbols SPY QQQ NVDA --quiet
"""

import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import SYMBOLS, INITIAL_CAPITAL
from src.data_fetcher import fetch_ohlcv
from src.strategy import compute_signals
from src.paper_trader import PaperTrader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paper-trading demo ($100k)")
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS,
                        help="Ticker symbols to trade")
    parser.add_argument("--capital", type=float, default=INITIAL_CAPITAL,
                        help="Starting capital  (default: $100 000)")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress bar-by-bar output (show summary only)")
    parser.add_argument("--no-chart", action="store_true",
                        help="Skip saving the equity-curve chart")
    return parser.parse_args()


def run_paper_trading(
    symbols: list[str],
    capital: float = INITIAL_CAPITAL,
    verbose: bool = True,
    save_chart: bool = True,
) -> PaperTrader:
    """
    Run a paper-trading session and return the ``PaperTrader`` instance
    (which holds the full trade history and equity curve).
    """
    trader = PaperTrader(
        symbols=symbols,
        initial_capital=capital,
        verbose=verbose,
    )

    signals_by_symbol: dict = {}
    for sym in symbols:
        print(f"[{sym}] Downloading 60-day 1-hour bars …", flush=True)
        # 60d is the furthest back yfinance serves for 1h intraday data
        df = fetch_ohlcv(sym, period="60d", interval="1h")

        if df.empty:
            print(f"[{sym}] No data — skipping.")
            continue

        print(f"[{sym}] {len(df)} bars.  Computing signals …", flush=True)
        signals_df = compute_signals(df)
        sig_count = (signals_df["signal"] != 0).sum()
        print(f"[{sym}] {sig_count} entry signals generated.", flush=True)
        signals_by_symbol[sym] = signals_df

    if not signals_by_symbol:
        print("No data available for any symbol.")
        return trader

    trader.run(signals_by_symbol)

    # ---- Equity curve chart ----------------------------------------------
    if save_chart and not trader.equity_curve.empty:
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.set_title("Paper-Trading Equity Curve  ($100 000 Demo Account)")
        ax.set_xlabel("Time")
        ax.set_ylabel("Portfolio Value ($)")
        ax.plot(trader.equity_curve.index, trader.equity_curve.values,
                color="steelblue", linewidth=1.5, label="Portfolio")
        ax.axhline(capital, color="gray", linestyle="--", linewidth=0.9,
                   label=f"Starting capital ${capital:,.0f}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        chart_path = "paper_trading_equity.png"
        fig.savefig(chart_path, dpi=150)
        plt.close(fig)
        print(f"Equity-curve chart saved → {chart_path}")

    return trader


if __name__ == "__main__":
    args = parse_args()
    run_paper_trading(
        symbols=args.symbols,
        capital=args.capital,
        verbose=not args.quiet,
        save_chart=not args.no_chart,
    )
