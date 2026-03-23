"""
run_backtest.py
================
Back-test the day-trading strategy on historical data and print a full
performance summary for each symbol in the configured universe.

Usage
-----
    python run_backtest.py [--symbols AAPL MSFT ...] [--period 6mo] [--interval 1h]

Examples
--------
    python run_backtest.py
    python run_backtest.py --symbols SPY QQQ --period 1y --interval 1h
"""

import argparse
import sys

import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving charts
import matplotlib.pyplot as plt
import pandas as pd

from config import SYMBOLS, BACKTEST_PERIOD, BACKTEST_INTERVAL, INITIAL_CAPITAL
from src.data_fetcher import fetch_ohlcv
from src.strategy import compute_signals
from src.backtest import BacktestEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day-trading back-test")
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS,
                        help="Ticker symbols to back-test")
    parser.add_argument("--period", default=BACKTEST_PERIOD,
                        help="History period, e.g. '6mo', '1y'")
    parser.add_argument("--interval", default=BACKTEST_INTERVAL,
                        help="Candle interval, e.g. '1h', '30m'")
    parser.add_argument("--capital", type=float, default=INITIAL_CAPITAL,
                        help="Starting capital per symbol")
    parser.add_argument("--no-chart", action="store_true",
                        help="Skip saving the equity-curve chart")
    return parser.parse_args()


def run_backtest(
    symbols: list[str],
    period: str,
    interval: str,
    capital: float,
    save_chart: bool = True,
) -> list[dict]:
    """
    Run the back-test for every symbol and return a list of metric dicts.
    Also saves a combined equity-curve chart to ``backtest_results.png``.
    """
    engine = BacktestEngine(initial_capital=capital)
    all_metrics = []

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_title("Equity Curves — Day-Trading Strategy Back-test")
    ax.set_xlabel("Time")
    ax.set_ylabel("Portfolio Value ($)")

    for sym in symbols:
        print(f"\n[{sym}] Downloading data …", flush=True)
        df = fetch_ohlcv(sym, period=period, interval=interval)

        if df.empty:
            print(f"[{sym}] No data returned — skipping.")
            continue

        print(f"[{sym}] {len(df)} bars loaded.  Computing signals …", flush=True)
        signals_df = compute_signals(df)

        signal_count = (signals_df["signal"] != 0).sum()
        print(f"[{sym}] {signal_count} signals generated.  Running back-test …", flush=True)

        results = engine.run(signals_df, symbol=sym)
        print(results.summary())

        metrics = results.metrics()
        if metrics:
            all_metrics.append(metrics)

        if not results.equity_curve.empty:
            norm = results.equity_curve / capital * 100 - 100
            ax.plot(norm.index, norm.values, label=sym, linewidth=1.5)

    # Reference line
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_chart and all_metrics:
        chart_path = "backtest_results.png"
        fig.tight_layout()
        fig.savefig(chart_path, dpi=150)
        print(f"\nEquity-curve chart saved → {chart_path}")

    plt.close(fig)

    # ---- Combined summary table -----------------------------------------
    if all_metrics:
        print("\n" + "=" * 70)
        print("  COMBINED SUMMARY")
        print("=" * 70)
        print(f"  {'Symbol':<8} {'Trades':>7} {'Win %':>7} {'Return %':>10} "
              f"{'Max DD %':>10} {'Prof.F':>8}")
        print("  " + "-" * 58)
        for m in all_metrics:
            print(
                f"  {m['symbol']:<8} "
                f"{m['total_trades']:>7} "
                f"{m['win_rate']*100:>7.1f} "
                f"{m['total_return_pct']*100:>+10.2f} "
                f"{m['max_drawdown_pct']*100:>10.2f} "
                f"{m['profit_factor']:>8.2f}"
            )
        print("=" * 70)

    return all_metrics


if __name__ == "__main__":
    args = parse_args()
    run_backtest(
        symbols=args.symbols,
        period=args.period,
        interval=args.interval,
        capital=args.capital,
        save_chart=not args.no_chart,
    )
