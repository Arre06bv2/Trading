"""
Data Fetcher
=============
Thin wrapper around *yfinance* that downloads OHLCV data and returns a
clean ``pd.DataFrame`` ready for the strategy / back-tester.

When yfinance is unavailable (no network, or the ticker is invalid) the
module falls back to ``src.synthetic_data.generate_ohlcv`` so that all
scripts continue to work in offline / demo environments.
"""

import pandas as pd
import yfinance as yf

# Deterministic seeds per symbol so results are reproducible
_SYNTHETIC_SEEDS: dict[str, int] = {
    "SPY": 1, "QQQ": 2, "AAPL": 3, "MSFT": 4,
    "NVDA": 5, "TSLA": 6, "AMZN": 7, "META": 8,
}


def fetch_ohlcv(
    symbol: str,
    period: str = "6mo",
    interval: str = "1h",
    allow_synthetic: bool = True,
) -> pd.DataFrame:
    """
    Download historical OHLCV data via yfinance.

    Falls back to synthetic (simulated) data when the download fails so that
    back-test / paper-trading scripts can run in offline environments.

    Parameters
    ----------
    symbol           : Ticker symbol, e.g. ``"AAPL"``
    period           : yfinance period string, e.g. ``"6mo"``, ``"1y"``
    interval         : yfinance interval string.
                       For day-trading back-tests use ``"1h"`` or ``"30m"``.
    allow_synthetic  : When ``True`` (default), return simulated data on
                       download failure.  Set to ``False`` to get an empty
                       DataFrame instead.

    Returns
    -------
    pd.DataFrame
        Columns: Open, High, Low, Close, Volume  with a ``DatetimeIndex``.
    """
    df = _try_yfinance(symbol, period, interval)
    if not df.empty:
        return df

    if allow_synthetic:
        seed = _SYNTHETIC_SEEDS.get(symbol, abs(hash(symbol)) % 10_000)
        print(f"[data_fetcher] Using synthetic data for {symbol} (offline mode).")
        from src.synthetic_data import generate_ohlcv  # local import to avoid circular
        return generate_ohlcv(symbol=symbol, seed=seed)

    return pd.DataFrame()


def _try_yfinance(symbol: str, period: str, interval: str) -> pd.DataFrame:
    """Attempt to fetch from yfinance; return empty DataFrame on any error."""
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval, auto_adjust=True)

        if df is None or df.empty:
            return pd.DataFrame()

        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"]
                if c in df.columns]
        df = df[cols].copy()
        df.index = pd.to_datetime(df.index)
        df = df.dropna(subset=["Close"])
        df = df[df["Volume"] > 0]
        return df

    except Exception as exc:
        print(f"[data_fetcher] Warning: could not fetch {symbol}: {exc}")
        return pd.DataFrame()

