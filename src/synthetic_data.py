"""
Synthetic OHLCV Generator
==========================
Generates realistic synthetic stock price data using Geometric Brownian
Motion (GBM).  Used as a fallback when the network is unavailable, and
for deterministic testing / demonstration.

The output is an OHLCV ``pd.DataFrame`` in the same format as
``data_fetcher.fetch_ohlcv``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_ohlcv(
    symbol: str = "SYNTH",
    start_price: float = 200.0,
    n_days: int = 130,          # ~6 months of trading days
    hours_per_day: int = 7,     # 9:30–16:30 (7 one-hour bars per trading day)
    mu: float = 0.0003,         # hourly drift  (≈ +7.5 % annual)
    sigma: float = 0.010,       # hourly volatility
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Return a realistic-looking OHLCV DataFrame.

    Parameters
    ----------
    symbol      : Ticker label (used only in ``__repr__``; not stored).
    start_price : Opening price of the first bar.
    n_days      : Number of simulated trading days.
    hours_per_day : Intraday bars per day.
    mu          : Per-bar GBM drift.
    sigma       : Per-bar GBM volatility.
    seed        : Optional RNG seed for reproducibility.

    Returns
    -------
    pd.DataFrame with columns Open, High, Low, Close, Volume and a
    DatetimeIndex covering market hours (09:30–16:30 Mon–Fri).
    """
    rng = np.random.default_rng(seed)
    n = n_days * hours_per_day

    # ---- Simulate close prices via GBM ----------------------------------
    shocks = rng.normal(mu - 0.5 * sigma ** 2, sigma, n)
    log_prices = np.log(start_price) + np.cumsum(shocks)
    closes = np.exp(log_prices)

    # ---- Derive OHLV from close ------------------------------------------
    noise = rng.uniform(0.002, 0.018, n)           # intra-bar range
    opens = closes * (1 + rng.uniform(-0.005, 0.005, n))
    highs = np.maximum(opens, closes) * (1 + noise / 2)
    lows = np.minimum(opens, closes) * (1 - noise / 2)

    # ---- Volume: correlated with absolute price moves (realistic) --------
    abs_returns = np.abs(shocks)
    # Scale volume up when price moves more — the correlation real markets show
    vol_multiplier = 1.0 + 3.0 * (abs_returns / sigma)  # bigger move → more vol
    base_vol = 2_000_000
    vol_noise = rng.lognormal(0, 0.3, n)
    spikes = np.where(rng.random(n) < 0.08, rng.uniform(2, 6, n), 1.0)
    volumes = (base_vol * vol_multiplier * vol_noise * spikes).astype(int)

    # ---- Build DatetimeIndex with realistic market hours ----------------
    index = _market_hours_index(n_days, hours_per_day)

    df = pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": volumes.astype(float),
        },
        index=index[:n],
    )
    return df


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _market_hours_index(n_days: int, hours_per_day: int) -> pd.DatetimeIndex:
    """Generate a DatetimeIndex that skips weekends and uses market hours."""
    stamps = []
    day = pd.Timestamp("2024-01-02 09:30:00")  # first trading day of 2024
    count = 0
    while count < n_days:
        if day.weekday() < 5:  # Mon–Fri
            for h in range(hours_per_day):
                stamps.append(day + pd.Timedelta(hours=h))
            count += 1
        day += pd.Timedelta(days=1)
    return pd.DatetimeIndex(stamps)
