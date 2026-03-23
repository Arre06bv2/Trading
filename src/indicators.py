"""
Technical Indicators
=====================
Pure-pandas / pure-numpy implementations of the indicators used by the
strategy.  Every function accepts a ``pd.Series`` or ``pd.DataFrame``
and returns a ``pd.Series`` (or ``pd.DataFrame`` where noted).

All calculations are vectorised — no Python-level loops — so they run
efficiently even on large intraday datasets.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Exponential Moving Average
# ---------------------------------------------------------------------------

def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


# ---------------------------------------------------------------------------
# Simple Moving Average
# ---------------------------------------------------------------------------

def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(window=period).mean()


# ---------------------------------------------------------------------------
# Relative Strength Index
# ---------------------------------------------------------------------------

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    RSI using Wilder's smoothing (equivalent to EMA with alpha = 1/period).

    Returns values in [0, 100].
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()

    # Avoid division by zero: when avg_loss == 0, RSI is defined as 100
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_values = 100 - (100 / (1 + rs))
    # Fill positions where avg_loss was zero (all gains, no losses → RSI = 100)
    rsi_values = rsi_values.where(avg_loss != 0, other=100.0)
    return rsi_values


# ---------------------------------------------------------------------------
# MACD
# ---------------------------------------------------------------------------

def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """
    MACD indicator.

    Returns a DataFrame with columns:
      - ``macd``     : MACD line  (fast EMA − slow EMA)
      - ``signal``   : Signal line (EMA of MACD)
      - ``histogram``: MACD − Signal
    """
    fast_ema = ema(series, fast)
    slow_ema = ema(series, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "histogram": histogram},
        index=series.index,
    )


# ---------------------------------------------------------------------------
# Bollinger Bands
# ---------------------------------------------------------------------------

def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """
    Bollinger Bands.

    Returns a DataFrame with columns:
      - ``middle``: SMA(period)
      - ``upper`` : middle + num_std × σ
      - ``lower`` : middle − num_std × σ
      - ``width`` : (upper − lower) / middle  (relative bandwidth)
      - ``pct_b`` : (close − lower) / (upper − lower)
    """
    middle = sma(series, period)
    std = series.rolling(window=period).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    width = (upper - lower) / middle
    pct_b = (series - lower) / (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {"middle": middle, "upper": upper, "lower": lower,
         "width": width, "pct_b": pct_b},
        index=series.index,
    )


# ---------------------------------------------------------------------------
# VWAP  (Volume-Weighted Average Price)
# ---------------------------------------------------------------------------

def vwap(high: pd.Series, low: pd.Series, close: pd.Series,
         volume: pd.Series) -> pd.Series:
    """
    Intraday VWAP — resets each calendar day.

    Typical price = (High + Low + Close) / 3
    """
    typical = (high + low + close) / 3
    tp_vol = typical * volume

    # Group by date so VWAP resets every day
    dates = typical.index.normalize()  # works for DatetimeIndex
    cumulative_tp_vol = tp_vol.groupby(dates).cumsum()
    cumulative_vol = volume.groupby(dates).cumsum()

    return cumulative_tp_vol / cumulative_vol.replace(0, np.nan)


# ---------------------------------------------------------------------------
# Average True Range  (for position sizing / volatility filter)
# ---------------------------------------------------------------------------

def atr(high: pd.Series, low: pd.Series, close: pd.Series,
        period: int = 14) -> pd.Series:
    """Average True Range."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


# ---------------------------------------------------------------------------
# Rolling volume average  (for volume confirmation)
# ---------------------------------------------------------------------------

def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Return volume / rolling_mean(volume, period)."""
    avg = volume.rolling(window=period).mean()
    return volume / avg.replace(0, np.nan)
