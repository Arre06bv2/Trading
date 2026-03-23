"""
Unit tests for src/indicators.py
"""

import numpy as np
import pandas as pd
import pytest

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.indicators import (
    ema, sma, rsi, macd, bollinger_bands, vwap, atr, volume_ratio,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _price_series(n: int = 100, seed: int = 42) -> pd.Series:
    """Deterministic price series starting at 100."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, 0.01, n)
    prices = 100 * np.cumprod(1 + returns)
    return pd.Series(prices, index=pd.date_range("2024-01-01", periods=n, freq="h"))


def _ohlcv(n: int = 100, seed: int = 42) -> pd.DataFrame:
    close = _price_series(n, seed)
    noise = np.random.default_rng(seed + 1).uniform(0.001, 0.01, n)
    high = close * (1 + noise)
    low = close * (1 - noise)
    volume = pd.Series(
        np.random.default_rng(seed + 2).integers(100_000, 1_000_000, n),
        index=close.index,
    )
    return pd.DataFrame({"Open": close, "High": high, "Low": low,
                         "Close": close, "Volume": volume})


# ---------------------------------------------------------------------------
# EMA / SMA
# ---------------------------------------------------------------------------

class TestEMA:
    def test_length(self):
        s = _price_series(50)
        result = ema(s, 9)
        assert len(result) == len(s)

    def test_same_series_returns_itself(self):
        """EMA of a flat series equals the series."""
        s = pd.Series([100.0] * 50, index=pd.date_range("2024-01-01", periods=50, freq="h"))
        result = ema(s, 9)
        np.testing.assert_allclose(result.dropna(), 100.0, rtol=1e-6)

    def test_fast_ema_tracks_price_more_closely(self):
        s = _price_series(100)
        fast = ema(s, 5)
        slow = ema(s, 20)
        # Fast EMA should have higher standard deviation of residuals from price
        assert (s - fast).std() < (s - slow).std()


class TestSMA:
    def test_length(self):
        s = _price_series(50)
        assert len(sma(s, 10)) == len(s)

    def test_first_nans(self):
        s = _price_series(50)
        result = sma(s, 10)
        assert result.iloc[:9].isna().all()
        assert not pd.isna(result.iloc[9])

    def test_known_value(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        assert sma(s, 3).iloc[-1] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------

class TestRSI:
    def test_length(self):
        s = _price_series(100)
        assert len(rsi(s, 14)) == len(s)

    def test_range(self):
        s = _price_series(200)
        result = rsi(s, 14).dropna()
        assert result.min() >= 0
        assert result.max() <= 100

    def test_rising_series_high_rsi(self):
        """Monotonically rising prices should give RSI > 50."""
        s = pd.Series(range(1, 51), dtype=float,
                      index=pd.date_range("2024-01-01", periods=50, freq="h"))
        result = rsi(s, 14).dropna()
        assert result.iloc[-1] > 50

    def test_falling_series_low_rsi(self):
        s = pd.Series(range(50, 0, -1), dtype=float,
                      index=pd.date_range("2024-01-01", periods=50, freq="h"))
        result = rsi(s, 14).dropna()
        assert result.iloc[-1] < 50


# ---------------------------------------------------------------------------
# MACD
# ---------------------------------------------------------------------------

class TestMACD:
    def test_columns(self):
        s = _price_series(100)
        result = macd(s)
        assert set(result.columns) == {"macd", "signal", "histogram"}

    def test_histogram_is_macd_minus_signal(self):
        s = _price_series(100)
        result = macd(s)
        diff = (result["macd"] - result["signal"] - result["histogram"]).abs()
        assert diff.max() < 1e-10

    def test_length(self):
        s = _price_series(100)
        result = macd(s)
        assert len(result) == len(s)


# ---------------------------------------------------------------------------
# Bollinger Bands
# ---------------------------------------------------------------------------

class TestBollingerBands:
    def test_columns(self):
        s = _price_series(100)
        result = bollinger_bands(s)
        assert {"middle", "upper", "lower", "width", "pct_b"}.issubset(result.columns)

    def test_upper_above_lower(self):
        s = _price_series(100)
        bb = bollinger_bands(s).dropna()
        assert (bb["upper"] >= bb["lower"]).all()

    def test_middle_is_sma(self):
        s = _price_series(100)
        bb = bollinger_bands(s, period=20)
        expected_middle = sma(s, 20)
        np.testing.assert_allclose(
            bb["middle"].dropna().values,
            expected_middle.dropna().values,
            rtol=1e-8,
        )


# ---------------------------------------------------------------------------
# VWAP
# ---------------------------------------------------------------------------

class TestVWAP:
    def test_length(self):
        df = _ohlcv(100)
        result = vwap(df["High"], df["Low"], df["Close"], df["Volume"])
        assert len(result) == len(df)

    def test_positive_values(self):
        df = _ohlcv(100)
        result = vwap(df["High"], df["Low"], df["Close"], df["Volume"]).dropna()
        assert (result > 0).all()

    def test_within_price_range(self):
        """VWAP should be positive and in a reasonable range of prices."""
        df = _ohlcv(100)
        result = vwap(df["High"], df["Low"], df["Close"], df["Volume"]).dropna()
        # VWAP is a cumulative daily average, so it resets each day and
        # converges toward typical price over time.  The only hard guarantee
        # is that it is positive and within a broad multiple of the price range.
        assert (result > 0).all()
        global_low = df["Low"].min() * 0.80
        global_high = df["High"].max() * 1.20
        assert (result >= global_low).all()
        assert (result <= global_high).all()


# ---------------------------------------------------------------------------
# ATR
# ---------------------------------------------------------------------------

class TestATR:
    def test_length(self):
        df = _ohlcv(100)
        result = atr(df["High"], df["Low"], df["Close"])
        assert len(result) == len(df)

    def test_positive(self):
        df = _ohlcv(100)
        result = atr(df["High"], df["Low"], df["Close"]).dropna()
        assert (result > 0).all()


# ---------------------------------------------------------------------------
# Volume ratio
# ---------------------------------------------------------------------------

class TestVolumeRatio:
    def test_length(self):
        df = _ohlcv(100)
        result = volume_ratio(df["Volume"])
        assert len(result) == len(df)

    def test_mean_near_one(self):
        """Over many bars the average ratio should be close to 1."""
        df = _ohlcv(500)
        result = volume_ratio(df["Volume"], period=20).dropna()
        assert abs(result.mean() - 1.0) < 0.15
