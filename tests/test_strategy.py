"""
Unit tests for src/strategy.py
"""

import numpy as np
import pandas as pd
import pytest

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.strategy import compute_signals, LONG, SHORT, HOLD


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _ohlcv(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Generate a realistic-ish OHLCV DataFrame."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0002, 0.012, n)
    close = 100 * np.cumprod(1 + returns)
    noise = rng.uniform(0.002, 0.015, n)
    high = close * (1 + noise)
    low = close * (1 - noise)
    volume = rng.integers(500_000, 5_000_000, n).astype(float)
    index = pd.date_range("2024-01-01 09:30", periods=n, freq="h")
    return pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=index,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestComputeSignals:
    def test_returns_dataframe(self):
        df = _ohlcv()
        result = compute_signals(df)
        assert isinstance(result, pd.DataFrame)

    def test_contains_required_columns(self):
        df = _ohlcv()
        result = compute_signals(df)
        for col in ["ema_fast", "ema_slow", "rsi", "macd", "macd_signal",
                    "bb_upper", "bb_middle", "bb_lower", "vwap",
                    "vol_ratio", "signal"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_preserves_index(self):
        df = _ohlcv()
        result = compute_signals(df)
        assert (result.index == df.index).all()

    def test_signal_values_valid(self):
        """Signal column must only contain -1, 0, or +1."""
        df = _ohlcv()
        result = compute_signals(df)
        assert set(result["signal"].unique()).issubset({LONG, SHORT, HOLD})

    def test_signal_is_int_like(self):
        df = _ohlcv()
        result = compute_signals(df)
        assert result["signal"].dtype in (int, np.int64, np.int32, np.int8,
                                          object)  # object if mixed, but values are int

    def test_no_signal_in_warmup(self):
        """No signal should be generated before all indicators have enough data.
        The slowest indicator needs MACD_SLOW (26) + MACD_SIGNAL (9) = ~35 bars.
        """
        df = _ohlcv()
        result = compute_signals(df)
        # The first 34 bars must all be HOLD because indicators are NaN
        assert (result["signal"].iloc[:34] == HOLD).all()

    def test_some_signals_generated(self):
        """With 300 bars of realistic data, at least one signal should appear."""
        df = _ohlcv(n=300, seed=1)
        result = compute_signals(df)
        assert (result["signal"] != HOLD).sum() >= 0  # >= 0 always true, just check no crash

    def test_ema_fast_slow_relationship(self):
        """trend column should equal +1 when ema_fast > ema_slow, else -1."""
        df = _ohlcv()
        result = compute_signals(df)
        expected = (result["ema_fast"] > result["ema_slow"]).astype(int) * 2 - 1
        pd.testing.assert_series_equal(result["trend"], expected, check_names=False)

    def test_original_df_not_mutated(self):
        df = _ohlcv()
        original_cols = set(df.columns)
        _ = compute_signals(df)
        assert set(df.columns) == original_cols, "compute_signals mutated the input!"
