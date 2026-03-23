"""
Unit tests for src/backtest.py
"""

import numpy as np
import pandas as pd
import pytest

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.backtest import (
    BacktestEngine, BacktestResults,
    _close_trade, _apply_pnl, _mark_to_market, _different_day,
    Trade,
)
from src.strategy import compute_signals, LONG, SHORT, HOLD


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ohlcv(n: int = 200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0003, 0.01, n)
    close = 100.0 * np.cumprod(1 + returns)
    noise = rng.uniform(0.002, 0.01, n)
    high = close * (1 + noise)
    low = close * (1 - noise)
    volume = rng.integers(500_000, 5_000_000, n).astype(float)
    index = pd.date_range("2024-01-02 09:30", periods=n, freq="h")
    return pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=index,
    )


def _make_signals(seed: int = 7) -> pd.DataFrame:
    return compute_signals(_make_ohlcv(seed=seed))


# ---------------------------------------------------------------------------
# Trade helpers
# ---------------------------------------------------------------------------

class TestCloseTrade:
    def test_long_profit(self):
        t = Trade("X", 1, pd.Timestamp("2024-01-01"), 100.0, 10, 98.5, 103.0)
        _close_trade(t, 103.0, pd.Timestamp("2024-01-02"), "tp")
        assert t.pnl == pytest.approx(30.0)
        assert t.pnl_pct == pytest.approx(0.03)
        assert t.exit_reason == "tp"

    def test_long_loss(self):
        t = Trade("X", 1, pd.Timestamp("2024-01-01"), 100.0, 10, 98.5, 103.0)
        _close_trade(t, 98.5, pd.Timestamp("2024-01-02"), "sl")
        assert t.pnl == pytest.approx(-15.0)
        assert t.pnl_pct == pytest.approx(-0.015)

    def test_short_profit(self):
        t = Trade("X", -1, pd.Timestamp("2024-01-01"), 100.0, 10, 101.5, 97.0)
        _close_trade(t, 97.0, pd.Timestamp("2024-01-02"), "tp")
        assert t.pnl == pytest.approx(30.0)
        assert t.pnl_pct == pytest.approx(0.03)

    def test_short_loss(self):
        t = Trade("X", -1, pd.Timestamp("2024-01-01"), 100.0, 10, 101.5, 97.0)
        _close_trade(t, 101.5, pd.Timestamp("2024-01-02"), "sl")
        assert t.pnl == pytest.approx(-15.0)


class TestMarkToMarket:
    def test_long_up(self):
        t = Trade("X", 1, pd.Timestamp("2024-01-01"), 100.0, 5, 98.5, 103.0)
        assert _mark_to_market(t, 102.0) == pytest.approx(10.0)

    def test_short_down(self):
        t = Trade("X", -1, pd.Timestamp("2024-01-01"), 100.0, 5, 101.5, 97.0)
        assert _mark_to_market(t, 98.0) == pytest.approx(10.0)


class TestDifferentDay:
    def test_same_day(self):
        assert not _different_day(pd.Timestamp("2024-01-01 09:30"),
                                  pd.Timestamp("2024-01-01 10:30"))

    def test_different_day(self):
        assert _different_day(pd.Timestamp("2024-01-01 15:59"),
                              pd.Timestamp("2024-01-02 09:30"))


# ---------------------------------------------------------------------------
# BacktestEngine
# ---------------------------------------------------------------------------

class TestBacktestEngine:
    def test_returns_results_object(self):
        signals = _make_signals()
        results = BacktestEngine().run(signals, "TEST")
        assert isinstance(results, BacktestResults)

    def test_final_equity_positive(self):
        signals = _make_signals()
        results = BacktestEngine().run(signals, "TEST")
        assert results.final_equity > 0

    def test_initial_capital_preserved_when_no_trades(self):
        """If no signals fire, equity should equal initial capital."""
        signals = _make_signals()
        signals["signal"] = HOLD        # suppress all signals
        results = BacktestEngine().run(signals, "TEST")
        assert results.final_equity == pytest.approx(results.initial_capital)

    def test_no_open_positions_at_end(self):
        signals = _make_signals()
        results = BacktestEngine().run(signals, "TEST")
        open_count = sum(1 for t in results.trades if t.is_open)
        assert open_count == 0

    def test_metrics_returns_dict(self):
        signals = _make_signals()
        results = BacktestEngine().run(signals, "TEST")
        if results.trades:
            m = results.metrics()
            assert "win_rate" in m
            assert "total_pnl" in m
            assert 0.0 <= m["win_rate"] <= 1.0

    def test_equity_curve_same_length_as_bars(self):
        signals = _make_signals()
        results = BacktestEngine().run(signals, "TEST")
        assert len(results.equity_curve) == len(signals)

    def test_custom_capital(self):
        signals = _make_signals()
        capital = 50_000.0
        results = BacktestEngine(initial_capital=capital).run(signals, "TEST")
        assert results.initial_capital == capital

    def test_stop_loss_never_exceeded(self):
        """No trade should lose more than stop_loss_pct (plus 1 tick tolerance)."""
        signals = _make_signals()
        sl_pct = 0.015
        results = BacktestEngine(stop_loss_pct=sl_pct).run(signals, "TEST")
        for t in results.trades:
            assert t.pnl_pct >= -(sl_pct + 0.001), (
                f"Trade exceeded stop-loss: pnl_pct={t.pnl_pct:.4f}"
            )

    def test_take_profit_limit(self):
        """No trade should gain more than take_profit_pct (plus tolerance)."""
        signals = _make_signals()
        tp_pct = 0.03
        results = BacktestEngine(take_profit_pct=tp_pct).run(signals, "TEST")
        for t in results.trades:
            assert t.pnl_pct <= tp_pct + 0.001


# ---------------------------------------------------------------------------
# BacktestResults summary
# ---------------------------------------------------------------------------

class TestBacktestResultsSummary:
    def test_summary_no_trades(self):
        r = BacktestResults("TEST", 100_000, 100_000)
        assert "No closed trades" in r.summary()

    def test_summary_with_trades(self):
        signals = _make_signals()
        results = BacktestEngine().run(signals, "TEST")
        summary = results.summary()
        # Either a full summary or "No closed trades" message should be present
        assert "TEST" in summary
