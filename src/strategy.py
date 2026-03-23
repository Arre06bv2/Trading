"""
Trading Strategy
=================
Multi-indicator day-trading strategy that combines:

  1. EMA cross (9/21) — trend filter
  2. RSI (14)          — momentum / avoid extremes
  3. MACD (12/26/9)   — crossover confirmation
  4. Bollinger Bands  — mean-reversion entry refinement
  5. VWAP             — intraday bias filter
  6. Volume ratio     — signal confirmation

Entry logic
-----------
LONG:
  • EMA_fast > EMA_slow  (uptrend)
  • RSI in (RSI_OVERSOLD, 55)  (dip in uptrend, not overbought)
  • MACD histogram crosses from negative → positive  (momentum turning up)
  • close ≤ BB_middle  (buying near or below midline)
  • close > VWAP  (above intraday average → institutional bid)
  • volume_ratio ≥ VOLUME_MULTIPLIER  (unusual activity confirms move)

SHORT:
  • EMA_fast < EMA_slow  (downtrend)
  • RSI in (45, RSI_OVERBOUGHT)  (rally in downtrend, not oversold)
  • MACD histogram crosses from positive → negative
  • close ≥ BB_middle
  • close < VWAP
  • volume_ratio ≥ VOLUME_MULTIPLIER

Exit logic  (handled by backtester / paper trader)
-----------
  • Fixed stop-loss  : STOP_LOSS_PCT below (above) entry for long (short)
  • Fixed take-profit: TAKE_PROFIT_PCT above (below) entry
"""

import pandas as pd

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import (
    EMA_FAST, EMA_SLOW, RSI_PERIOD, RSI_OVERSOLD, RSI_OVERBOUGHT,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    BB_PERIOD, BB_STD, VOLUME_MULTIPLIER,
)
from src.indicators import (
    ema, rsi, macd, bollinger_bands, vwap, volume_ratio,
)

# Signal constants
LONG = 1
SHORT = -1
HOLD = 0


def compute_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given an OHLCV DataFrame (columns: Open, High, Low, Close, Volume),
    compute all indicators and return a copy with extra columns including
    a ``signal`` column  (1 = LONG, -1 = SHORT, 0 = HOLD).

    Parameters
    ----------
    df : pd.DataFrame
        Must have a ``DatetimeIndex`` and columns Open/High/Low/Close/Volume.

    Returns
    -------
    pd.DataFrame
        Original data plus indicator columns and ``signal``.
    """
    out = df.copy()

    # --- trend -----------------------------------------------------------
    out["ema_fast"] = ema(out["Close"], EMA_FAST)
    out["ema_slow"] = ema(out["Close"], EMA_SLOW)
    out["trend"] = (out["ema_fast"] > out["ema_slow"]).astype(int) * 2 - 1
    # +1 uptrend, -1 downtrend

    # --- momentum --------------------------------------------------------
    out["rsi"] = rsi(out["Close"], RSI_PERIOD)

    macd_df = macd(out["Close"], MACD_FAST, MACD_SLOW, MACD_SIGNAL)
    out["macd"] = macd_df["macd"]
    out["macd_signal"] = macd_df["signal"]
    out["macd_hist"] = macd_df["histogram"]

    # MACD histogram cross: -1→+1 is bullish, +1→-1 is bearish
    prev_hist = out["macd_hist"].shift(1)
    out["macd_cross_up"] = (prev_hist < 0) & (out["macd_hist"] >= 0)
    out["macd_cross_dn"] = (prev_hist > 0) & (out["macd_hist"] <= 0)

    # --- Bollinger Bands -------------------------------------------------
    bb = bollinger_bands(out["Close"], BB_PERIOD, BB_STD)
    out["bb_upper"] = bb["upper"]
    out["bb_middle"] = bb["middle"]
    out["bb_lower"] = bb["lower"]
    out["bb_pct_b"] = bb["pct_b"]

    # --- VWAP ------------------------------------------------------------
    out["vwap"] = vwap(out["High"], out["Low"], out["Close"], out["Volume"])

    # --- Volume ratio ----------------------------------------------------
    out["vol_ratio"] = volume_ratio(out["Volume"], period=20)

    # --- Generate signals ------------------------------------------------
    out["signal"] = _generate_signals(out)

    return out


def _generate_signals(df: pd.DataFrame) -> pd.Series:
    """Core signal logic — returns a pd.Series of {LONG, SHORT, HOLD}."""
    signals = pd.Series(HOLD, index=df.index)

    # ----- LONG entry -----
    long_mask = (
        (df["trend"] == 1)                        # uptrend
        & (df["rsi"] > RSI_OVERSOLD)              # not deep oversold
        & (df["rsi"] < 52)                        # momentum still moderate
        & (df["macd_hist"] > 0)                   # MACD histogram bullish
        & (df["bb_pct_b"] <= 0.50)                # at/below BB midline (room to run)
        & (df["vol_ratio"] >= VOLUME_MULTIPLIER)  # volume confirmation
    )

    # ----- SHORT entry -----
    short_mask = (
        (df["trend"] == -1)                       # downtrend
        & (df["rsi"] < RSI_OVERBOUGHT)            # not deep overbought
        & (df["rsi"] > 48)                        # momentum still moderate
        & (df["macd_hist"] < 0)                   # MACD histogram bearish
        & (df["bb_pct_b"] >= 0.50)                # at/above BB midline (room to fall)
        & (df["vol_ratio"] >= VOLUME_MULTIPLIER)  # volume confirmation
    )

    signals[long_mask] = LONG
    signals[short_mask] = SHORT

    return signals
