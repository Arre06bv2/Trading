"""
Day Trading Algorithm – Configuration
======================================
Central place for all tuneable parameters.
"""

# ---------------------------------------------------------------------------
# Universe of stocks/ETFs to trade
# ---------------------------------------------------------------------------
SYMBOLS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA"]

# ---------------------------------------------------------------------------
# Strategy parameters
# ---------------------------------------------------------------------------
EMA_FAST = 9          # fast EMA period
EMA_SLOW = 21         # slow EMA period
RSI_PERIOD = 14       # RSI look-back
RSI_OVERSOLD = 35     # RSI level considered oversold (buy dip)
RSI_OVERBOUGHT = 65   # RSI level considered overbought (sell rally)
MACD_FAST = 12        # MACD fast EMA
MACD_SLOW = 26        # MACD slow EMA
MACD_SIGNAL = 9       # MACD signal EMA
BB_PERIOD = 20        # Bollinger Band period
BB_STD = 2.0          # Bollinger Band standard deviation multiplier
VOLUME_MULTIPLIER = 1.2   # volume must be > this × rolling average to confirm

# ---------------------------------------------------------------------------
# Risk management
# ---------------------------------------------------------------------------
STOP_LOSS_PCT = 0.015       # 1.5% stop-loss from entry
TAKE_PROFIT_PCT = 0.03      # 3.0% take-profit from entry (2:1 R:R)
MAX_POSITION_PCT = 0.10     # max 10% of portfolio in a single position
MAX_OPEN_POSITIONS = 3      # max concurrent open positions
COMMISSION_PER_SHARE = 0.005  # $0.005 per share (typical broker fee)

# ---------------------------------------------------------------------------
# Paper-trading demo account
# ---------------------------------------------------------------------------
INITIAL_CAPITAL = 100_000.0   # $100 000 demo account

# ---------------------------------------------------------------------------
# Back-test data settings
# ---------------------------------------------------------------------------
BACKTEST_INTERVAL = "1h"      # candlestick interval
BACKTEST_PERIOD = "6mo"       # how far back to pull data
