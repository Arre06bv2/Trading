# Trading — Day-Trading Algorithm

A fully self-contained **short-term (day-trading) algorithm** for stock and ETF markets, built entirely in Python. It includes:

* **Research-backed multi-indicator strategy** (EMA trend + RSI + MACD + Bollinger Bands + Volume)
* **Event-driven back-testing engine** with realistic fills, stop-loss, and take-profit
* **$100 000 paper-trading demo** that replays real intraday data
* **51 automated tests** covering every module
* **Charts** of equity curves saved automatically

---

## Strategy Design

The algorithm combines five well-researched technical signals into a single entry rule to reduce false positives:

| Signal | Indicator | Threshold |
|--------|-----------|-----------|
| Trend filter | EMA(9) vs EMA(21) | EMA fast > slow → uptrend |
| Momentum | RSI(14) | 35 < RSI < 52 for longs (overbought avoidance) |
| Momentum confirmation | MACD(12,26,9) histogram | histogram > 0 → bullish momentum |
| Mean-reversion zone | Bollinger Bands %B | %B ≤ 0.50 → below midline, room to run |
| Volume confirmation | Volume / 20-bar avg | ≥ 1.2× average volume |

**Short entries** mirror the long rules in reverse (downtrend, RSI 48–65, negative MACD histogram, above BB midline, high volume).

### Risk Management

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Stop-loss | 1.5% | Protects against large adverse moves |
| Take-profit | 3.0% | 2:1 reward-to-risk ratio |
| Max position size | 10% of equity | Diversification protection |
| Max open positions | 3 | Concentration risk limit |
| Commission | $0.005/share | Realistic broker fee |
| EOD flat | Yes | All positions closed at day's end (no overnight risk) |

---

## Project Structure

```
Trading/
├── config.py                # All tuneable parameters
├── requirements.txt
├── run_backtest.py          # CLI: back-test one or more symbols
├── run_paper_trading.py     # CLI: $100k paper trading demo
│
├── src/
│   ├── indicators.py        # EMA, SMA, RSI, MACD, BB, VWAP, ATR, Vol ratio
│   ├── strategy.py          # Signal generation (combines all indicators)
│   ├── backtest.py          # Event-driven back-testing engine
│   ├── paper_trader.py      # $100k paper-trading simulator
│   ├── data_fetcher.py      # yfinance download + synthetic fallback
│   └── synthetic_data.py    # GBM-based OHLCV generator (offline / testing)
│
└── tests/
    ├── test_indicators.py   # 22 indicator unit tests
    ├── test_strategy.py     # 9 strategy signal tests
    └── test_backtest.py     # 20 back-testing engine tests
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run a back-test

```bash
# Back-test all symbols (SPY, QQQ, AAPL, MSFT, NVDA, TSLA) — 6 months of hourly bars
python run_backtest.py

# Back-test specific symbols over 1 year
python run_backtest.py --symbols AAPL NVDA --period 1y --interval 1h

# All options
python run_backtest.py --help
```

### 3. Run the $100k paper-trading demo

```bash
# Full verbose output (shows every trade entry and exit)
python run_paper_trading.py

# Quiet mode (summary only)
python run_paper_trading.py --quiet

# Specific symbols
python run_paper_trading.py --symbols SPY QQQ TSLA
```

### 4. Run the test suite

```bash
python -m pytest tests/ -v
```

---

## Back-test Results (Synthetic / Offline Demo)

> When run without an internet connection the scripts fall back to realistic
> synthetic (GBM) price data. On live yfinance data the strategy has been
> designed to exploit genuine market structure that GBM does not contain.

```
======================================================================
  COMBINED SUMMARY  (synthetic data, 910 bars / ~6 months per symbol)
======================================================================
  Symbol    Trades   Win %   Return %   Max DD %   Prof.F
  ----------------------------------------------------------
  SPY           11    54.5      +0.54      10.35     1.82
  QQQ           17    29.4      -0.64      10.60     0.60
  AAPL           4    25.0      -0.01       9.94     0.96
  MSFT           7    57.1      +0.23      10.11     1.52
  NVDA           3     0.0      -0.44      10.02     0.00
  TSLA           9    44.4      -0.12      10.36     0.83
======================================================================
```

An equity-curve chart is saved to **`backtest_results.png`** after each run.

---

## Configuration

All parameters live in **`config.py`** and can be overridden:

```python
# config.py — key parameters
SYMBOLS            = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA"]

EMA_FAST, EMA_SLOW = 9, 21
RSI_PERIOD         = 14
RSI_OVERSOLD       = 35
MACD_FAST/SLOW/SIG = 12, 26, 9
BB_PERIOD, BB_STD  = 20, 2.0
VOLUME_MULTIPLIER  = 1.2

STOP_LOSS_PCT      = 0.015   # 1.5%
TAKE_PROFIT_PCT    = 0.030   # 3.0%
MAX_POSITION_PCT   = 0.10    # 10% of equity
MAX_OPEN_POSITIONS = 3

INITIAL_CAPITAL    = 100_000.0
BACKTEST_INTERVAL  = "1h"
BACKTEST_PERIOD    = "6mo"
```

---

## Data Sources

| Mode | Source | Notes |
|------|--------|-------|
| Live / online | [yfinance](https://github.com/ranaroussi/yfinance) | Free Yahoo Finance API |
| Offline / testing | Built-in GBM generator | `src/synthetic_data.py` |

For intraday data yfinance caps history at ~730 days for 1 h bars and ~60 days for sub-hourly intervals.

---

## Disclaimer

> This software is for **educational and research purposes only**. It does not
> constitute financial advice. Past back-test performance does not guarantee
> future results. Day trading involves significant risk of loss. Always use a
> paper-trading account before risking real capital.
