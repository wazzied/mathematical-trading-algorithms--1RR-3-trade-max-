# Quant 1:1.5 RR Futures Model (NQ / MNQ)

Hey! This is a math-based trading model I put together for Nasdaq futures (`NQ` / `MNQ`). It runs on a **1:1.5 risk-to-reward** setup (you risk `1R` to try and make `1.5R`) and includes both a Python backtester and TradingView scripts that draw the Entry, Stop Loss, and Take Profit boxes right on your chart.

---

## What's in here

- `python/quant_rr_model.py` — Pure Python script (no pip installs needed) that runs the math and backtests on candle data.
- `pinescript/quant_rr_indicator.pine` — TradingView indicator with stacked TP/SL boxes, a live info box, alerts, and a max of 3 trades per session.
- `pinescript/quant_rr_strategy.pine` — Same thing, except set up as a TradingView Strategy so you can use Strategy Tester.
- `tests/test_quant_rr_model.py` — Unit tests to make sure the math doesn't break or peek at future candles.

---

## How the math basically works

Instead of guessing random support/resistance lines, it uses a few equations:

1. **Volatility-sized SL and TP (`1 : 1.5`)**  
   It measures how crazy the candles are moving using Garman-Klass volatility (which looks at high/low wicks too, not just closes). Bigger candles = wider stops, smaller candles = tighter stops. Take Profit is always `1.5x` the Stop Loss distance.

2. **Predicting direction without looking ahead**  
   It checks mean reversion, momentum, VWAP, and macro trend, then updates weights online over a 6-bar lookahead horizon (`target_horizon = 6`) strictly using past closed bars.

3. **Win probability & Kelly sizing**  
   Using a drift-diffusion hitting probability formula, it estimates the chance $p$ of hitting TP before SL (at `1:1.5` RR, you need above `40%` before fees to break even). If the expected return after trading fees is high enough, it uses **fractional Kelly** (capped at `2%` max risk per trade) to size the trade.

4. **Futures rules built in**  
   - Caps you at **3 trades per session** (NY RTH `09:30–16:00 ET`, Globex, or custom).
   - Skips the messy first 15 minutes at open (`09:30–09:45 ET`) and NY lunch chop (`11:45–13:15 ET`) by default.
   - Lightweight $O(1)$ Pine Script (no heavy loops) so it actually loads on TradingView's free/basic plan.

---

## How to run it

### Python (Python 3.9+, zero extra libraries)

Run the built-in test simulation:
```bash
python3 python/quant_rr_model.py
```

Run the unit tests:
```bash
python3 -m unittest discover -s tests -v
```

Test it on your own CSV file (just needs `open,high,low,close` columns):
```python
import sys
sys.path.insert(0, "python")

from quant_rr_model import ModelConfig, generate_latest_signal, load_ohlc_csv, run_backtest

bars = load_ohlc_csv("your_nq_bars.csv")
cfg = ModelConfig(
    rr_ratio=1.5,
    cost_rt_bps=2.0,
    adaptive_k=True,
    min_edge_r=0.05,
    kelly_fraction=0.25,
)

report, trades, equity_curve = run_backtest(bars, config=cfg, initial_equity=25_000.0)
print(f"Final: ${report.final_equity:,.2f} | Win Rate: {report.win_rate:.2%} | Max DD: {report.max_drawdown_pct:.2f}%")

latest = generate_latest_signal(bars, equity=report.final_equity, config=cfg)
print(latest)
```

### TradingView (`NQ1!` / `MNQ1!`)

1. Copy everything from `pinescript/quant_rr_indicator.pine` (for alerts + chart boxes) or `pinescript/quant_rr_strategy.pine` (for Strategy Tester).
2. Open **Pine Editor** in TradingView, paste it in, hit **Save**, and click **Add to chart**.
3. Open settings to change your account size, session hours, max trades per session (default `3`), or RR ratio (default `1.5`).

---

## Heads up / Disclaimer

Not financial advice! This is just a coding/math project for learning and backtesting. Real markets have slippage, weird news spikes, and fees, so definitely test it thoroughly on historical data before putting real money anywhere near it.
