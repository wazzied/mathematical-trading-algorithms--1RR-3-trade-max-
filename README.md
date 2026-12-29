# Quant 1:R Drift-Diffusion Futures Model (1:1.5 RR)

A causal, quantitative trading model for index futures (such as `NQ` / `MNQ`) built around **First-Passage Time (Drift-Diffusion)** barrier probability, **Garman-Klass OHLC volatility**, **causal multi-bar Ridge regression**, and **cost-adjusted fractional Kelly position sizing**.

Includes:
- **Zero-dependency Python research & walk-forward backtest engine** (`python/quant_rr_model.py`)
- **TradingView Pine Script v5 Indicator** (`pinescript/quant_rr_indicator.pine`) — $O(1)$ per bar, stacked Position-Tool TP/SL boxes, 3-trades-per-session futures cap, dashboard, and dynamic Entry/TP/SL alerts
- **TradingView Pine Script v5 Strategy** (`pinescript/quant_rr_strategy.pine`) — Strategy Tester backtest with symmetric/asymmetric tick-aligned `strategy.exit` orders

---

## Mathematical Overview

### 1. Volatility-Scaled Barriers (`1 : R`, default `1 : 1.5`)
Conditional bar variance blends **Garman-Klass OHLC range variance** (`gk_weight = 0.75`) with close-to-close squared log returns (`0.25`) inside an EWMA filter:

$$\sigma_{\text{GK}, t}^2 = \frac{1}{2}\left(\ln\frac{H_t}{L_t}\right)^2 - (2\ln 2 - 1)\left(\ln\frac{C_t}{O_t}\right)^2$$

Stop-loss and take-profit distances scale with volatility $\hat{\sigma}_t$:

$$\Delta_{\text{SL}, t} = k \hat{\sigma}_t P_t, \qquad \Delta_{\text{TP}, t} = R \cdot \Delta_{\text{SL}, t} \quad (R = 1.5)$$

### 2. First-Passage Win Probability & Net Expectancy
For local drift-diffusion dynamics $dX_t = \mu_t\,dt + \sigma_t\,dW_t$ with barriers at $-\delta_t$ and $+R\delta_t$, the exact probability of hitting TP before SL is:

$$p_t = \frac{1 - e^{-\theta}}{1 - e^{-(1 + R)\theta}}, \qquad \theta = 2 k \, |\widehat{\text{SR}}_t|$$

with zero-drift limit $p_0 = \frac{1}{1 + R}$ (`40.0%` at $R = 1.5$, `50.0%` at $R = 1.0$).

Accounting for round-trip friction in $R$-units $c_R = \frac{c_{\text{rt}}}{k \hat{\sigma}_t}$:

$$E[R_{\text{net}, t}] = p_t(1 + R) - 1 - c_R$$

### 3. Cost-Adjusted Fractional Kelly Sizing
With net win payoff $W = R - c_R$ and loss payoff $L = 1 + c_R$, the exact log-utility Kelly fraction is:

$$f^*_t = \frac{p_t W - (1 - p_t) L}{W L} = \frac{E[R_{\text{net}, t}]}{(R - c_R)(1 + c_R)}$$

Applied equity risk is capped via fractional Kelly ($\gamma = 0.25$) and a hard per-trade risk ceiling ($f_{\max} = 2\%$).

---

## Repository Structure

```text
quant-rr-futures/
├── python/
│   └── quant_rr_model.py        # Pure-Python causal engine, CSV loader & walk-forward backtester
├── pinescript/
│   ├── quant_rr_indicator.pine  # TradingView v5 indicator (O(1), boxes, dashboard, alerts)
│   └── quant_rr_strategy.pine   # TradingView v5 Strategy Tester script
├── tests/
│   └── test_quant_rr_model.py   # Unit tests (math identities, causality, RR geometry)
├── .github/workflows/ci.yml     # GitHub Actions CI
├── pyproject.toml
├── .gitignore
└── LICENSE
```

---

## Quick Start

### Python Research & Backtesting (Python 3.9+, zero dependencies)

Run the built-in synthetic regime-switching validation:
```bash
python3 python/quant_rr_model.py
```

Run the unit test suite:
```bash
python3 -m unittest discover -s tests -v
```

Backtest on your own OHLC CSV (`open,high,low,close` columns):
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
print(f"Final Equity: ${report.final_equity:,.2f} | Win Rate: {report.win_rate:.2%} | Max DD: {report.max_drawdown_pct:.2f}%")

latest = generate_latest_signal(bars, equity=report.final_equity, config=cfg)
print(latest)
```

### TradingView (`NQ1!` / `MNQ1!`)

1. Open [pinescript/quant_rr_indicator.pine](pinescript/quant_rr_indicator.pine) (for chart visuals + alerts) or [pinescript/quant_rr_strategy.pine](pinescript/quant_rr_strategy.pine) (for **Strategy Tester** backtests).
2. Paste into TradingView's **Pine Editor**, click **Save**, and click **Add to chart**.
3. Configure **Futures Session** (`NY RTH 09:30-16:00 ET` or `CME Globex`), **Max Trades Per Session** (default `3`), **Reward-to-Risk Ratio** (default `1.5`), and **Account Equity ($)**.

> **Pine Script Features:**
> - $O(1)$ per-bar execution (no loops, no `request.security`, compatible with TradingView Free/Essential plans)
> - Stacked Position-Tool TP/SL shaded boxes with exact tick rounding (`syminfo.mintick`)
> - Optional First-15m Open skip (`09:30–09:45 ET`), NY Lunch blackout (`11:45–13:15 ET`), and Macro Trend alignment

---

## Disclaimer

This software is provided for educational and quantitative research purposes only and does not constitute financial or investment advice. Past or simulated performance does not guarantee future results. Always validate on out-of-sample data with realistic fees and slippage before trading live capital.
