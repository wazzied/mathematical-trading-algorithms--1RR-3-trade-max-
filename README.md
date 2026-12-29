# mathematical-trading-algorithms--1RR-3-trade-max-
A causal, quantitative trading model for index futures (such as NQ / MNQ) built around First-Passage Time (Drift-Diffusion) barrier probability, Garman-Klass OHLC volatility, causal multi-bar Ridge regression, and cost-adjusted fractional Kelly position sizing.

Includes:

Zero-dependency Python research & walk-forward backtest engine (python/quant_rr_model.py)
TradingView Pine Script v5 Indicator (pinescript/quant_rr_indicator.pine) — 
𝑂
(
1
)
O(1) per bar, stacked Position-Tool TP/SL boxes, 3-trades-per-session futures cap, dashboard, and dynamic Entry/TP/SL alerts
TradingView Pine Script v5 Strategy (pinescript/quant_rr_strategy.pine) — Strategy Tester backtest with symmetric/asymmetric tick-aligned strategy.exit orders
Mathematical Overview
1. Volatility-Scaled Barriers (1 : R, default 1 : 1.5)

Conditional bar variance blends Garman-Klass OHLC range variance (gk_weight = 0.75) with close-to-close squared log returns (0.25) inside an EWMA filter:

𝜎
GK
,
𝑡
2
=
1
2
(
ln
⁡
𝐻
𝑡
𝐿
𝑡
)
2
−
(
2
ln
⁡
2
−
1
)
(
ln
⁡
𝐶
𝑡
𝑂
𝑡
)
2
σ
GK,t
2
	​

=
2
1
	​

(ln
L
t
	​

H
t
	​

	​

)
2
−(2ln2−1)(ln
O
t
	​

C
t
	​

	​

)
2

Stop-loss and take-profit distances scale with volatility 
𝜎
^
𝑡
σ
^
t
	​

:

Δ
SL
,
𝑡
=
𝑘
𝜎
^
𝑡
𝑃
𝑡
,
Δ
TP
,
𝑡
=
𝑅
⋅
Δ
SL
,
𝑡
(
𝑅
=
1.5
)
Δ
SL,t
	​

=k
σ
^
t
	​

P
t
	​

,Δ
TP,t
	​

=R⋅Δ
SL,t
	​

(R=1.5)
2. First-Passage Win Probability & Net Expectancy

For local drift-diffusion dynamics 
𝑑
𝑋
𝑡
=
𝜇
𝑡
𝑑
𝑡
+
𝜎
𝑡
𝑑
𝑊
𝑡
dX
t
	​

=μ
t
	​

dt+σ
t
	​

dW
t
	​

 with barriers at 
−
𝛿
𝑡
−δ
t
	​

 and 
+
𝑅
𝛿
𝑡
+Rδ
t
	​

, the exact probability of hitting TP before SL is:

𝑝
𝑡
=
1
−
𝑒
−
𝜃
1
−
𝑒
−
(
1
+
𝑅
)
𝜃
,
𝜃
=
2
𝑘
∣
SR
^
𝑡
∣
p
t
	​

=
1−e
−(1+R)θ
1−e
−θ
	​

,θ=2k∣
SR
t
	​

∣

with zero-drift limit 
𝑝
0
=
1
1
+
𝑅
p
0
	​

=
1+R
1
	​

 (40.0% at 
𝑅
=
1.5
R=1.5, 50.0% at 
𝑅
=
1.0
R=1.0).

Accounting for round-trip friction in 
𝑅
R-units 
𝑐
𝑅
=
𝑐
rt
𝑘
𝜎
^
𝑡
c
R
	​

=
k
σ
^
t
	​

c
rt
	​

	​

:

𝐸
[
𝑅
net
,
𝑡
]
=
𝑝
𝑡
(
1
+
𝑅
)
−
1
−
𝑐
𝑅
E[R
net,t
	​

]=p
t
	​

(1+R)−1−c
R
	​

3. Cost-Adjusted Fractional Kelly Sizing

With net win payoff 
𝑊
=
𝑅
−
𝑐
𝑅
W=R−c
R
	​

 and loss payoff 
𝐿
=
1
+
𝑐
𝑅
L=1+c
R
	​

, the exact log-utility Kelly fraction is:

𝑓
𝑡
∗
=
𝑝
𝑡
𝑊
−
(
1
−
𝑝
𝑡
)
𝐿
𝑊
𝐿
=
𝐸
[
𝑅
net
,
𝑡
]
(
𝑅
−
𝑐
𝑅
)
(
1
+
𝑐
𝑅
)
f
t
∗
	​

=
WL
p
t
	​

W−(1−p
t
	​

)L
	​

=
(R−c
R
	​

)(1+c
R
	​

)
E[R
net,t
	​

]
	​


Applied equity risk is capped via fractional Kelly (
𝛾
=
0.25
γ=0.25) and a hard per-trade risk ceiling (
𝑓
max
⁡
=
2
%
f
max
	​

=2%).

Repository Structure
text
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
Quick Start
Python Research & Backtesting (Python 3.9+, zero dependencies)

Run the built-in synthetic regime-switching validation:

bash
python3 python/quant_rr_model.py

Run the unit test suite:

bash
python3 -m unittest discover -s tests -v

Backtest on your own OHLC CSV (open,high,low,close columns):

python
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
TradingView (NQ1! / MNQ1!)
Open pinescript/quant_rr_indicator.pine (for chart visuals + alerts) or pinescript/quant_rr_strategy.pine (for Strategy Tester backtests).
Paste into TradingView's Pine Editor, click Save, and click Add to chart.
Configure Futures Session (NY RTH 09:30-16:00 ET or CME Globex), Max Trades Per Session (default 3), Reward-to-Risk Ratio (default 1.5), and Account Equity ($).

Pine Script Features:

𝑂
(
1
)
O(1) per-bar execution (no loops, no request.security, compatible with TradingView Free/Essential plans)
Stacked Position-Tool TP/SL shaded boxes with exact tick rounding (syminfo.mintick)
Optional First-15m Open skip (09:30–09:45 ET), NY Lunch blackout (11:45–13:15 ET), and Macro Trend alignment
Disclaimer

This software is provided for educational and quantitative research purposes only and does not constitute financial or investment advice. Past or simulated performance does not guarantee future results. Always validate on out-of-sample data with realistic fees and slippage before trading live capital.
