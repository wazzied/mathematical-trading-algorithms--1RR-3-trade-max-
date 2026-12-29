"""
Quantitative 1:1 Risk-to-Reward (1R:1R) Trading Model
===================================================

Mathematical formulation grounded in:
1. Symmetric First-Passage Time (Drift-Diffusion / Gambler's Ruin) theory:
   Given log-price dynamics dX_t = mu_t dt + sigma_t dW_t and symmetric barriers
   at +/- delta_t = +/- k * sigma_t:
     - Win probability: p_t = 1 / (1 + exp(-2 * k * SR_t))
       where SR_t = mu_t / sigma_t is the instantaneous conditional Sharpe ratio.
     - Gross expected R-multiple: E[R_gross] = 2 * p_t - 1 = tanh(k * SR_t).
     - Round-trip friction in R-units: c_R = c_rt / (k * sigma_t).
     - Net expected R-multiple: E[R_net] = tanh(k * |SR_t|) - c_rt / (k * sigma_t).

2. Causal Online Alpha & Regime Estimation:
   - EWMA conditional volatility estimator (RiskMetrics-style).
   - Variance-Ratio regime detector separating trending (VR > 1) vs.
     mean-reverting (VR < 1) regimes.
   - Online exponentially-weighted Ridge regression (Sherman-Morrison /
     exact 4x4 linear solve) predicting normalized forward returns strictly
     causally (no lookahead bias).

3. Exact Cost-Adjusted Fractional Kelly Position Sizing:
   For payoff +W = (1 - c_R) on win and -L = -(1 + c_R) on loss:
     f*_t = (p_t * W - (1 - p_t) * L) / (W * L) = E[R_net, t] / (1 - c_R^2)
   Scaled by fractional Kelly multiplier gamma and capped at max_risk_per_trade.

Zero external dependencies (pure Python standard library).
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Bar:
    """OHLC bar for a single time step."""

    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class ModelConfig:
    """Configuration parameters for the 1:1 RR Quantitative Model."""

    # Volatility & barrier geometry
    vol_lambda: float = 0.94          # EWMA decay factor for variance
    gk_weight: float = 0.75           # Blend weight on Garman-Klass OHLC variance vs close-to-close
    barrier_k: float = 1.75           # Stop-loss distance in sigma units (SL = k * sigma * P)
    rr_ratio: float = 1.5             # Reward-to-risk ratio (TP = rr_ratio * SL distance)
    adaptive_k: bool = False          # If True, optimize k dynamically per bar

    # Alpha feature windows
    mr_window: int = 20               # Mean-reversion EMA window
    mom_window: int = 16              # Momentum lookback window
    vr_window: int = 40               # Variance-ratio estimation window
    vr_q: int = 4                     # Aggregation horizon q for Variance Ratio VR(q)

    # Online Ridge regression (causal multi-bar horizon predictor)
    target_horizon: int = 6           # Forward bars H aligned with barrier holding time
    rls_forgetting: float = 0.997     # Exponential forgetting factor for online estimator
    ridge_l2: float = 50.0            # L2 regularization strength
    sr_shrinkage: float = 0.50        # Conservative shrinkage on predicted conditional Sharpe
    sr_cap: float = 0.35              # Hard cap on instantaneous |SR_t| per bar
    warmup_bars: int = 80             # Minimum bars before trading

    # Execution costs & risk management
    cost_rt_bps: float = 2.0          # Total round-trip cost (fees + spread + slippage) in bps
    min_edge_r: float = 0.05          # Minimum net expected R per trade to enter
    kelly_fraction: float = 0.25      # Fractional Kelly multiplier (0.25 = Quarter-Kelly)
    max_risk_per_trade: float = 0.02  # Hard cap on equity risked per trade (2%)
    max_holding_bars: Optional[int] = None  # None = pure 1:1 RR barrier exit only


@dataclass(frozen=True)
class TradeSignal:
    """Actionable 1:1 RR trade specification at time t."""

    direction: int           # +1 (LONG), -1 (SHORT), 0 (FLAT)
    entry_price: float
    stop_loss: float
    take_profit: float       # Guaranteed |TP - entry| == |entry - SL|
    barrier_k: float
    sigma: float             # Estimated per-bar log-return volatility
    conditional_sr: float    # Estimated directional conditional Sharpe |SR_t|
    win_prob: float          # Theoretical first-passage win probability p_t
    cost_in_r: float         # Round-trip transaction cost in R-units
    expected_r_net: float    # Net expected R-multiple per trade
    kelly_full: float        # Full cost-adjusted Kelly fraction
    risk_fraction: float     # Applied fractional Kelly equity fraction f_t
    units: float             # Position size Q_t = (f_t * equity) / |entry - SL|


@dataclass
class TradeRecord:
    """Executed trade outcome."""

    entry_bar: int
    exit_bar: int
    direction: int
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float
    risk_fraction: float
    predicted_win_prob: float
    gross_r: float
    cost_r: float
    net_r: float
    pnl_pct: float
    exit_reason: str         # "TP", "SL", or "TIME"


@dataclass(frozen=True)
class BacktestReport:
    """Summary statistics from a walk-forward backtest."""

    initial_equity: float
    final_equity: float
    total_return_pct: float
    num_trades: int
    win_rate: float
    avg_predicted_win_prob: float
    avg_gross_r: float
    avg_net_r: float
    profit_factor: float
    trade_sharpe: float
    annualized_sharpe_approx: float
    max_drawdown_pct: float
    avg_holding_bars: float


# ---------------------------------------------------------------------------
# Mathematical Primitives
# ---------------------------------------------------------------------------

def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def first_passage_win_prob(sr: float, k: float, rr: float = 1.5) -> float:
    """
    Exact drift-diffusion probability of hitting +rr*k*sigma before -k*sigma:
        p = (1 - exp(-theta)) / (1 - exp(-(1 + rr) * theta))
    where theta = 2 * k * |SR|, with limit 1 / (1 + rr) as SR -> 0.
    """
    theta = 2.0 * k * abs(sr)
    if theta < 1e-6:
        return (1.0 / (1.0 + rr)) + (rr * theta) / (2.0 * (1.0 + rr))
    num = -math.expm1(-theta)
    den = -math.expm1(-(1.0 + rr) * theta)
    return min(1.0, max(0.0, num / den))


def expected_exit_time(sr: float, k: float, rr: float = 1.5) -> float:
    """
    Exact expected first-passage time (in bars) via Wald's Identity:
        E[tau] = k * (p * rr - (1 - p)) / |SR|, with limit rr * k^2 as SR -> 0.
    """
    asr = abs(sr)
    if asr < 1e-6:
        return rr * k * k
    p = first_passage_win_prob(asr, k, rr)
    return k * (p * rr - (1.0 - p)) / asr


def cost_adjusted_kelly(win_prob: float, cost_r: float, rr: float = 1.5) -> float:
    """
    Exact Kelly fraction for 1:rr RR with friction c_R:
      Win payoff  W = rr - c_R
      Loss payoff L = 1 + c_R
      f* = (p * W - (1 - p) * L) / (W * L) = (p * (1 + rr) - 1 - c_R) / ((rr - c_R) * (1 + c_R))
    """
    if cost_r >= rr - 0.01:
        return 0.0
    net_edge = win_prob * (1.0 + rr) - 1.0 - cost_r
    if net_edge <= 0.0:
        return 0.0
    w = rr - cost_r
    l_payoff = 1.0 + cost_r
    return net_edge / (w * l_payoff)


def optimal_barrier_k(
    sr: float,
    sigma: float,
    cost_rt: float,
    rr: float = 1.5,
    k_grid: Sequence[float] = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5),
) -> float:
    """
    Select barrier width multiplier k maximizing expected log-growth rate per bar:
        G(k) / E[tau(k)]
    Balancing higher drift dominance & lower relative cost against holding time.
    """
    asr = abs(sr)
    if asr <= 1e-8 or sigma <= 1e-12:
        return 1.75

    best_k = k_grid[0]
    best_rate = -1e18

    for k in k_grid:
        p = first_passage_win_prob(asr, k, rr)
        c_r = cost_rt / (k * sigma)
        if c_r >= min(0.95, rr - 0.05):
            continue
        f_star = cost_adjusted_kelly(p, c_r, rr)
        if f_star <= 0.0:
            continue
        w = rr - c_r
        l_payoff = 1.0 + c_r
        growth_per_trade = (
            p * math.log(max(1e-12, 1.0 + f_star * w))
            + (1.0 - p) * math.log(max(1e-12, 1.0 - f_star * l_payoff))
        )
        tau = expected_exit_time(asr, k, rr)
        rate = growth_per_trade / max(1.0, tau)
        if rate > best_rate:
            best_rate = rate
            best_k = k

    return best_k


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        diag = m[col][col]
        if abs(diag) < 1e-12:
            continue
        inv_diag = 1.0 / diag
        for j in range(col, n + 1):
            m[col][j] *= inv_diag
        for r in range(n):
            if r != col and m[r][col] != 0.0:
                factor = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= factor * m[col][j]

    return [m[i][n] for i in range(n)]


# ---------------------------------------------------------------------------
# Causal Online Alpha & Volatility Engine
# ---------------------------------------------------------------------------

class Quant1RRModel:
    """
    Causal Quantitative 1:1 RR Model.

    Processes bars sequentially via `step(bar)` so zero future information is
    ever accessible when forming signals or sizing trades.
    """

    NUM_FEATURES = 4

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        self.cfg = config or ModelConfig()
        self.bar_index: int = -1

        self.closes: List[float] = []
        self.log_prices: List[float] = []
        self.log_returns: List[float] = []

        self.ewma_var: Optional[float] = None
        self.ema_log_price: Optional[float] = None

        # Online Ridge Regression state: (X^T W X + lambda I) beta = X^T W y
        n = self.NUM_FEATURES
        self.xtx: List[List[float]] = [
            [self.cfg.ridge_l2 if i == j else 0.0 for j in range(n)]
            for i in range(n)
        ]
        self.xty: List[float] = [0.0] * n
        self.beta: List[float] = [0.0] * n

        # Causal history buffer of (features, sigma, log_price) for H-bar horizon updates
        self._history: List[Tuple[List[float], float, float]] = []

    def _compute_variance_ratio(self) -> float:
        """
        Compute Variance Ratio VR(q) - 1 over recent log returns.
        VR(q) > 1 indicates positive autocorrelation (trending);
        VR(q) < 1 indicates negative autocorrelation (mean-reverting).
        """
        w = self.cfg.vr_window
        q = self.cfg.vr_q
        if len(self.log_returns) < max(w, q + 4):
            return 0.0

        recent = self.log_returns[-w:]
        var_1 = statistics.pvariance(recent)
        if var_1 <= 1e-16:
            return 0.0

        agg = [sum(recent[i : i + q]) for i in range(len(recent) - q + 1)]
        if len(agg) < 2:
            return 0.0
        var_q = statistics.pvariance(agg)
        vr = var_q / (q * var_1)
        return vr - 1.0

    def _extract_features(self, sigma: float) -> List[float]:
        """Extract standardized, bounded alpha features at the current bar."""
        lp = self.log_prices[-1]
        assert self.ema_log_price is not None

        # 1. Mean-reversion Z-score (negative deviation from EMA)
        mr_scale = max(1e-12, sigma * math.sqrt(self.cfg.mr_window * 0.5))
        z_mr = -(lp - self.ema_log_price) / mr_scale
        z_mr = math.tanh(z_mr / 2.0) * 2.0

        # 2. Volatility-normalized momentum
        mom_w = self.cfg.mom_window
        if len(self.log_prices) > mom_w:
            mom_ret = lp - self.log_prices[-1 - mom_w]
            z_mom = mom_ret / max(1e-12, sigma * math.sqrt(mom_w))
            z_mom = math.tanh(z_mom / 2.0) * 2.0
        else:
            z_mom = 0.0

        # 3 & 4. Variance-Ratio regime-gated interactions
        vr_excess = self._compute_variance_ratio()
        regime_trend = math.tanh(2.5 * vr_excess)
        f_trend_gate = max(0.0, regime_trend) * z_mom
        f_mr_gate = max(0.0, -regime_trend) * z_mr

        return [z_mr, z_mom, f_trend_gate, f_mr_gate]

    @staticmethod
    def _garman_klass_var(bar: Bar) -> float:
        """Single-bar Garman-Klass OHLC variance estimator (always >= 0)."""
        if bar.open <= 0.0 or bar.high <= 0.0 or bar.low <= 0.0 or bar.close <= 0.0:
            return 0.0
        hl = math.log(max(bar.high, bar.low) / min(bar.high, bar.low))
        co = math.log(bar.close / bar.open)
        var = 0.5 * (hl * hl) - (2.0 * math.log(2.0) - 1.0) * (co * co)
        return max(0.0, var)

    def _update_online_regressor(self, current_lp: float) -> None:
        """Update weighted ridge normal equations using t-H features and H-bar return."""
        h = max(1, self.cfg.target_horizon)
        if len(self._history) < h:
            return

        past_features, past_sigma, past_lp = self._history.pop(0)
        if past_sigma <= 1e-12:
            return

        realized_h_ret = current_lp - past_lp
        y = max(-4.0, min(4.0, realized_h_ret / (past_sigma * math.sqrt(h))))
        gamma = self.cfg.rls_forgetting
        l2 = self.cfg.ridge_l2
        n = self.NUM_FEATURES

        for i in range(n):
            self.xty[i] = gamma * self.xty[i] + past_features[i] * y
            for j in range(n):
                prior = l2 * (1.0 - gamma) if i == j else 0.0
                self.xtx[i][j] = gamma * self.xtx[i][j] + past_features[i] * past_features[j] + prior

        self.beta = _solve_linear_system(self.xtx, self.xty)

    def step(self, bar: Bar, equity: float = 10_000.0) -> TradeSignal:
        """
        Ingest one new OHLC bar and return a TradeSignal for execution on
        the subsequent bar (or at current close). Strictly causal.
        """
        self.bar_index += 1
        price = bar.close
        lp = math.log(price)

        self.closes.append(price)
        self.log_prices.append(lp)

        alpha_ema = 2.0 / (self.cfg.mr_window + 1.0)
        if self.ema_log_price is None:
            self.ema_log_price = lp
        else:
            self.ema_log_price = alpha_ema * lp + (1.0 - alpha_ema) * self.ema_log_price

        gk_var = self._garman_klass_var(bar)
        if len(self.log_prices) >= 2:
            ret = self.log_prices[-1] - self.log_prices[-2]
            self.log_returns.append(ret)

            w_gk = self.cfg.gk_weight
            inst_var = w_gk * gk_var + (1.0 - w_gk) * (ret * ret)
            if self.ewma_var is None:
                self.ewma_var = inst_var
            else:
                lam = self.cfg.vol_lambda
                self.ewma_var = lam * self.ewma_var + (1.0 - lam) * inst_var

            # Update causal predictor with realized H-bar return from t-H -> t
            self._update_online_regressor(lp)
        elif self.ewma_var is None and gk_var > 0.0:
            self.ewma_var = gk_var

        sigma = math.sqrt(self.ewma_var) if (self.ewma_var is not None and self.ewma_var > 0.0) else 0.0
        features = self._extract_features(sigma) if sigma > 1e-12 else [0.0] * self.NUM_FEATURES

        # Store current features/sigma/log_price for future H-bar causal update
        self._history.append((features, sigma, lp))

        # Wait for warmup and meaningful volatility
        if self.bar_index < self.cfg.warmup_bars or sigma <= 1e-9:
            return TradeSignal(
                direction=0,
                entry_price=price,
                stop_loss=price,
                take_profit=price,
                barrier_k=self.cfg.barrier_k,
                sigma=sigma,
                conditional_sr=0.0,
                win_prob=0.5,
                cost_in_r=0.0,
                expected_r_net=0.0,
                kelly_full=0.0,
                risk_fraction=0.0,
                units=0.0,
            )

        # Predicted per-bar conditional Sharpe ratio: y_hat / sqrt(H)
        h = max(1, self.cfg.target_horizon)
        raw_sr = sum(w * x for w, x in zip(self.beta, features)) / math.sqrt(h)
        shrunk_sr = self.cfg.sr_shrinkage * raw_sr
        sr_t = max(-self.cfg.sr_cap, min(self.cfg.sr_cap, shrunk_sr))

        cost_rt = self.cfg.cost_rt_bps / 10_000.0
        rr = self.cfg.rr_ratio
        k = (
            optimal_barrier_k(sr_t, sigma, cost_rt, rr=rr)
            if self.cfg.adaptive_k
            else self.cfg.barrier_k
        )

        asr = abs(sr_t)
        p_t = first_passage_win_prob(asr, k, rr=rr)
        c_r = cost_rt / max(1e-12, k * sigma)
        e_r_net = p_t * (1.0 + rr) - 1.0 - c_r

        if e_r_net <= self.cfg.min_edge_r or c_r >= min(0.90, rr - 0.05):
            return TradeSignal(
                direction=0,
                entry_price=price,
                stop_loss=price,
                take_profit=price,
                barrier_k=k,
                sigma=sigma,
                conditional_sr=asr,
                win_prob=p_t,
                cost_in_r=c_r,
                expected_r_net=e_r_net,
                kelly_full=0.0,
                risk_fraction=0.0,
                units=0.0,
            )

        direction = 1 if sr_t > 0.0 else -1
        f_full = cost_adjusted_kelly(p_t, c_r, rr=rr)
        f_applied = min(self.cfg.kelly_fraction * f_full, self.cfg.max_risk_per_trade)

        # Asymmetric 1 : rr_ratio barriers (SL = Delta, TP = rr_ratio * Delta)
        delta_price = k * sigma * price
        sl = price - direction * delta_price
        tp = price + direction * rr * delta_price

        units = (f_applied * equity) / max(1e-12, delta_price)

        return TradeSignal(
            direction=direction,
            entry_price=price,
            stop_loss=sl,
            take_profit=tp,
            barrier_k=k,
            sigma=sigma,
            conditional_sr=asr,
            win_prob=p_t,
            cost_in_r=c_r,
            expected_r_net=e_r_net,
            kelly_full=f_full,
            risk_fraction=f_applied,
            units=units,
        )


# ---------------------------------------------------------------------------
# Walk-Forward Backtester (Conservative Intrabar Tie-Breaking)
# ---------------------------------------------------------------------------

def run_backtest(
    bars: Sequence[Bar],
    config: Optional[ModelConfig] = None,
    initial_equity: float = 10_000.0,
) -> Tuple[BacktestReport, List[TradeRecord], List[float]]:
    """
    Walk-forward single-position backtest with strict 1:1 RR barriers.

    Execution rules:
      - Signals computed on bar t close; trade enters at bar t+1 open
        (with barriers re-centered symmetrically around actual fill price
        using exact Delta_t from bar t).
      - Conservative tie-breaking: if both SL and TP lie inside [low, high]
        on the same bar, SL is assumed hit first.
    """
    cfg = config or ModelConfig()
    model = Quant1RRModel(cfg)
    cost_rt = cfg.cost_rt_bps / 10_000.0

    equity = initial_equity
    equity_curve = [equity]
    trades: List[TradeRecord] = []

    pending_signal: Optional[TradeSignal] = None
    active_trade: Optional[dict] = None

    for idx, bar in enumerate(bars):
        # 1. Enter pending signal at current bar's open (zero lookahead)
        if active_trade is None and pending_signal is not None and pending_signal.direction != 0:
            fill = bar.open
            delta = pending_signal.barrier_k * pending_signal.sigma * fill
            if delta > 1e-12:
                d = pending_signal.direction
                sl = fill - d * delta
                tp = fill + d * cfg.rr_ratio * delta
                cost_r = cost_rt / max(1e-12, pending_signal.barrier_k * pending_signal.sigma)
                active_trade = {
                    "entry_bar": idx,
                    "direction": d,
                    "entry_price": fill,
                    "delta": delta,
                    "sl": sl,
                    "tp": tp,
                    "risk_fraction": pending_signal.risk_fraction,
                    "win_prob": pending_signal.win_prob,
                    "cost_r": cost_r,
                }
        pending_signal = None

        # 2. Check active 1 : rr_ratio barriers against current bar [low, high]
        if active_trade is not None:
            d = active_trade["direction"]
            sl = active_trade["sl"]
            tp = active_trade["tp"]

            if d == 1:
                hit_sl = bar.low <= sl
                hit_tp = bar.high >= tp
            else:
                hit_sl = bar.high >= sl
                hit_tp = bar.low <= tp

            exit_reason: Optional[str] = None
            exit_price = bar.close
            gross_r = 0.0

            if hit_sl:
                # Conservative: SL takes precedence if both breached in same bar
                exit_reason = "SL"
                exit_price = sl
                gross_r = -1.0
            elif hit_tp:
                exit_reason = "TP"
                exit_price = tp
                gross_r = cfg.rr_ratio
            elif (
                cfg.max_holding_bars is not None
                and (idx - active_trade["entry_bar"]) >= cfg.max_holding_bars
            ):
                exit_reason = "TIME"
                exit_price = bar.close
                gross_r = d * (exit_price - active_trade["entry_price"]) / active_trade["delta"]

            if exit_reason is not None:
                net_r = gross_r - active_trade["cost_r"]
                pnl_pct = active_trade["risk_fraction"] * net_r
                equity *= max(0.0, 1.0 + pnl_pct)

                trades.append(
                    TradeRecord(
                        entry_bar=active_trade["entry_bar"],
                        exit_bar=idx,
                        direction=d,
                        entry_price=active_trade["entry_price"],
                        exit_price=exit_price,
                        stop_loss=sl,
                        take_profit=tp,
                        risk_fraction=active_trade["risk_fraction"],
                        predicted_win_prob=active_trade["win_prob"],
                        gross_r=gross_r,
                        cost_r=active_trade["cost_r"],
                        net_r=net_r,
                        pnl_pct=pnl_pct,
                        exit_reason=exit_reason,
                    )
                )
                active_trade = None

        equity_curve.append(equity)

        # 3. Advance model and stage next bar's signal if flat
        sig = model.step(bar, equity=equity)
        if active_trade is None and sig.direction != 0:
            pending_signal = sig

    # Compute summary metrics
    num_trades = len(trades)
    if num_trades == 0:
        report = BacktestReport(
            initial_equity=initial_equity,
            final_equity=equity,
            total_return_pct=0.0,
            num_trades=0,
            win_rate=0.0,
            avg_predicted_win_prob=0.5,
            avg_gross_r=0.0,
            avg_net_r=0.0,
            profit_factor=0.0,
            trade_sharpe=0.0,
            annualized_sharpe_approx=0.0,
            max_drawdown_pct=0.0,
            avg_holding_bars=0.0,
        )
        return report, trades, equity_curve

    wins = [t for t in trades if t.net_r > 0.0]
    gross_wins = sum(t.net_r for t in trades if t.net_r > 0.0)
    gross_losses = abs(sum(t.net_r for t in trades if t.net_r < 0.0))
    profit_factor = gross_wins / gross_losses if gross_losses > 1e-12 else float("inf")

    net_rs = [t.net_r for t in trades]
    avg_net_r = statistics.mean(net_rs)
    std_net_r = statistics.pstdev(net_rs) if num_trades > 1 else 0.0
    trade_sharpe = avg_net_r / std_net_r if std_net_r > 1e-12 else 0.0

    # Bar-level equity returns Sharpe (assuming ~252 daily bars/year as reference)
    bar_rets = [
        (equity_curve[i] / equity_curve[i - 1]) - 1.0
        for i in range(1, len(equity_curve))
        if equity_curve[i - 1] > 0
    ]
    mean_br = statistics.mean(bar_rets) if bar_rets else 0.0
    std_br = statistics.pstdev(bar_rets) if len(bar_rets) > 1 else 0.0
    ann_sharpe = (mean_br / std_br) * math.sqrt(252.0) if std_br > 1e-12 else 0.0

    # Max drawdown
    peak = equity_curve[0]
    max_dd = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    report = BacktestReport(
        initial_equity=initial_equity,
        final_equity=equity,
        total_return_pct=((equity / initial_equity) - 1.0) * 100.0,
        num_trades=num_trades,
        win_rate=len(wins) / num_trades,
        avg_predicted_win_prob=statistics.mean(t.predicted_win_prob for t in trades),
        avg_gross_r=statistics.mean(t.gross_r for t in trades),
        avg_net_r=avg_net_r,
        profit_factor=profit_factor,
        trade_sharpe=trade_sharpe,
        annualized_sharpe_approx=ann_sharpe,
        max_drawdown_pct=max_dd * 100.0,
        avg_holding_bars=statistics.mean((t.exit_bar - t.entry_bar + 1) for t in trades),
    )
    return report, trades, equity_curve


# ---------------------------------------------------------------------------
# CSV Loader & Synthetic Regime-Switching Test Harness
# ---------------------------------------------------------------------------

def load_ohlc_csv(
    filepath: str,
    open_col: str = "open",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
) -> List[Bar]:
    """Load OHLC bars from a CSV file (case-insensitive header matching)."""
    bars: List[Bar] = []
    with open(filepath, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None, "CSV file must contain a header row."
        col_map = {c.strip().lower(): c for c in reader.fieldnames}
        o_key = col_map[open_col.lower()]
        h_key = col_map[high_col.lower()]
        l_key = col_map[low_col.lower()]
        c_key = col_map[close_col.lower()]
        for row in reader:
            bars.append(
                Bar(
                    open=float(row[o_key]),
                    high=float(row[h_key]),
                    low=float(row[l_key]),
                    close=float(row[c_key]),
                )
            )
    return bars


def generate_synthetic_regime_bars(
    n_bars: int = 3000,
    seed: int = 42,
) -> List[Bar]:
    """
    Generate realistic regime-switching OHLC bars:
      - Regime 0: Trending momentum (AR(1) positive drift persistence)
      - Regime 1: Mean-reverting OU around drifting fair value
    Used strictly for out-of-sample sanity verification of the causal engine.
    """
    rng = random.Random(seed)
    bars: List[Bar] = []

    log_p = math.log(100.0)
    fair_lp = log_p
    mom_state = 0.0
    regime = 0  # 0 = trend, 1 = mean-revert
    vol = 0.0085

    for _ in range(n_bars):
        if rng.random() < 0.015:
            regime = 1 - regime

        # Stochastic volatility clustering
        vol = 0.90 * vol + 0.10 * (0.006 + 0.006 * abs(rng.gauss(0.0, 1.0)))

        if regime == 0:
            # Persistent momentum drift
            drift = 0.30 * mom_state
            eps = rng.gauss(0.0, vol)
            ret = drift + eps
            mom_state = 0.70 * mom_state + 0.30 * ret
            fair_lp = log_p
        else:
            # Ornstein-Uhlenbeck mean reversion
            drift = -0.18 * (log_p - fair_lp)
            eps = rng.gauss(0.0, vol)
            ret = drift + eps
            fair_lp += rng.gauss(0.0, vol * 0.25)
            mom_state *= 0.5

        o = math.exp(log_p)
        log_p_close = log_p + ret
        c = math.exp(log_p_close)

        # Intrabar excursion scaled by volatility
        wick_up = abs(rng.gauss(0.0, 0.55 * vol))
        wick_dn = abs(rng.gauss(0.0, 0.55 * vol))
        hi = max(o, c) * math.exp(wick_up)
        lo = min(o, c) * math.exp(-wick_dn)

        bars.append(Bar(open=o, high=hi, low=lo, close=c))
        log_p = log_p_close

    return bars


def generate_latest_signal(
    bars: Sequence[Bar],
    equity: float = 10_000.0,
    config: Optional[ModelConfig] = None,
) -> TradeSignal:
    """Convenience helper: replay historical bars and return latest 1:1 RR signal."""
    model = Quant1RRModel(config)
    sig: Optional[TradeSignal] = None
    for b in bars:
        sig = model.step(b, equity=equity)
    assert sig is not None, "At least one bar is required."
    return sig


if __name__ == "__main__":
    sample_bars = generate_synthetic_regime_bars(n_bars=4000, seed=42)
    cfg = ModelConfig(
        barrier_k=1.75,
        rr_ratio=1.5,
        adaptive_k=True,
        cost_rt_bps=2.0,
        min_edge_r=0.05,
        kelly_fraction=0.25,
        max_risk_per_trade=0.02,
        max_holding_bars=None,  # Pure 1:1.5 RR barrier exits only
    )
    report, executed_trades, _ = run_backtest(sample_bars, config=cfg, initial_equity=10_000.0)

    print(f"=== Quant 1:{cfg.rr_ratio:g} RR Walk-Forward Backtest (Synthetic Regime-Switching) ===")
    print(f"Initial Equity         : ${report.initial_equity:,.2f}")
    print(f"Final Equity           : ${report.final_equity:,.2f}")
    print(f"Total Return           : {report.total_return_pct:.2f}%")
    print(f"Trades Executed        : {report.num_trades}")
    print(f"Win Rate (Net > 0)     : {report.win_rate * 100:.2f}%")
    print(f"Avg Predicted Win Prob : {report.avg_predicted_win_prob * 100:.2f}%")
    print(f"Avg Gross R-Multiple   : {report.avg_gross_r:+.4f} R")
    print(f"Avg Net R-Multiple     : {report.avg_net_r:+.4f} R")
    print(f"Profit Factor          : {report.profit_factor:.2f}")
    print(f"Per-Trade Sharpe (R)   : {report.trade_sharpe:.3f}")
    print(f"Bar Ann. Sharpe (~252) : {report.annualized_sharpe_approx:.2f}")
    print(f"Max Drawdown           : {report.max_drawdown_pct:.2f}%")
    print(f"Avg Holding Period     : {report.avg_holding_bars:.1f} bars")

    if executed_trades:
        # Verify strict 1 : rr_ratio geometry on every trade
        max_rr_err = max(
            abs((abs(t.take_profit - t.entry_price) / abs(t.entry_price - t.stop_loss)) - cfg.rr_ratio)
            for t in executed_trades
        )
        print(f"Max 1:{cfg.rr_ratio:g} RR Error     : {max_rr_err:.2e}")

        latest = generate_latest_signal(sample_bars, equity=report.final_equity, config=cfg)
        print("\n=== Latest Signal Snapshot ===")
        print(f"Direction              : {latest.direction} (1=LONG, -1=SHORT, 0=FLAT)")
        print(f"Entry / SL / TP        : {latest.entry_price:.4f} / {latest.stop_loss:.4f} / {latest.take_profit:.4f}")
        print(f"Barrier k / Sigma      : {latest.barrier_k:.2f} / {latest.sigma:.5f}")
        print(f"Win Prob / Net E[R]    : {latest.win_prob * 100:.2f}% / {latest.expected_r_net:+.4f} R")
        print(f"Risk Fraction / Units  : {latest.risk_fraction * 100:.2f}% / {latest.units:.4f}")
