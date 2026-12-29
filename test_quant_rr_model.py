import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from quant_rr_model import (
    Bar,
    ModelConfig,
    Quant1RRModel,
    cost_adjusted_kelly,
    expected_exit_time,
    first_passage_win_prob,
    generate_synthetic_regime_bars,
    run_backtest,
)


class TestQuantRRMath(unittest.TestCase):
    def test_first_passage_zero_drift_limits(self) -> None:
        self.assertAlmostEqual(first_passage_win_prob(0.0, 1.75, rr=1.0), 0.50, places=6)
        self.assertAlmostEqual(first_passage_win_prob(0.0, 1.75, rr=1.5), 0.40, places=6)
        self.assertAlmostEqual(first_passage_win_prob(0.0, 1.75, rr=2.0), 1.0 / 3.0, places=6)

    def test_first_passage_symmetry_matches_sigmoid(self) -> None:
        for sr in (0.01, 0.08, 0.25):
            k = 1.75
            p = first_passage_win_prob(sr, k, rr=1.0)
            expected = 1.0 / (1.0 + math.exp(-2.0 * k * sr))
            self.assertAlmostEqual(p, expected, places=9)

    def test_expected_exit_time_zero_drift_limit(self) -> None:
        self.assertAlmostEqual(expected_exit_time(0.0, 2.0, rr=1.0), 4.0, places=6)
        self.assertAlmostEqual(expected_exit_time(0.0, 2.0, rr=1.5), 6.0, places=6)

    def test_cost_adjusted_kelly_zero_cost_formula(self) -> None:
        p = 0.55
        rr = 1.5
        expected = p - (1.0 - p) / rr
        self.assertAlmostEqual(cost_adjusted_kelly(p, 0.0, rr=rr), expected, places=9)
        self.assertEqual(cost_adjusted_kelly(0.40, 0.0, rr=1.5), 0.0)

    def test_garman_klass_non_negative(self) -> None:
        bar = Bar(open=100.0, high=105.0, low=100.0, close=105.0)
        self.assertGreaterEqual(Quant1RRModel._garman_klass_var(bar), 0.0)

    def test_strict_causality_no_lookahead(self) -> None:
        bars_a = generate_synthetic_regime_bars(n_bars=200, seed=11)
        bars_b = list(bars_a)
        # Mutate the final bar drastically; earlier signals up to -2 must be identical
        bars_b[-1] = Bar(open=100.0, high=150.0, low=50.0, close=140.0)

        cfg = ModelConfig(rr_ratio=1.5)
        m_a = Quant1RRModel(cfg)
        m_b = Quant1RRModel(cfg)
        for ba, bb in zip(bars_a[:-1], bars_b[:-1]):
            sa = m_a.step(ba)
            sb = m_b.step(bb)
            self.assertEqual(sa, sb)

    def test_backtest_exact_1_5_rr_geometry(self) -> None:
        bars = generate_synthetic_regime_bars(n_bars=1500, seed=42)
        cfg = ModelConfig(rr_ratio=1.5, adaptive_k=True, cost_rt_bps=2.0, min_edge_r=0.05)
        report, trades, _ = run_backtest(bars, config=cfg, initial_equity=25_000.0)
        self.assertGreater(report.num_trades, 0)
        for t in trades:
            sl_dist = abs(t.entry_price - t.stop_loss)
            tp_dist = abs(t.take_profit - t.entry_price)
            self.assertAlmostEqual(tp_dist / sl_dist, 1.5, places=10)


if __name__ == "__main__":
    unittest.main()
