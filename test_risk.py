from unittest import TestCase
import numpy as np
from risk import forecasts, coverage, evaluate, block_interval, PORTFOLIOS


class RiskTests(TestCase):
    def setUp(self):
        self.x = np.random.default_rng(4).normal(size=700)

    def test_no_lookahead(self):
        changed = self.x.copy()
        changed[550:] += 7
        a, b = forecasts(self.x), forecasts(changed)
        np.testing.assert_array_equal(a[:, :, :51], b[:, :, :51])
        self.assertNotEqual(a[1, 0, 51], b[1, 0, 51])

    def test_tail_order(self):
        result = forecasts(np.arange(501))
        self.assertEqual(result[0, 0, 0], 495)
        self.assertEqual(result[0, 1, 0], 497)
        self.assertTrue(np.all(result[:, 1] >= result[:, 0]))

    def test_zero_volatility(self):
        self.assertTrue(np.isfinite(forecasts(np.zeros(650))).all())

    def test_invalid_series(self):
        for x in [self.x[:500], np.append(self.x, np.nan)]:
            with self.assertRaises(ValueError):
                forecasts(x)

    def test_coverage_boundary(self):
        self.assertEqual(coverage([1] + [0] * 99, 0.01)[0], 1)
        self.assertIsNone(coverage([0] * 100, 0.01)[1])
        self.assertLess(coverage([1] * 10 + [0] * 990, 0.01)[1], 0.001)

    def test_bootstrap_preserves_constant(self):
        np.testing.assert_allclose(block_interval(np.ones(101)), [1, 1])

    def test_contributions_reconcile(self):
        dates = np.array(["20000101"] * 700)
        panel = np.outer(self.x, np.arange(10))
        for weights in PORTFOLIOS.values():
            _, losses, _, parts, _ = evaluate(dates, panel, weights)
            np.testing.assert_allclose(parts.sum(axis=1), losses)
            np.testing.assert_allclose(losses, -panel[500:] @ np.array(weights) / 100)

    def test_bad_weights(self):
        with self.assertRaises(ValueError):
            evaluate([], np.zeros((600, 10)), [9] * 10)
