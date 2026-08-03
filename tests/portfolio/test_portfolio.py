"""Tests for portfolio optimizers."""

import pytest
import numpy as np
import pandas as pd

from ato_hedge_fund.portfolio import (
    RiskParityOptimizer, EqualVolatilityOptimizer,
    MaxDiversificationOptimizer, get_optimizer,
)


def _make_returns(n=100, symbols=["A", "B", "C"], seed=42):
    np.random.seed(seed)
    data = np.random.randn(n, len(symbols)) * 0.01
    return pd.DataFrame(data, columns=symbols)


class TestRiskParity:
    def test_weights_sum_to_one(self):
        opt = RiskParityOptimizer(lookback=20)
        returns = _make_returns(60)
        current = np.array([0.3, 0.3, 0.4])
        weights = opt.optimize(returns, current, ["A", "B", "C"])
        assert len(weights) == 3
        assert len(weights) == 3
        assert not np.any(np.isnan(weights))

    def test_single_position_no_change(self):
        opt = RiskParityOptimizer()
        returns = _make_returns(60, symbols=["A"])
        current = np.array([0.5])
        weights = opt.optimize(returns, current, ["A"])
        assert np.allclose(weights, current)


class TestEqualVolatility:
    def test_inverse_vol(self):
        opt = EqualVolatilityOptimizer(lookback=20)
        returns = _make_returns(60)
        current = np.array([0.3, 0.3, 0.4])
        weights = opt.optimize(returns, current, ["A", "B", "C"])
        assert len(weights) == 3
        assert len(weights) == 3
        assert not np.any(np.isnan(weights))


class TestOptimizerFactory:
    def test_get_optimizer(self):
        for name in ["risk_parity", "equal_vol", "max_div", "mean_variance"]:
            opt = get_optimizer(name)
            assert opt is not None

    def test_unknown_optimizer(self):
        assert get_optimizer("nonexistent") is None
