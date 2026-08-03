"""Tests for the factor zoo."""

import pytest
import numpy as np
import pandas as pd

from ato_hedge_fund.factors import FactorRegistry, ts_rank, ts_mean, delta, safe_div
from ato_hedge_fund.factors.base import FactorMeta


def _make_panel(n=200, seed=42):
    np.random.seed(seed)
    close = pd.DataFrame({"A": 100 + np.cumsum(np.random.randn(n) * 0.5)})
    volume = pd.DataFrame({"A": np.random.randint(100, 10000, n).astype(float)})
    return {"close": close, "volume": volume}


class TestBaseOperators:
    def test_ts_rank(self):
        df = pd.DataFrame({"A": np.arange(50.0)})
        result = ts_rank(df, 10)
        assert result.shape == df.shape
        assert not result.iloc[-1].isna().all()

    def test_ts_mean(self):
        df = pd.DataFrame({"A": np.arange(20.0)})
        result = ts_mean(df, 5)
        assert result.iloc[4, 0] == pytest.approx(2.0)  # mean(0,1,2,3,4)

    def test_delta(self):
        df = pd.DataFrame({"A": np.arange(10.0)})
        result = delta(df, 2)
        assert result.iloc[2, 0] == 2.0  # 2 - 0

    def test_safe_div(self):
        a = pd.DataFrame({"A": [1.0, 2.0, 3.0]})
        b = pd.DataFrame({"A": [0.0, 2.0, 3.0]})
        result = safe_div(a, b)
        assert np.isnan(result.iloc[0, 0])
        assert result.iloc[1, 0] == 1.0


class TestFactorRegistry:
    def test_discovery(self):
        registry = FactorRegistry()
        factors = registry.list_factors()
        assert len(factors) > 0
        assert "alpha101_001" in factors

    def test_compute_single(self):
        registry = FactorRegistry()
        panel = _make_panel(200)
        result = registry.compute("alpha101_002", panel)
        assert result is not None
        assert result.shape[0] == 200

    def test_compute_composite(self):
        registry = FactorRegistry()
        panel = _make_panel(200)
        composite = registry.compute_composite(panel)
        assert not composite.empty
        assert "composite_factor_score" in composite.columns

    def test_filter_by_zoo(self):
        registry = FactorRegistry()
        alpha101 = registry.list_factors(zoo="alpha101")
        academic = registry.list_factors(zoo="academic")
        assert "alpha101_001" in alpha101
        assert "academic_high52w" in academic
