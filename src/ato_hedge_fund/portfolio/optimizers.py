"""Portfolio optimizers — cross-position weight allocation.

Adapted from Vibe-Trading's backtest/optimizers/. These run AFTER Kelly
sizing (per-position) but BEFORE the dual risk gate (portfolio-level).
They adjust weights based on covariance between concurrent positions.

Only runs when 2+ positions are open. With 0-1 positions, no adjustment.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("ato_hedge_fund.portfolio")


class BaseOptimizer(ABC):
    """Abstract portfolio optimizer."""

    def __init__(self, lookback: int = 60) -> None:
        self.lookback = lookback

    @abstractmethod
    def _calc_weights(self, cov: np.ndarray, **kwargs) -> np.ndarray:
        """Compute target weights from covariance matrix."""
        ...

    def optimize(
        self,
        returns: pd.DataFrame,
        current_weights: np.ndarray,
        symbols: list[str],
    ) -> np.ndarray:
        """Adjust weights based on return covariance.

        Args:
            returns: DataFrame of returns for open positions (columns = symbols)
            current_weights: Current weight per position (from Kelly)
            symbols: Position symbols

        Returns:
            Adjusted weights (same shape as current_weights)
        """
        if len(symbols) <= 1:
            return current_weights

        if len(returns) < max(self.lookback // 2, 5):
            logger.debug("Not enough history for portfolio optimization")
            return current_weights

        window = returns.tail(self.lookback)
        cov = window.cov().values

        if np.isnan(cov).any() or np.allclose(cov, 0):
            return current_weights

        raw_weights = self._calc_weights(cov)
        if raw_weights is None or len(raw_weights) != len(symbols):
            return current_weights

        # Scale weights to preserve total risk budget
        total_current = np.sum(np.abs(current_weights))
        if total_current > 0:
            raw_weights = raw_weights / np.sum(np.abs(raw_weights)) * total_current

        return raw_weights

    @staticmethod
    def _normalize(w: np.ndarray) -> np.ndarray:
        w = np.maximum(w, 0.0)
        s = w.sum()
        return w / s if s > 0 else w


class RiskParityOptimizer(BaseOptimizer):
    """Equalize risk contribution across positions (Spinu 2013)."""

    def _calc_weights(self, cov: np.ndarray, **kwargs) -> np.ndarray:
        n = cov.shape[0]
        vols = np.sqrt(np.diag(cov))
        if np.any(vols < 1e-12):
            return np.ones(n) / n

        inv_vol = 1.0 / vols
        w = inv_vol / inv_vol.sum()

        for _ in range(5):
            port_vol = np.sqrt(w @ cov @ w)
            if port_vol < 1e-12:
                break
            mrc = (cov @ w) / port_vol
            rc = w * mrc
            target = port_vol / n
            w = w * (target / (rc + 1e-12))
            w = w / w.sum()

        return w


class EqualVolatilityOptimizer(BaseOptimizer):
    """Inverse-volatility weighting (simplest)."""

    def _calc_weights(self, cov: np.ndarray, **kwargs) -> np.ndarray:
        vols = np.sqrt(np.diag(cov))
        if np.any(vols < 1e-12):
            n = cov.shape[0]
            return np.ones(n) / n
        inv_vol = 1.0 / vols
        return inv_vol / inv_vol.sum()


class MaxDiversificationOptimizer(BaseOptimizer):
    """Maximize diversification ratio."""

    def _calc_weights(self, cov: np.ndarray, **kwargs) -> np.ndarray:
        n = cov.shape[0]
        vols = np.sqrt(np.diag(cov))
        if np.any(vols < 1e-12):
            return np.ones(n) / n

        # Start with inverse-vol
        w = (1.0 / vols) / np.sum(1.0 / vols)

        for _ in range(20):
            port_vol = np.sqrt(w @ cov @ w)
            if port_vol < 1e-12:
                break
            # Diversification ratio = weighted avg vol / portfolio vol
            weighted_vol = np.sum(w * vols)
            # Gradient: increase weight where marginal contribution to diversification is high
            mrc = vols - (cov @ w) / port_vol
            w = w * (1 + 0.01 * mrc / port_vol)
            w = np.maximum(w, 0)
            w = w / w.sum()

        return w


class MeanVarianceOptimizer(BaseOptimizer):
    """Max Sharpe ratio (simplified, no short selling)."""

    def _calc_weights(self, cov: np.ndarray, **kwargs) -> np.ndarray:
        means = kwargs.get("means", np.zeros(cov.shape[0]))
        n = cov.shape[0]

        # Try simple inverse-variance with mean tilt
        inv_var = 1.0 / np.diag(cov)
        w = inv_var / inv_var.sum()

        # Tilt toward higher expected return
        for _ in range(10):
            port_ret = np.sum(w * means)
            port_var = w @ cov @ w
            if port_var < 1e-12:
                break
            sharpe = port_ret / np.sqrt(port_var)
            # Gradient of Sharpe w.r.t. weights (simplified)
            grad = (means * port_var - port_ret * (cov @ w)) / (port_var * np.sqrt(port_var))
            w = w + 0.01 * grad
            w = np.maximum(w, 0.01)
            w = w / w.sum()

        return w


OPTIMIZER_REGISTRY = {
    "risk_parity": RiskParityOptimizer,
    "equal_vol": EqualVolatilityOptimizer,
    "max_div": MaxDiversificationOptimizer,
    "mean_variance": MeanVarianceOptimizer,
}


def get_optimizer(name: str, lookback: int = 60) -> BaseOptimizer | None:
    """Get a portfolio optimizer by name."""
    cls = OPTIMIZER_REGISTRY.get(name)
    return cls(lookback=lookback) if cls else None
