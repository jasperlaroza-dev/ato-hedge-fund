"""Portfolio optimization layer.

Adapted from Vibe-Trading's backtest/optimizers/. Adjusts cross-position
weights based on covariance. Runs between Kelly sizing and dual risk gate.
"""
from ato_hedge_fund.portfolio.optimizers import (
    BaseOptimizer, RiskParityOptimizer, EqualVolatilityOptimizer,
    MaxDiversificationOptimizer, MeanVarianceOptimizer,
    OPTIMIZER_REGISTRY, get_optimizer,
)
__all__ = [
    "BaseOptimizer", "RiskParityOptimizer", "EqualVolatilityOptimizer",
    "MaxDiversificationOptimizer", "MeanVarianceOptimizer",
    "OPTIMIZER_REGISTRY", "get_optimizer",
]
