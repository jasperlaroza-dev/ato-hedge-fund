"""Quant factor zoo for ATO Hedge Fund.

Adapted from Vibe-Trading's factor zoo. Key adaptations:
- Cross-sectional rank() replaced with time-series ts_rank() for single-instrument use
- All factors support intraday frequencies (5m, 15m, 1H, 1D)
- Universe tag "any" instead of equity-specific
- Factors produce a composite confluence score, combined with pattern signals

Zoos:
    - alpha101: Kakushadze 101 alphas (adapted, time-series only)
    - qlib158: Microsoft Qlib 158 factors
    - academic: Academic factor models (momentum, reversal, illiquidity, skew)

Usage:
    from ato_hedge_fund.factors import FactorRegistry
    registry = FactorRegistry()
    panel = {"close": df, "volume": df_vol}
    composite = registry.compute_composite(panel)
"""

from ato_hedge_fund.factors.base import (
    ts_rank, ts_mean, ts_std, ts_max, ts_min,
    ts_argmax, ts_argmin, ts_corr, ts_cov,
    delta, safe_div, signed_power, decay_linear,
    FactorMeta, FactorCompute,
)
from ato_hedge_fund.factors.registry import FactorRegistry

__all__ = [
    "FactorRegistry",
    "FactorMeta",
    "FactorCompute",
    "ts_rank", "ts_mean", "ts_std", "ts_max", "ts_min",
    "ts_argmax", "ts_argmin", "ts_corr", "ts_cov",
    "delta", "safe_div", "signed_power", "decay_linear",
]
