# Alpha #12 - ts_corr(close, volume, 10)
# Correlation between price and volume over 10 bars

from __future__ import annotations
import pandas as pd
from ato_hedge_fund.factors.base import ts_corr

__factor_meta__ = {
    "id": "alpha101_012",
    "theme": ["volume", "microstructure"],
    "formula_latex": "ts_corr(close, volume, 10)",
    "columns_required": ["close", "volume"],
    "min_warmup_bars": 12,
    "frequency": ["1D", "1H", "15m", "5m"],
    "universe": ["any"],
    "notes": "Price-volume correlation: positive = trend confirmation, negative = divergence",
}


def compute(panel: dict) -> pd.DataFrame:
    close = panel["close"]
    volume = panel["volume"]
    return ts_corr(close, volume, 10)
