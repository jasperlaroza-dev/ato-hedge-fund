# Academic: Amihud illiquidity (22-bar)
# formula: ts_mean(|returns| / volume, 22)
# Higher = less liquid, potentially higher expected returns

from __future__ import annotations
import pandas as pd
import numpy as np
from ato_hedge_fund.factors.base import ts_mean, safe_div

__factor_meta__ = {
    "id": "academic_illiq",
    "theme": ["liquidity"],
    "formula_latex": "ts_mean(|returns| / volume, 22)",
    "columns_required": ["close", "volume"],
    "min_warmup_bars": 23,
    "frequency": ["1D", "1H", "15m"],
    "universe": ["any"],
}


def compute(panel: dict) -> pd.DataFrame:
    close = panel["close"]
    volume = panel["volume"]
    rets = close.pct_change()
    abs_rets = rets.abs()
    return ts_mean(safe_div(abs_rets, volume), 22)
