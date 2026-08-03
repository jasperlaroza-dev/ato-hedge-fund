# Academic: Return skewness (61-bar rolling)
# Positive skew = tail risk to the upside, negative = tail risk to downside

from __future__ import annotations
import pandas as pd
import numpy as np

__factor_meta__ = {
    "id": "academic_retskew",
    "theme": ["volatility"],
    "formula_latex": "rolling_skew(returns, 61)",
    "columns_required": ["close"],
    "min_warmup_bars": 62,
    "frequency": ["1D", "1H"],
    "universe": ["any"],
}


def compute(panel: dict) -> pd.DataFrame:
    close = panel["close"]
    rets = close.pct_change()
    return rets.rolling(window=61, min_periods=30).skew()
