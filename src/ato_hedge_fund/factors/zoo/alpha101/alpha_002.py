# Alpha #2 - Momentum reversal: -delta(close, 2) / close
# Works on single instrument time-series directly (no cross-section needed)

from __future__ import annotations
import pandas as pd
from ato_hedge_fund.factors.base import delta, safe_div

__factor_meta__ = {
    "id": "alpha101_002",
    "theme": ["reversal", "momentum"],
    "formula_latex": "-delta(close, 2) / close",
    "columns_required": ["close"],
    "min_warmup_bars": 3,
    "frequency": ["1D", "1H", "15m", "5m"],
    "universe": ["any"],
    "notes": "Short-term reversal: 2-bar price change normalized",
}


def compute(panel: dict) -> pd.DataFrame:
    close = panel["close"]
    return -safe_div(delta(close, 2), close)
