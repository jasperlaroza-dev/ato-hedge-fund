# Qlib158 BETA10: 10-bar price momentum
# formula: (close_t - close_{t-10}) / (10 * close)

from __future__ import annotations
import pandas as pd
from ato_hedge_fund.factors.base import safe_div, delta

__factor_meta__ = {
    "id": "qlib158_beta10",
    "theme": ["momentum"],
    "formula_latex": "(close_t - close_{t-10}) / (10 * close)",
    "columns_required": ["close"],
    "min_warmup_bars": 11,
    "frequency": ["1D", "1H", "15m", "5m"],
    "universe": ["any"],
}


def compute(panel: dict) -> pd.DataFrame:
    c = panel["close"]
    return safe_div(delta(c, 10), c) / 10.0
