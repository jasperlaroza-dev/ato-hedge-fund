# Qlib158 BETA20: 20-bar price momentum

from __future__ import annotations
import pandas as pd
from ato_hedge_fund.factors.base import safe_div, delta

__factor_meta__ = {
    "id": "qlib158_beta20",
    "theme": ["momentum"],
    "formula_latex": "(close_t - close_{t-20}) / (20 * close)",
    "columns_required": ["close"],
    "min_warmup_bars": 21,
    "frequency": ["1D", "1H", "15m", "5m"],
    "universe": ["any"],
}


def compute(panel: dict) -> pd.DataFrame:
    c = panel["close"]
    return safe_div(delta(c, 20), c) / 20.0
