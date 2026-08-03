# Academic: 52-week high indicator (adapted for intraday: 250-bar high)
# formula: close / ts_max(close, 250)

from __future__ import annotations
import pandas as pd
from ato_hedge_fund.factors.base import ts_max, safe_div

__factor_meta__ = {
    "id": "academic_high52w",
    "theme": ["momentum"],
    "formula_latex": "close / ts_max(close, 250)",
    "columns_required": ["close"],
    "min_warmup_bars": 251,
    "frequency": ["1D", "1H"],
    "universe": ["any"],
    "notes": "Proximity to high: 1.0 = at high, <1.0 = below high. Adapted: 250-bar window for intraday.",
}


def compute(panel: dict) -> pd.DataFrame:
    close = panel["close"]
    return safe_div(close, ts_max(close, 250))
