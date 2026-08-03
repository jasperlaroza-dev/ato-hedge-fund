# Academic: Carhart momentum (252-bar)
# Classic momentum factor: cumulative return over past year excluding most recent month

from __future__ import annotations
import pandas as pd
from ato_hedge_fund.factors.base import delta, safe_div

__factor_meta__ = {
    "id": "academic_carhart_mom",
    "theme": ["momentum"],
    "formula_latex": "(close_{t-21} - close_{t-252}) / close_{t-252}",
    "columns_required": ["close"],
    "min_warmup_bars": 253,
    "frequency": ["1D", "1H"],
    "universe": ["any"],
    "notes": "12-1 momentum: past 12 months excluding most recent 1 month",
}


def compute(panel: dict) -> pd.DataFrame:
    close = panel["close"]
    # Return from 252 bars ago to 21 bars ago (skip recent month)
    past_year = close.shift(252)
    recent_month = close.shift(21)
    return safe_div(recent_month - past_year, past_year)
