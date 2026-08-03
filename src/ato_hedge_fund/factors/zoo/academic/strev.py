# Academic: Short-term reversal (21-bar)
# formula: -ts_mean(returns, 21)

from __future__ import annotations
import pandas as pd
from ato_hedge_fund.factors.base import ts_mean

__factor_meta__ = {
    "id": "academic_strev",
    "theme": ["reversal"],
    "formula_latex": "-ts_mean(returns, 21)",
    "columns_required": ["close"],
    "min_warmup_bars": 22,
    "frequency": ["1D", "1H", "15m", "5m"],
    "universe": ["any"],
    "notes": "Short-term reversal: stocks that dropped recently tend to bounce",
}


def compute(panel: dict) -> pd.DataFrame:
    close = panel["close"]
    rets = close.pct_change()
    return -ts_mean(rets, 21)
