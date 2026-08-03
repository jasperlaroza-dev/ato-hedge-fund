# Alpha #1 - Returns conditional momentum (adapted for time-series)
# Original: rank(ts_argmax(SignedPower((returns<0)?stddev(returns,20):close, 2.), 5)) - 0.5
# Adapted: ts_rank(ts_argmax(SignedPower((returns<0)?stddev(returns,20):close, 2.), 5)) - 0.5

from __future__ import annotations
import pandas as pd
from ato_hedge_fund.factors.base import (
    ts_rank, ts_argmax, ts_std, signed_power,
)

__factor_meta__ = {
    "id": "alpha101_001",
    "theme": ["reversal", "volatility"],
    "formula_latex": "ts_rank(ts_argmax(SignedPower((returns<0)?stddev(returns,20):close, 2.), 5)) - 0.5",
    "columns_required": ["close"],
    "min_warmup_bars": 25,
    "frequency": ["1D", "1H", "15m", "5m"],
    "universe": ["any"],
    "notes": "Adapted from Kakushadze Alpha #1 - cross-sectional rank replaced with ts_rank",
}


def compute(panel: dict) -> pd.DataFrame:
    close = panel["close"]
    rets = close.pct_change()
    cond = (rets < 0).astype(float)
    x = ts_std(rets, 20) * cond + close * (1.0 - cond)
    out = ts_rank(ts_argmax(signed_power(x, 2.0), 5), 20) - 0.5
    return out