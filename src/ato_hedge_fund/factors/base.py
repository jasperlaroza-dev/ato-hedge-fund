"""Factor zoo base operators — time-series only (no cross-sectional).

Adapted from Vibe-Trading's factors/base.py. Key adaptation:
- Removed cross-sectional operators (rank, scale) that need multiple instruments
- Replaced with time-series equivalents (ts_rank) for single-instrument use
- All operators work on single-instrument DataFrames (index=time, 1 column)
or wide DataFrames (index=time, columns=instruments) for multi-asset use

NaN policy: every operator propagates NaN; no silent fillna(0).
Lookahead ban: delta(df, d) requires d >= 1; no negative shifts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd


# ── Optional bottleneck acceleration ──────────────────────────────

try:
    import bottleneck as _bn
    HAS_BOTTLENECK = True
except ImportError:
    HAS_BOTTLENECK = False
    _bn = None

from numpy.lib.stride_tricks import sliding_window_view


# ── Factor metadata ───────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class FactorMeta:
    """Metadata for a registered factor."""
    id: str
    zoo: str               # alpha101 | gtja191 | qlib158 | academic
    theme: list[str] = field(default_factory=list)
    formula_latex: str = ""
    columns_required: list[str] = field(default_factory=list)
    min_warmup_bars: int = 25
    frequency: list[str] = field(default_factory=lambda: ["1D"])
    universe: list[str] = field(default_factory=lambda: ["any"])
    notes: str = ""


class FactorCompute(Protocol):
    """Protocol every factor compute function satisfies."""
    def __call__(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame: ...


# ── Time-series operators (intra-instrument) ───────────────────────

def ts_rank(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling rank of last value within n-window, per column.

    Returns percentile rank (0-1) of the last value in the rolling window.
    """
    arr = df.values.astype(float)
    if HAS_BOTTLENECK:
        result = _bn.move_rank(arr, window=n, min_count=1, axis=0)
        return pd.DataFrame(result, index=df.index, columns=df.columns)

    # Fallback: numpy sliding window
    result = np.full_like(arr, np.nan)
    for col in range(arr.shape[1]):
        for i in range(n - 1, arr.shape[0]):
            window = arr[i - n + 1 : i + 1, col]
            valid = window[~np.isnan(window)]
            if len(valid) > 0:
                result[i, col] = (valid < arr[i, col]).sum() / len(valid)
    return pd.DataFrame(result, index=df.index, columns=df.columns)


def ts_mean(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling mean over n bars, per column."""
    if HAS_BOTTLENECK:
        result = _bn.move_mean(df.values.astype(float), window=n, min_count=1, axis=0)
        return pd.DataFrame(result, index=df.index, columns=df.columns)
    return df.rolling(window=n, min_periods=1).mean()


def ts_std(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling standard deviation over n bars, per column."""
    return df.rolling(window=n, min_periods=2).std()


def ts_max(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling max over n bars."""
    if HAS_BOTTLENECK:
        result = _bn.move_max(df.values.astype(float), window=n, min_count=1, axis=0)
        return pd.DataFrame(result, index=df.index, columns=df.columns)
    return df.rolling(window=n, min_periods=1).max()


def ts_min(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling min over n bars."""
    if HAS_BOTTLENECK:
        result = _bn.move_min(df.values.astype(float), window=n, min_count=1, axis=0)
        return pd.DataFrame(result, index=df.index, columns=df.columns)
    return df.rolling(window=n, min_periods=1).min()


def ts_argmax(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling argmax (position of max) over n bars, per column.
    Returns the number of bars since the max value in the window.
    """
    arr = df.values.astype(float)
    result = np.full_like(arr, np.nan)
    for col in range(arr.shape[1]):
        for i in range(n - 1, arr.shape[0]):
            window = arr[i - n + 1 : i + 1, col]
            valid = ~np.isnan(window)
            if valid.any():
                idx = np.where(valid, window, -np.inf).argmax()
                result[i, col] = (n - 1) - idx  # bars since max
    return pd.DataFrame(result, index=df.index, columns=df.columns)


def ts_argmin(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling argmin (position of min) over n bars, per column."""
    arr = df.values.astype(float)
    result = np.full_like(arr, np.nan)
    for col in range(arr.shape[1]):
        for i in range(n - 1, arr.shape[0]):
            window = arr[i - n + 1 : i + 1, col]
            valid = ~np.isnan(window)
            if valid.any():
                idx = np.where(valid, window, np.inf).argmin()
                result[i, col] = (n - 1) - idx
    return pd.DataFrame(result, index=df.index, columns=df.columns)


def ts_corr(df1: pd.DataFrame, df2: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling Pearson correlation between two series over n bars."""
    return df1.rolling(window=n, min_periods=2).corr(df2)


def ts_cov(df1: pd.DataFrame, df2: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling covariance between two series over n bars."""
    return df1.rolling(window=n, min_periods=2).cov(df2)


# ── Transform operators ───────────────────────────────────────────

def delta(df: pd.DataFrame, d: int = 1) -> pd.DataFrame:
    """Difference: df[t] - df[t-d]. Requires d >= 1 (no lookahead)."""
    assert d >= 1, f"delta requires d >= 1, got {d}"
    return df.diff(periods=d)


def safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Safe division: NaN where denominator is 0, never inf."""
    b_safe = b.where(b.abs() > 1e-12, np.nan)
    return a / b_safe


def signed_power(df: pd.DataFrame, exp: float) -> pd.DataFrame:
    """Signed power: sign(x) * |x|^exp."""
    return np.sign(df) * (df.abs() ** exp)


def decay_linear(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Linearly-weighted moving average over n bars (recent bars weighted more)."""
    weights = np.arange(1, n + 1, dtype=float)
    weights = weights / weights.sum()

    arr = df.values.astype(float)
    result = np.full_like(arr, np.nan)
    for col in range(arr.shape[1]):
        for i in range(n - 1, arr.shape[0]):
            window = arr[i - n + 1 : i + 1, col]
            mask = ~np.isnan(window)
            if mask.sum() > 0:
                result[i, col] = np.sum(window[mask] * weights[mask[-len(window):]])
    return pd.DataFrame(result, index=df.index, columns=df.columns)


def returns(df: pd.DataFrame) -> pd.DataFrame:
    """Simple returns: pct_change of close."""
    return df.pct_change()
