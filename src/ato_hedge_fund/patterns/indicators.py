"""Technical indicator library for ATO Hedge Fund.

Adapted from ATO's indicators.py. Registry-driven: indicators are
registered by name and computed on demand.

Usage:
    df = IndicatorLibrary.compute_all(df, ["ema_21", "rsi_14", "atr_14"])
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd


class IndicatorLibrary:
    """Registry-driven indicator computation."""

    _registry: dict[str, str] = {}  # name -> method_name

    @classmethod
    def register(cls, name: str) -> Callable:
        """Decorator to register an indicator method."""
        def decorator(method: Callable) -> Callable:
            cls._registry[name] = method.__name__
            return method
        return decorator

    @classmethod
    def compute_all(cls, df: pd.DataFrame, indicator_list: list[str]) -> pd.DataFrame:
        """Compute multiple indicators on a DataFrame."""
        df = df.copy()
        for name in indicator_list:
            df = cls.compute_one(df, name)
        return df

    @classmethod
    def compute_one(cls, df: pd.DataFrame, name: str, **kwargs) -> pd.DataFrame:
        """Compute a single indicator by name."""
        if name not in cls._registry:
            raise ValueError(f"Unknown indicator: {name}. Available: {list(cls._registry.keys())}")
        method_name = cls._registry[name]
        method = getattr(cls, method_name)
        return method.__func__(cls, df, **kwargs)

    @classmethod
    def available(cls) -> list[str]:
        return sorted(cls._registry.keys())

    # ── Moving Averages ──────────────────────────────────────────────

    @classmethod
    def compute_ema(cls, df: pd.DataFrame, period: int = 21) -> pd.DataFrame:
        """Exponential Moving Average."""
        df[f"ema_{period}"] = df["close"].ewm(span=period, adjust=False).mean()
        return df
    _registry["ema"] = "compute_ema"

    @classmethod
    def compute_sma(cls, df: pd.DataFrame, period: int = 50) -> pd.DataFrame:
        """Simple Moving Average."""
        df[f"sma_{period}"] = df["close"].rolling(window=period).mean()
        return df
    _registry["sma"] = "compute_sma"

    @classmethod
    def compute_vwap(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Volume Weighted Average Price."""
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        vol = df["volume"].replace(0, np.nan)
        cum_vp = (typical_price * vol).cumsum()
        cum_v = vol.cumsum()
        df["vwap"] = cum_vp / cum_v
        return df
    _registry["vwap"] = "compute_vwap"

    # ── Oscillators ──────────────────────────────────────────────────

    @classmethod
    def compute_rsi(cls, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Relative Strength Index."""
        delta = df["close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        df[f"rsi_{period}"] = 100 - (100 / (1 + rs))
        df[f"rsi_{period}"] = df[f"rsi_{period}"].fillna(50)
        return df
    _registry["rsi"] = "compute_rsi"

    @classmethod
    def compute_stochastic(cls, df: pd.DataFrame, k: int = 14, d: int = 3) -> pd.DataFrame:
        """Stochastic Oscillator."""
        low_k = df["low"].rolling(window=k).min()
        high_k = df["high"].rolling(window=k).max()
        denom = (high_k - low_k).replace(0, np.nan)
        df[f"stoch_k_{k}"] = 100 * (df["close"] - low_k) / denom
        df[f"stoch_d_{k}"] = df[f"stoch_k_{k}"].rolling(window=d).mean()
        df[f"stoch_k_{k}"] = df[f"stoch_k_{k}"].fillna(50)
        df[f"stoch_d_{k}"] = df[f"stoch_d_{k}"].fillna(50)
        return df
    _registry["stochastic"] = "compute_stochastic"

    # ── Volatility ───────────────────────────────────────────────────

    @classmethod
    def compute_atr(cls, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Average True Range."""
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift()).abs()
        low_close = (df["low"] - df["close"].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df[f"atr_{period}"] = tr.ewm(span=period, adjust=False).mean()
        return df
    _registry["atr"] = "compute_atr"

    @classmethod
    def compute_adx(cls, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Average Directional Index."""
        high_diff = df["high"].diff()
        low_diff = -df["low"].diff()

        plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
        minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)

        atr = (df["high"] - df["low"]).rolling(window=period).mean()
        atr = atr.replace(0, np.nan)

        plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        df[f"adx_{period}"] = dx.rolling(window=period).mean().fillna(0)
        df[f"+di_{period}"] = plus_di.fillna(0)
        df[f"-di_{period}"] = minus_di.fillna(0)
        return df
    _registry["adx"] = "compute_adx"

    # ── ICT/SMC Structural Indicators ───────────────────────────────

    @classmethod
    def compute_swing_points(cls, df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
        """Identify swing highs and lows (pivot points)."""
        df["is_swing_high"] = False
        df["is_swing_low"] = False
        df["swing_high_price"] = np.nan
        df["swing_low_price"] = np.nan

        for i in range(lookback, len(df) - lookback):
            window_high = df["high"].iloc[i - lookback : i + lookback + 1]
            window_low = df["low"].iloc[i - lookback : i + lookback + 1]

            if df["high"].iloc[i] == window_high.max():
                df.iloc[i, df.columns.get_loc("is_swing_high")] = True
                df.iloc[i, df.columns.get_loc("swing_high_price")] = df["high"].iloc[i]

            if df["low"].iloc[i] == window_low.min():
                df.iloc[i, df.columns.get_loc("is_swing_low")] = True
                df.iloc[i, df.columns.get_loc("swing_low_price")] = df["low"].iloc[i]

        return df
    _registry["swing_points"] = "compute_swing_points"

    @classmethod
    def compute_fvg(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Fair Value Gap (FVG) detection."""
        df["fvg_bull"] = False
        df["fvg_bear"] = False
        df["fvg_top"] = np.nan
        df["fvg_bottom"] = np.nan
        df["fvg_midpoint"] = np.nan

        for i in range(1, len(df) - 1):
            if df["high"].iloc[i - 1] < df["low"].iloc[i + 1]:
                df.iloc[i, df.columns.get_loc("fvg_bull")] = True
                bottom = df["high"].iloc[i - 1]
                top = df["low"].iloc[i + 1]
                df.iloc[i, df.columns.get_loc("fvg_bottom")] = bottom
                df.iloc[i, df.columns.get_loc("fvg_top")] = top
                df.iloc[i, df.columns.get_loc("fvg_midpoint")] = (bottom + top) / 2

            if df["low"].iloc[i - 1] > df["high"].iloc[i + 1]:
                df.iloc[i, df.columns.get_loc("fvg_bear")] = True
                top = df["low"].iloc[i - 1]
                bottom = df["high"].iloc[i + 1]
                df.iloc[i, df.columns.get_loc("fvg_bottom")] = bottom
                df.iloc[i, df.columns.get_loc("fvg_top")] = top
                df.iloc[i, df.columns.get_loc("fvg_midpoint")] = (bottom + top) / 2

        return df
    _registry["fvg"] = "compute_fvg"

    @classmethod
    def compute_order_blocks(cls, df: pd.DataFrame, lookback: int = 10) -> pd.DataFrame:
        """Order Block (OB) detection."""
        df["ob_bull"] = False
        df["ob_bear"] = False
        df["ob_top"] = np.nan
        df["ob_bottom"] = np.nan
        df["ob_midpoint"] = np.nan

        for i in range(lookback, len(df) - 1):
            if df["close"].iloc[i] < df["open"].iloc[i]:
                future_move = df["close"].iloc[i + 1] - df["close"].iloc[i]
                if future_move > 0:
                    df.iloc[i, df.columns.get_loc("ob_bull")] = True
                    df.iloc[i, df.columns.get_loc("ob_top")] = df["high"].iloc[i]
                    df.iloc[i, df.columns.get_loc("ob_bottom")] = df["low"].iloc[i]
                    df.iloc[i, df.columns.get_loc("ob_midpoint")] = (df["high"].iloc[i] + df["low"].iloc[i]) / 2

            if df["close"].iloc[i] > df["open"].iloc[i]:
                future_move = df["close"].iloc[i + 1] - df["close"].iloc[i]
                if future_move < 0:
                    df.iloc[i, df.columns.get_loc("ob_bear")] = True
                    df.iloc[i, df.columns.get_loc("ob_top")] = df["high"].iloc[i]
                    df.iloc[i, df.columns.get_loc("ob_bottom")] = df["low"].iloc[i]
                    df.iloc[i, df.columns.get_loc("ob_midpoint")] = (df["high"].iloc[i] + df["low"].iloc[i]) / 2

        return df
    _registry["order_blocks"] = "compute_order_blocks"

    @classmethod
    def compute_breakers(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Breaker Block detection."""
        df["breaker_bull"] = False
        df["breaker_bear"] = False
        df["breaker_price"] = np.nan

        if "swing_high_price" not in df.columns:
            df = cls.compute_swing_points(df)

        for i in range(2, len(df) - 1):
            if df["is_swing_high"].iloc[i - 2]:
                if df["close"].iloc[i - 1] > df["swing_high_price"].iloc[i - 2]:
                    if df["low"].iloc[i] <= df["swing_high_price"].iloc[i - 2]:
                        df.iloc[i, df.columns.get_loc("breaker_bull")] = True
                        df.iloc[i, df.columns.get_loc("breaker_price")] = df["swing_high_price"].iloc[i - 2]

            if df["is_swing_low"].iloc[i - 2]:
                if df["close"].iloc[i - 1] < df["swing_low_price"].iloc[i - 2]:
                    if df["high"].iloc[i] >= df["swing_low_price"].iloc[i - 2]:
                        df.iloc[i, df.columns.get_loc("breaker_bear")] = True
                        df.iloc[i, df.columns.get_loc("breaker_price")] = df["swing_low_price"].iloc[i - 2]

        return df
    _registry["breakers"] = "compute_breakers"

    @classmethod
    def compute_bos(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Break of Structure detection."""
        df["bos_bull"] = False
        df["bos_bear"] = False

        if "is_swing_high" not in df.columns:
            df = cls.compute_swing_points(df)

        last_swing_high = np.nan
        last_swing_low = np.nan

        for i in range(len(df)):
            if df["is_swing_high"].iloc[i]:
                last_swing_high = df["swing_high_price"].iloc[i]
            if df["is_swing_low"].iloc[i]:
                last_swing_low = df["swing_low_price"].iloc[i]

            if not np.isnan(last_swing_high) and df["close"].iloc[i] > last_swing_high:
                df.iloc[i, df.columns.get_loc("bos_bull")] = True

            if not np.isnan(last_swing_low) and df["close"].iloc[i] < last_swing_low:
                df.iloc[i, df.columns.get_loc("bos_bear")] = True

        return df
    _registry["bos"] = "compute_bos"

    @classmethod
    def compute_sessions(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Tag trading sessions (London, New York, Asian, Sydney)."""
        if not isinstance(df.index, pd.DatetimeIndex):
            return df

        hour = df.index.hour

        df["session_london"] = (hour >= 7) & (hour < 16)
        df["session_ny"] = (hour >= 12) & (hour < 21)
        df["session_asian"] = (hour >= 0) & (hour < 9)
        df["session_sydney"] = (hour >= 21) | (hour < 6)
        df["session_london_ny_overlap"] = df["session_london"] & df["session_ny"]

        return df
    _registry["sessions"] = "compute_sessions"