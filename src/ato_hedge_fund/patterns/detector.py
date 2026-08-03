"""Pattern Detector — ICT/SMC pattern recognition engine.

Adapted from ATO's patterns.py. Registry-driven: pattern functions are
registered by name and detected on indicator-enriched DataFrames.

Pattern functions expect prerequisite indicator columns already exist.
Use IndicatorLibrary.compute_all() first.

Usage:
    df = IndicatorLibrary.compute_all(df, ["swing_points", "fvg", "stochastic_14_3"])
    df = PatternDetector.detect_all(df, ["liquidity_sweep_with_confirm", "stochastic_divergence"])
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class PatternDetector:
    """Registry-driven pattern detection engine."""

    _registry: dict[str, str] = {}  # name -> method_name

    @classmethod
    def detect_all(cls, df: pd.DataFrame, pattern_list: list[str]) -> pd.DataFrame:
        """Detect multiple patterns on a DataFrame."""
        df = df.copy()
        for name in pattern_list:
            if name in cls._registry:
                method = getattr(cls, cls._registry[name])
                df = method(df)
            else:
                raise ValueError(f"Unknown pattern: {name}. Available: {list(cls._registry.keys())}")
        return df

    @classmethod
    def available(cls) -> list[str]:
        return sorted(cls._registry.keys())

    # ── ICT/SMC Patterns ────────────────────────────────────────────

    @classmethod
    def detect_liquidity_sweep(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Liquidity sweep with confirmation.

        A liquidity sweep occurs when price briefly exceeds a previous swing
        high/low (taking liquidity) and then reverses. This pattern requires:
        1. Swing points to be computed
        2. Price wicks above swing high (bearish sweep) or below swing low (bullish sweep)
        3. Close back inside the range
        """
        if "is_swing_high" not in df.columns:
            from ato_hedge_fund.patterns.indicators import IndicatorLibrary
            df = IndicatorLibrary.compute_swing_points(df)

        df["liq_sweep_bull"] = False
        df["liq_sweep_bear"] = False
        df["liq_sweep_level"] = np.nan

        for i in range(5, len(df)):
            # Look for recent swing low that price sweeps below then closes above
            recent_swing_lows = df[df["is_swing_low"]].iloc[max(0, i-20):i]
            if len(recent_swing_lows) > 0:
                last_swing_low = recent_swing_lows["swing_low_price"].iloc[-1]
                # Sweep: low goes below swing low, but close is above
                if (df["low"].iloc[i] < last_swing_low and
                    df["close"].iloc[i] > last_swing_low):
                    df.iloc[i, df.columns.get_loc("liq_sweep_bull")] = True
                    df.iloc[i, df.columns.get_loc("liq_sweep_level")] = last_swing_low

            # Look for recent swing high that price sweeps above then closes below
            recent_swing_highs = df[df["is_swing_high"]].iloc[max(0, i-20):i]
            if len(recent_swing_highs) > 0:
                last_swing_high = recent_swing_highs["swing_high_price"].iloc[-1]
                # Sweep: high goes above swing high, but close is below
                if (df["high"].iloc[i] > last_swing_high and
                    df["close"].iloc[i] < last_swing_high):
                    df.iloc[i, df.columns.get_loc("liq_sweep_bear")] = True
                    df.iloc[i, df.columns.get_loc("liq_sweep_level")] = last_swing_high

        return df

    @classmethod
    def detect_sfp(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Swing Failure Pattern (SFP).

        Similar to liquidity sweep but specifically looks for a failed test of
        a prior swing level. Price makes a new high/low but immediately rejects.
        """
        if "is_swing_high" not in df.columns:
            from ato_hedge_fund.patterns.indicators import IndicatorLibrary
            df = IndicatorLibrary.compute_swing_points(df)

        df["sfp_bull"] = False
        df["sfp_bear"] = False
        df["sfp_level"] = np.nan

        for i in range(3, len(df)):
            recent_swing_lows = df[df["is_swing_low"]].iloc[max(0, i-15):i]
            if len(recent_swing_lows) > 0:
                last_swing_low = recent_swing_lows["swing_low_price"].iloc[-1]
                # SFP bull: wick below swing low, close above, and next bar confirms
                if i + 1 < len(df):
                    if (df["low"].iloc[i] < last_swing_low and
                        df["close"].iloc[i] > last_swing_low and
                        df["close"].iloc[i + 1] > df["close"].iloc[i]):
                        df.iloc[i, df.columns.get_loc("sfp_bull")] = True
                        df.iloc[i, df.columns.get_loc("sfp_level")] = last_swing_low

            recent_swing_highs = df[df["is_swing_high"]].iloc[max(0, i-15):i]
            if len(recent_swing_highs) > 0:
                last_swing_high = recent_swing_highs["swing_high_price"].iloc[-1]
                if i + 1 < len(df):
                    if (df["high"].iloc[i] > last_swing_high and
                        df["close"].iloc[i] < last_swing_high and
                        df["close"].iloc[i + 1] < df["close"].iloc[i]):
                        df.iloc[i, df.columns.get_loc("sfp_bear")] = True
                        df.iloc[i, df.columns.get_loc("sfp_level")] = last_swing_high

        return df

    @classmethod
    def detect_fvg_retest(cls, df: pd.DataFrame) -> pd.DataFrame:
        """FVG retest entry — price returns to fill a Fair Value Gap.

        Bullish: price dips into bullish FVG zone and rejects (closes above)
        Bearish: price rallies into bearish FVG zone and rejects (closes below)
        """
        if "fvg_bull" not in df.columns:
            from ato_hedge_fund.patterns.indicators import IndicatorLibrary
            df = IndicatorLibrary.compute_fvg(df)

        df["fvg_retest_bull"] = False
        df["fvg_retest_bear"] = False
        df["fvg_retest_price"] = np.nan

        # Track unfilled FVGs
        unfilled_bull = []  # list of (index, bottom, top)
        unfilled_bear = []

        for i in range(len(df)):
            # Register new FVGs
            if df["fvg_bull"].iloc[i]:
                unfilled_bull.append((i, df["fvg_bottom"].iloc[i], df["fvg_top"].iloc[i]))
            if df["fvg_bear"].iloc[i]:
                unfilled_bear.append((i, df["fvg_bottom"].iloc[i], df["fvg_top"].iloc[i]))

            # Check for retest of bullish FVG
            still_bull = []
            for idx, bottom, top in unfilled_bull:
                if df["low"].iloc[i] <= top and df["close"].iloc[i] > top:
                    # Retested and rejected from FVG
                    df.iloc[i, df.columns.get_loc("fvg_retest_bull")] = True
                    df.iloc[i, df.columns.get_loc("fvg_retest_price")] = (bottom + top) / 2
                    # FVG is now filled, don't keep tracking
                elif df["close"].iloc[i] < bottom:
                    # Price closed below FVG — invalidated
                    pass
                else:
                    still_bull.append((idx, bottom, top))
            unfilled_bull = still_bull

            # Check for retest of bearish FVG
            still_bear = []
            for idx, bottom, top in unfilled_bear:
                if df["high"].iloc[i] >= bottom and df["close"].iloc[i] < bottom:
                    df.iloc[i, df.columns.get_loc("fvg_retest_bear")] = True
                    df.iloc[i, df.columns.get_loc("fvg_retest_price")] = (bottom + top) / 2
                elif df["close"].iloc[i] > top:
                    pass  # invalidated
                else:
                    still_bear.append((idx, bottom, top))
            unfilled_bear = still_bear

        return df

    @classmethod
    def detect_ob_retest(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Order Block retest entry — price returns to an OB zone.

        Bullish: price dips into bullish OB and rejects
        Bearish: price rallies into bearish OB and rejects
        """
        if "ob_bull" not in df.columns:
            from ato_hedge_fund.patterns.indicators import IndicatorLibrary
            df = IndicatorLibrary.compute_order_blocks(df)

        df["ob_retest_bull"] = False
        df["ob_retest_bear"] = False
        df["ob_retest_price"] = np.nan

        # Track recent OBs
        recent_bull_obs = []
        recent_bear_obs = []

        for i in range(len(df)):
            if df["ob_bull"].iloc[i]:
                recent_bull_obs.append((i, df["ob_bottom"].iloc[i], df["ob_top"].iloc[i]))
            if df["ob_bear"].iloc[i]:
                recent_bear_obs.append((i, df["ob_bottom"].iloc[i], df["ob_top"].iloc[i]))

            # Check retest of bullish OB (within next 20 bars)
            for idx, bottom, top in recent_bull_obs[-5:]:
                if i > idx and i - idx <= 20:
                    if (df["low"].iloc[i] <= top and
                        df["close"].iloc[i] > (bottom + top) / 2):
                        df.iloc[i, df.columns.get_loc("ob_retest_bull")] = True
                        df.iloc[i, df.columns.get_loc("ob_retest_price")] = (bottom + top) / 2

            for idx, bottom, top in recent_bear_obs[-5:]:
                if i > idx and i - idx <= 20:
                    if (df["high"].iloc[i] >= bottom and
                        df["close"].iloc[i] < (bottom + top) / 2):
                        df.iloc[i, df.columns.get_loc("ob_retest_bear")] = True
                        df.iloc[i, df.columns.get_loc("ob_retest_price")] = (bottom + top) / 2

        return df

    @classmethod
    def detect_breaker_retest(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Breaker block retest entry — price returns to a breaker level."""
        if "breaker_bull" not in df.columns:
            from ato_hedge_fund.patterns.indicators import IndicatorLibrary
            df = IndicatorLibrary.compute_breakers(df)

        df["breaker_retest_bull"] = False
        df["breaker_retest_bear"] = False
        df["breaker_retest_price"] = np.nan

        recent_breaker_bull = []
        recent_breaker_bear = []

        for i in range(len(df)):
            if df["breaker_bull"].iloc[i]:
                recent_breaker_bull.append((i, df["breaker_price"].iloc[i]))
            if df["breaker_bear"].iloc[i]:
                recent_breaker_bear.append((i, df["breaker_price"].iloc[i]))

            for idx, price in recent_breaker_bull[-5:]:
                if i > idx and i - idx <= 15:
                    if (abs(df["low"].iloc[i] - price) / price < 0.001 and
                        df["close"].iloc[i] > price):
                        df.iloc[i, df.columns.get_loc("breaker_retest_bull")] = True
                        df.iloc[i, df.columns.get_loc("breaker_retest_price")] = price

            for idx, price in recent_breaker_bear[-5:]:
                if i > idx and i - idx <= 15:
                    if (abs(df["high"].iloc[i] - price) / price < 0.001 and
                        df["close"].iloc[i] < price):
                        df.iloc[i, df.columns.get_loc("breaker_retest_bear")] = True
                        df.iloc[i, df.columns.get_loc("breaker_retest_price")] = price

        return df

    @classmethod
    def detect_stoch_divergence(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Stochastic divergence — price makes new low but stochastic doesn't.

        Bullish: price makes lower low, stochastic makes higher low
        Bearish: price makes higher high, stochastic makes lower high
        """
        if "stoch_k_14" not in df.columns:
            from ato_hedge_fund.patterns.indicators import IndicatorLibrary
            df = IndicatorLibrary.compute_stochastic(df)

        df["stoch_div_bull"] = False
        df["stoch_div_bear"] = False

        if "is_swing_low" not in df.columns:
            from ato_hedge_fund.patterns.indicators import IndicatorLibrary
            df = IndicatorLibrary.compute_swing_points(df)

        swing_lows = df[df["is_swing_low"]].index.tolist()
        swing_highs = df[df["is_swing_high"]].index.tolist()

        # Bullish divergence: consecutive swing lows
        for j in range(1, len(swing_lows)):
            idx1 = swing_lows[j - 1]
            idx2 = swing_lows[j]

            price1 = df.loc[idx1, "swing_low_price"]
            price2 = df.loc[idx2, "swing_low_price"]
            stoch1 = df.loc[idx1, "stoch_k_14"]
            stoch2 = df.loc[idx2, "stoch_k_14"]

            if price2 < price1 and stoch2 > stoch1:
                df.loc[idx2, "stoch_div_bull"] = True

        # Bearish divergence: consecutive swing highs
        for j in range(1, len(swing_highs)):
            idx1 = swing_highs[j - 1]
            idx2 = swing_highs[j]

            price1 = df.loc[idx1, "swing_high_price"]
            price2 = df.loc[idx2, "swing_high_price"]
            stoch1 = df.loc[idx1, "stoch_k_14"]
            stoch2 = df.loc[idx2, "stoch_k_14"]

            if price2 > price1 and stoch2 < stoch1:
                df.loc[idx2, "stoch_div_bear"] = True

        return df

    @classmethod
    def detect_void_rejection(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Liquidity void rejection — price enters a void (imbalance) and rejects.

        A liquidity void is a large move with little to no trading (gap).
        Rejection = price returns to the void area and reverses.
        """
        if "fvg_bull" not in df.columns:
            from ato_hedge_fund.patterns.indicators import IndicatorLibrary
            df = IndicatorLibrary.compute_fvg(df)

        df["void_rejection_bull"] = False
        df["void_rejection_bear"] = False

        # A void is a large FVG — filter by gap size relative to ATR
        if "atr_14" not in df.columns:
            from ato_hedge_fund.patterns.indicators import IndicatorLibrary
            df = IndicatorLibrary.compute_atr(df)

        for i in range(len(df)):
            if df["fvg_bull"].iloc[i]:
                gap_size = df["fvg_top"].iloc[i] - df["fvg_bottom"].iloc[i]
                atr = df["atr_14"].iloc[i]
                if not np.isnan(atr) and atr > 0 and gap_size > 1.5 * atr:
                    # Large void — check for rejection in next bars
                    for j in range(i + 1, min(i + 10, len(df))):
                        if df["low"].iloc[j] <= df["fvg_top"].iloc[i]:
                            if df["close"].iloc[j] > df["fvg_top"].iloc[i]:
                                df.iloc[j, df.columns.get_loc("void_rejection_bull")] = True
                                break

            if df["fvg_bear"].iloc[i]:
                gap_size = df["fvg_top"].iloc[i] - df["fvg_bottom"].iloc[i]
                atr = df["atr_14"].iloc[i]
                if not np.isnan(atr) and atr > 0 and gap_size > 1.5 * atr:
                    for j in range(i + 1, min(i + 10, len(df))):
                        if df["high"].iloc[j] >= df["fvg_bottom"].iloc[i]:
                            if df["close"].iloc[j] < df["fvg_bottom"].iloc[i]:
                                df.iloc[j, df.columns.get_loc("void_rejection_bear")] = True
                                break

        return df
PatternDetector._registry["liquidity_sweep_with_confirm"] = "detect_liquidity_sweep"
PatternDetector._registry["swing_failure_pattern"] = "detect_sfp"
PatternDetector._registry["fvg_retest_entry"] = "detect_fvg_retest"
PatternDetector._registry["ob_retest_entry"] = "detect_ob_retest"
PatternDetector._registry["breaker_retest_entry"] = "detect_breaker_retest"
PatternDetector._registry["stochastic_divergence"] = "detect_stoch_divergence"
PatternDetector._registry["void_rejection"] = "detect_void_rejection"
