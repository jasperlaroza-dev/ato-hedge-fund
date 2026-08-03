"""Tests for the pattern detection layer."""

import pytest
import numpy as np
import pandas as pd

from ato_hedge_fund.patterns import IndicatorLibrary, PatternDetector


def _make_ohlcv(n=200, seed=42):
    """Generate synthetic OHLCV data."""
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="15min")
    close = 1.1000 + np.cumsum(np.random.randn(n) * 0.0005)
    high = close + np.abs(np.random.randn(n) * 0.0003)
    low = close - np.abs(np.random.randn(n) * 0.0003)
    open_ = close + np.random.randn(n) * 0.0002
    volume = np.random.randint(100, 10000, n).astype(float)
    return pd.DataFrame({
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    }, index=dates)


class TestIndicatorLibrary:
    def test_compute_ema(self):
        df = _make_ohlcv(50)
        df = IndicatorLibrary.compute_ema(df, period=21)
        assert f"ema_21" in df.columns
        assert not df["ema_21"].isna().all()

    def test_compute_rsi(self):
        df = _make_ohlcv(50)
        df = IndicatorLibrary.compute_rsi(df, period=14)
        assert "rsi_14" in df.columns
        assert df["rsi_14"].between(0, 100).all()

    def test_compute_atr(self):
        df = _make_ohlcv(50)
        df = IndicatorLibrary.compute_atr(df, period=14)
        assert "atr_14" in df.columns

    def test_compute_fvg(self):
        df = _make_ohlcv(100)
        df = IndicatorLibrary.compute_fvg(df)
        assert "fvg_bull" in df.columns
        assert "fvg_bear" in df.columns
        assert "fvg_midpoint" in df.columns

    def test_compute_swing_points(self):
        df = _make_ohlcv(100)
        df = IndicatorLibrary.compute_swing_points(df, lookback=5)
        assert "is_swing_high" in df.columns
        assert "is_swing_low" in df.columns
        assert df["is_swing_high"].any() or df["is_swing_low"].any()

    def test_compute_sessions(self):
        df = _make_ohlcv(100)
        df = IndicatorLibrary.compute_sessions(df)
        assert "session_london" in df.columns
        assert "session_ny" in df.columns

    def test_compute_all(self):
        df = _make_ohlcv(100)
        df = IndicatorLibrary.compute_all(df, ["ema", "rsi", "atr"])
        assert "ema_21" in df.columns
        assert "rsi_14" in df.columns
        assert "atr_14" in df.columns


class TestPatternDetector:
    def test_liquidity_sweep(self):
        df = _make_ohlcv(200)
        df = IndicatorLibrary.compute_all(df, ["swing_points", "fvg", "atr"])
        df = PatternDetector.detect_liquidity_sweep(df)
        assert "liq_sweep_bull" in df.columns
        assert "liq_sweep_bear" in df.columns

    def test_fvg_retest(self):
        df = _make_ohlcv(200)
        df = IndicatorLibrary.compute_all(df, ["fvg"])
        df = PatternDetector.detect_fvg_retest(df)
        assert "fvg_retest_bull" in df.columns
        assert "fvg_retest_bear" in df.columns

    def test_detect_all(self):
        df = _make_ohlcv(200)
        df = IndicatorLibrary.compute_all(df, ["swing_points", "fvg", "atr", "order_blocks"])
        df = PatternDetector.detect_all(df, ["liquidity_sweep_with_confirm", "fvg_retest_entry"])
        assert "liq_sweep_bull" in df.columns
        assert "fvg_retest_bull" in df.columns
