"""Tests for OANDA and Bybit connectors and the unified data fetcher."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock

from ato_hedge_fund.brokers.oanda import OandaClient
from ato_hedge_fund.brokers.bybit import BybitClient
from ato_hedge_fund.data.fetcher import DataFetcher


class TestOandaClient:
    def test_not_configured(self):
        client = OandaClient({})
        assert not client.configured
        assert client.get_account() is None
        assert client.get_price("EURUSD=X") is None
        assert client.get_candles("EURUSD=X") is None

    def test_configured_from_dict(self):
        client = OandaClient({"api_key": "test_key", "account_id": "test_acct"})
        assert client.configured
        assert client.api_key == "test_key"
        assert client.account_id == "test_acct"

    def test_instrument_mapping(self):
        client = OandaClient({"api_key": "k", "account_id": "a"})
        assert client._to_oanda_instrument("EURUSD=X") == "EUR_USD"
        assert client._to_oanda_instrument("XAUUSD=X") == "XAU_USD"
        assert client._to_oanda_instrument("BTCUSDT") == "BTCUSDT"

    def test_place_order_not_configured(self):
        client = OandaClient({})
        result = client.place_order("EURUSD=X", "buy", 100)
        assert result["status"] == "error"

    def test_place_order_invalid_side(self):
        client = OandaClient({"api_key": "k", "account_id": "a"})
        result = client.place_order("EURUSD=X", "invalid", 100)
        assert result["status"] == "error"
        assert "side" in result["error"]

    def test_place_order_zero_units(self):
        client = OandaClient({"api_key": "k", "account_id": "a"})
        result = client.place_order("EURUSD=X", "buy", 0)
        assert result["status"] == "error"


class TestBybitClient:
    def test_not_configured(self):
        client = BybitClient({})
        assert not client.configured
        assert client.get_account() is None
        assert client.get_positions() == []
        result = client.place_order("BTCUSDT", "buy", 0.1)
        assert result["status"] == "error"

    def test_configured_from_dict(self):
        client = BybitClient({"api_key": "k", "api_secret": "s", "testnet": True})
        assert client.configured
        assert client.testnet is True
        assert "testnet" in client.base_url

    def test_mainnet_url(self):
        client = BybitClient({"api_key": "k", "api_secret": "s", "testnet": False})
        assert "testnet" not in client.base_url

    def test_timeframe_mapping(self):
        from ato_hedge_fund.brokers.bybit import _TIMEFRAME_MAP
        assert _TIMEFRAME_MAP["15m"] == "15"
        assert _TIMEFRAME_MAP["1h"] == "60"
        assert _TIMEFRAME_MAP["1d"] == "D"

    def test_place_order_invalid_side(self):
        client = BybitClient({"api_key": "k", "api_secret": "s"})
        result = client.place_order("BTCUSDT", "invalid", 0.1)
        assert result["status"] == "error"
        assert "side" in result["error"]

    def test_place_order_zero_qty(self):
        client = BybitClient({"api_key": "k", "api_secret": "s"})
        result = client.place_order("BTCUSDT", "buy", 0)
        assert result["status"] == "error"

    def test_cancel_not_configured(self):
        client = BybitClient({})
        result = client.cancel_order("123", "BTCUSDT")
        assert result["status"] == "error"

    def test_hmac_signature(self):
        client = BybitClient({"api_key": "test_key", "api_secret": "test_secret"})
        sig = client._sign("1234567890", "param=value")
        assert isinstance(sig, str)
        assert len(sig) == 64  # SHA256 hex digest


class TestDataFetcher:
    def test_synthetic_data_forex(self):
        fetcher = DataFetcher({"symbols": [{"ticker": "EURUSD=X", "broker": "paper"}]})
        df = fetcher.get_candles("EURUSD=X", timeframe="15m", limit=100)
        assert df is not None
        assert len(df) == 100
        assert "open" in df.columns
        assert "close" in df.columns
        assert "volume" in df.columns
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_synthetic_data_crypto(self):
        fetcher = DataFetcher({"symbols": [{"ticker": "BTCUSDT", "broker": "paper"}]})
        df = fetcher.get_candles("BTCUSDT", timeframe="5m", limit=50)
        assert df is not None
        assert len(df) == 50
        # BTC should have higher prices than forex
        assert df["close"].mean() > 1000

    def test_synthetic_data_stocks(self):
        fetcher = DataFetcher({"symbols": [{"ticker": "AAPL", "broker": "paper"}]})
        df = fetcher.get_candles("AAPL", timeframe="1d", limit=30)
        assert df is not None
        assert len(df) == 30

    def test_symbol_broker_map(self):
        fetcher = DataFetcher({
            "symbols": [
                {"ticker": "EURUSD=X", "broker": "oanda", "active": True},
                {"ticker": "BTCUSDT", "broker": "bybit", "active": True},
                {"ticker": "AAPL", "broker": "tiger", "active": False},
            ]
        })
        assert fetcher._symbol_broker_map["EURUSD=X"] == "oanda"
        assert fetcher._symbol_broker_map["BTCUSDT"] == "bybit"
        # Inactive symbols should not be in the map
        assert "AAPL" not in fetcher._symbol_broker_map

    def test_fallback_on_error(self):
        """If broker fails, fetcher should fall back to synthetic data."""
        fetcher = DataFetcher({"symbols": [{"ticker": "EURUSD=X", "broker": "oanda"}]})
        # No OANDA credentials configured → should fall back to synthetic
        df = fetcher.get_candles("EURUSD=X", timeframe="15m", limit=50)
        assert df is not None
        assert len(df) == 50

    def test_unknown_symbol_defaults_to_paper(self):
        fetcher = DataFetcher({})
        df = fetcher.get_candles("UNKNOWN", timeframe="15m", limit=20)
        assert df is not None
        assert len(df) == 20