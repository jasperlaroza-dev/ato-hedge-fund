"""Tests for the Tiger Brokers connector.

Tests cover:
    - Config parsing and validation
    - Paper/live account detection
    - Profile guard (fail-closed on mismatch)
    - Order validation (fail-closed before SDK)
    - Mock SDK calls (no real broker required)
"""

import pytest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from ato_hedge_fund.brokers.tiger import (
    TigerConfig,
    TigerConfigError,
    TigerProfileMismatchError,
    is_paper_account,
    load_config,
    save_config,
    _assert_profile,
    _missing_fields,
    place_order,
    cancel_order,
    check_status,
    tigeropen_available,
)


class TestTigerConfig:
    def test_default_config(self):
        cfg = TigerConfig()
        assert cfg.tiger_id == ""
        assert cfg.profile == "paper"
        assert cfg.readonly is True

    def test_from_mapping(self):
        cfg = TigerConfig.from_mapping({
            "tiger_id": "12345",
            "private_key_path": "/tmp/key.pem",
            "account": "20191106192858300",
            "profile": "paper",
        })
        assert cfg.tiger_id == "12345"
        assert cfg.account == "20191106192858300"
        assert cfg.environment == "paper"

    def test_invalid_profile(self):
        with pytest.raises(TigerConfigError):
            TigerConfig.from_mapping({"profile": "invalid"})

    def test_environment_property(self):
        assert TigerConfig(profile="paper").environment == "paper"
        assert TigerConfig(profile="live").environment == "live"
        assert TigerConfig(profile="live-readonly").environment == "live"


class TestPaperAccountDetection:
    def test_paper_account_17_digits(self):
        assert is_paper_account("20191106192858300")

    def test_live_account_short(self):
        assert not is_paper_account("123456")

    def test_global_account(self):
        assert not is_paper_account("U123456")

    def test_empty(self):
        assert not is_paper_account("")
        assert not is_paper_account(None)


class TestProfileGuard:
    def test_paper_profile_with_paper_account(self):
        cfg = TigerConfig(account="20191106192858300", profile="paper")
        _assert_profile(cfg)  # should not raise

    def test_paper_profile_with_live_account_fails(self):
        cfg = TigerConfig(account="123456", profile="paper")
        with pytest.raises(TigerProfileMismatchError):
            _assert_profile(cfg)

    def test_live_profile_with_paper_account_fails(self):
        cfg = TigerConfig(account="20191106192858300", profile="live")
        with pytest.raises(TigerProfileMismatchError):
            _assert_profile(cfg)

    def test_live_profile_with_live_account(self):
        cfg = TigerConfig(account="123456", profile="live")
        _assert_profile(cfg)  # should not raise

    def test_empty_account_fails(self):
        cfg = TigerConfig(account="", profile="paper")
        with pytest.raises(TigerConfigError):
            _assert_profile(cfg)


class TestMissingFields:
    def test_all_missing(self):
        cfg = TigerConfig()
        missing = _missing_fields(cfg)
        assert "tiger_id" in missing
        assert "private_key_path" in missing
        assert "account" in missing

    def test_all_present(self):
        cfg = TigerConfig(tiger_id="x", private_key_path="/k", account="a")
        assert _missing_fields(cfg) == []


class TestPlaceOrderValidation:
    """Test order validation that runs BEFORE any SDK call (fail closed)."""

    @pytest.fixture
    def cfg(self):
        return TigerConfig(
            tiger_id="test",
            private_key_path="/tmp/key.pem",
            account="20191106192858300",
            profile="paper",
        )

    def test_invalid_side(self, cfg):
        result = place_order(cfg, symbol="AAPL", side="invalid", quantity=10)
        assert result["status"] == "error"
        assert "side" in result["error"]

    def test_both_quantity_and_notional(self, cfg):
        result = place_order(cfg, symbol="AAPL", side="buy", quantity=10, notional=1000)
        assert result["status"] == "error"

    def test_notional_not_supported(self, cfg):
        result = place_order(cfg, symbol="AAPL", side="buy", notional=1000)
        assert result["status"] == "error"
        assert "notional" in result["error"].lower()

    def test_zero_quantity(self, cfg):
        result = place_order(cfg, symbol="AAPL", side="buy", quantity=0)
        assert result["status"] == "error"
        assert "positive" in result["error"]

    def test_limit_without_price(self, cfg):
        result = place_order(cfg, symbol="AAPL", side="buy", quantity=10, order_type="limit")
        assert result["status"] == "error"
        assert "limit_price" in result["error"]

    def test_empty_symbol(self, cfg):
        result = place_order(cfg, symbol="", side="buy", quantity=10)
        assert result["status"] == "error"
        assert "symbol" in result["error"]

    def test_invalid_tif(self, cfg):
        result = place_order(cfg, symbol="AAPL", side="buy", quantity=10, time_in_force="invalid")
        assert result["status"] == "error"
        assert "time_in_force" in result["error"]


class TestCancelOrder:
    @pytest.fixture
    def cfg(self):
        return TigerConfig(
            tiger_id="test",
            private_key_path="/tmp/key.pem",
            account="20191106192858300",
            profile="paper",
        )

    def test_empty_order_id(self, cfg):
        result = cancel_order(cfg, order_id=None)
        assert result["status"] == "error"
        assert "order_id" in result["error"]

    def test_empty_string_order_id(self, cfg):
        result = cancel_order(cfg, order_id="")
        assert result["status"] == "error"


class TestConfigPersistence:
    def test_save_and_load(self, tmp_path):
        import ato_hedge_fund.brokers.tiger as tiger_mod

        # Patch the config path to use temp dir
        original = tiger_mod.DEFAULT_CONFIG_DIR
        tiger_mod.DEFAULT_CONFIG_DIR = tmp_path
        try:
            cfg = TigerConfig(
                tiger_id="12345",
                private_key_path="/tmp/key.pem",
                account="20191106192858300",
                profile="paper",
            )
            path = save_config(cfg)
            assert path.exists()

            loaded = load_config()
            assert loaded.tiger_id == "12345"
            assert loaded.account == "20191106192858300"
            assert loaded.profile == "paper"
        finally:
            tiger_mod.DEFAULT_CONFIG_DIR = original