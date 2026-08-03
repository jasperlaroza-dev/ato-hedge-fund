"""Broker connectors for ATO Hedge Fund.

Supported brokers:
    - Tiger Brokers: US/HK/China A-share stocks (tigeropen SDK, REST, headless)
    - OANDA: Forex, CFDs, commodities (REST API)
    - Bybit: Crypto futures (REST API, HMAC auth)
    - Paper: Synthetic data for backtesting (in DataFetcher)
"""

from ato_hedge_fund.brokers.tiger import (
    TigerConfig,
    TigerConfigError,
    TigerDependencyError,
    TigerProfileMismatchError,
    is_paper_account as is_tiger_paper_account,
    tigeropen_available,
    load_config as load_tiger_config,
    save_config as save_tiger_config,
    get_account_snapshot as tiger_account,
    get_positions as tiger_positions,
    get_open_orders as tiger_orders,
    get_quote as tiger_quote,
    get_historical_bars as tiger_bars,
    place_order as tiger_place_order,
    cancel_order as tiger_cancel_order,
    check_status as tiger_status,
)
from ato_hedge_fund.brokers.oanda import OandaClient
from ato_hedge_fund.brokers.bybit import BybitClient

__all__ = [
    # Tiger
    "TigerConfig",
    "TigerConfigError",
    "TigerDependencyError",
    "TigerProfileMismatchError",
    "is_tiger_paper_account",
    "tigeropen_available",
    "load_tiger_config",
    "save_tiger_config",
    "tiger_account",
    "tiger_positions",
    "tiger_orders",
    "tiger_quote",
    "tiger_bars",
    "tiger_place_order",
    "tiger_cancel_order",
    "tiger_status",
    # OANDA
    "OandaClient",
    # Bybit
    "BybitClient",
]