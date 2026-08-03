"""Tiger Brokers (TigerOpen) connector for ATO Hedge Fund.

Ported from Vibe-Trading's Tiger connector, adapted to ATO's architecture.
Provides read + write access to Tiger Brokers for US/HK/China A-share stocks.

Auth: RSA-signed static-key (tiger_id + PKCS#1 private key + account number).
No OAuth, no token refresh. The private key is read from a local path.

Paper-vs-live guard: a Tiger paper account number is exactly 17 numeric digits
(e.g. 20191106192858300); a standard/prime account is 5-10 digits; a global
account starts with U. The paper profile fails closed unless the account
matches the 17-digit paper format, so a live account can never be driven under
a paper profile by mistake.

Installation:
    pip install tigeropen

Configuration (config/tiger.json):
    {
        "tiger_id": "your_developer_id",
        "private_key_path": "/path/to/private_key.pem",
        "account": "20191106192858300",  // 17 digits = paper
        "profile": "paper"
    }
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping

logger = logging.getLogger("ato_hedge_fund.brokers.tiger")

# ── Constants ───────────────────────────────────────────────────────

PROFILE_ENVIRONMENTS = {
    "paper": "paper",
    "live-readonly": "live",
    "live": "live",
}

_PAPER_ACCOUNT_RE = re.compile(r"^\d{17}$")

_PERIOD_MAP = {
    "1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min",
    "1h": "60min", "4h": "60min", "1d": "day", "1w": "week", "1M": "month",
}

_ACTION_MAP = {"buy": "BUY", "sell": "SELL"}
_TIF_MAP = {"day": "DAY", "gtc": "GTC"}

DEFAULT_CONFIG_DIR = Path(os.environ.get("ATO_HEDGE_CONFIG_DIR", str(Path.home() / ".ato-hedge-fund")))
CONFIG_FILENAME = "tiger.json"


# ── Exceptions ──────────────────────────────────────────────────────

class TigerDependencyError(RuntimeError):
    """Raised when tigeropen SDK is not installed."""


class TigerConfigError(RuntimeError):
    """Raised when connector configuration is missing or invalid."""


class TigerProfileMismatchError(RuntimeError):
    """Raised when a profile's account does not match its declared environment."""


# ── Config ──────────────────────────────────────────────────────────

def is_paper_account(account: str | None) -> bool:
    """Return whether an account number is a Tiger paper account (17 digits)."""
    return bool(account) and bool(_PAPER_ACCOUNT_RE.match(account.strip()))


@dataclass(frozen=True)
class TigerConfig:
    """Tiger connector connection settings."""
    tiger_id: str = ""
    private_key_path: str = ""
    account: str = ""
    profile: str = "paper"
    timeout: float = 15.0
    readonly: bool = True

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None = None) -> "TigerConfig":
        payload = dict(data or {})
        profile = str(payload.get("profile") or "paper").strip().lower()
        if profile not in PROFILE_ENVIRONMENTS:
            raise TigerConfigError("profile must be 'paper', 'live-readonly' or 'live'")
        return cls(
            tiger_id=str(payload.get("tiger_id") or "").strip(),
            private_key_path=str(payload.get("private_key_path") or "").strip(),
            account=str(payload.get("account") or "").strip(),
            profile=profile,
            timeout=float(payload.get("timeout") or 15.0),
            readonly=bool(payload.get("readonly", True)),
        )

    @property
    def environment(self) -> str:
        return PROFILE_ENVIRONMENTS.get(self.profile, "paper")


def config_path() -> Path:
    return DEFAULT_CONFIG_DIR / CONFIG_FILENAME


def load_config() -> TigerConfig:
    path = config_path()
    if not path.exists():
        return TigerConfig()
    try:
        return TigerConfig.from_mapping(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise TigerConfigError(f"invalid Tiger config at {path}: {exc}") from exc


def save_config(config: TigerConfig) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(config), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return path


# ── SDK availability ────────────────────────────────────────────────

def tigeropen_available() -> bool:
    try:
        _require_tigeropen()
        return True
    except TigerDependencyError:
        return False


def _require_tigeropen() -> ModuleType:
    try:
        import tigeropen  # type: ignore
    except ModuleNotFoundError as exc:
        raise TigerDependencyError("tigeropen is not installed; run `pip install tigeropen`.") from exc
    return tigeropen


# ── Profile guard ───────────────────────────────────────────────────

def _assert_profile(cfg: TigerConfig) -> None:
    account = (cfg.account or "").strip()
    if not account:
        raise TigerConfigError("Tiger account number is not configured")
    paper = is_paper_account(account)
    if cfg.environment == "paper" and not paper:
        raise TigerProfileMismatchError(
            "Configured profile is paper, but the account number is not a 17-digit "
            "Tiger paper account. Use a live profile only if you intend live-account access."
        )
    if cfg.environment == "live" and paper:
        raise TigerProfileMismatchError(
            "Configured profile is live, but the account number is a 17-digit Tiger "
            "paper account. Select a paper profile for paper accounts."
        )


def _missing_fields(cfg: TigerConfig) -> list[str]:
    missing = []
    if not cfg.tiger_id:
        missing.append("tiger_id")
    if not cfg.private_key_path:
        missing.append("private_key_path")
    if not cfg.account:
        missing.append("account")
    return missing


# ── SDK plumbing ────────────────────────────────────────────────────

def _client_config(cfg: TigerConfig):
    _require_tigeropen()
    from tigeropen.common.util.signature_utils import read_private_key  # type: ignore
    from tigeropen.tiger_open_config import TigerOpenClientConfig  # type: ignore

    key_path = Path(cfg.private_key_path).expanduser()
    if not key_path.exists():
        raise TigerConfigError(f"Tiger private key not found at {key_path}")
    client_config = TigerOpenClientConfig()
    client_config.private_key = read_private_key(str(key_path))
    client_config.tiger_id = cfg.tiger_id
    client_config.account = cfg.account
    try:
        client_config.timeout = cfg.timeout
    except Exception:
        pass
    return client_config


def _trade_client(cfg: TigerConfig):
    _require_tigeropen()
    from tigeropen.trade.trade_client import TradeClient  # type: ignore
    return TradeClient(_client_config(cfg))


def _quote_client(cfg: TigerConfig):
    _require_tigeropen()
    from tigeropen.quote.quote_client import QuoteClient  # type: ignore
    return QuoteClient(_client_config(cfg))


# ── Defensive field extraction ──────────────────────────────────────

def _as_iter(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _obj_get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _first(obj: Any, names: tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        value = _obj_get(obj, name, None)
        if value is not None:
            return value
    return default


def _asset_to_dict(item: Any) -> dict[str, Any]:
    return {
        "currency": _first(item, ("currency",)),
        "cash": _first(item, ("cash", "cash_balance")),
        "net_liquidation": _first(item, ("net_liquidation", "net_liquidation_value")),
        "buying_power": _first(item, ("buying_power",)),
        "equity_with_loan": _first(item, ("equity_with_loan", "equity_with_loan_value")),
        "unrealized_pnl": _first(item, ("unrealized_pnl", "unrealized_pl")),
    }


def _position_to_dict(item: Any) -> dict[str, Any]:
    contract = _obj_get(item, "contract")
    return {
        "symbol": _first(contract, ("symbol",)) or _first(item, ("symbol",)),
        "currency": _first(contract, ("currency",)) or _first(item, ("currency",)),
        "sec_type": _first(contract, ("sec_type", "secType")),
        "quantity": _first(item, ("quantity", "position_qty", "position")),
        "average_cost": _first(item, ("average_cost", "avg_cost")),
        "market_value": _first(item, ("market_value",)),
        "unrealized_pnl": _first(item, ("unrealized_pnl", "unrealized_pl")),
    }


def _order_to_dict(item: Any) -> dict[str, Any]:
    contract = _obj_get(item, "contract")
    return {
        "order_id": _first(item, ("id", "order_id")),
        "symbol": _first(contract, ("symbol",)) or _first(item, ("symbol",)),
        "action": _first(item, ("action",)),
        "order_type": _first(item, ("order_type", "type")),
        "quantity": _first(item, ("quantity",)),
        "filled": _first(item, ("filled",)),
        "remaining": _first(item, ("remaining",)),
        "avg_fill_price": _first(item, ("avg_fill_price",)),
        "limit_price": _first(item, ("limit_price",)),
        "status": str(_first(item, ("status",)) or ""),
        "currency": _first(contract, ("currency",)),
    }


def _quote_to_dict(item: Any) -> dict[str, Any]:
    return {
        "symbol": _first(item, ("symbol",)),
        "last": _first(item, ("latest_price", "last_price", "latest")),
        "bid": _first(item, ("bid_price", "bid")),
        "ask": _first(item, ("ask_price", "ask")),
        "open": _first(item, ("open",)),
        "high": _first(item, ("high",)),
        "low": _first(item, ("low",)),
        "prev_close": _first(item, ("pre_close", "prev_close")),
        "volume": _first(item, ("volume",)),
        "time": str(_first(item, ("latest_time", "time"), "")),
    }


def _bar_to_dict(item: Any) -> dict[str, Any]:
    return {
        "time": str(_first(item, ("time", "date"), "")),
        "open": _first(item, ("open",)),
        "high": _first(item, ("high",)),
        "low": _first(item, ("low",)),
        "close": _first(item, ("close",)),
        "volume": _first(item, ("volume",)),
    }


def _safe_call(obj: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    fn = getattr(obj, name, None)
    if fn is None:
        return None
    try:
        return fn(*args, **kwargs)
    except TypeError:
        try:
            return fn(*args)
        except TypeError:
            return fn()


# ── Read operations ─────────────────────────────────────────────────

def get_account_snapshot(config: TigerConfig | None = None) -> dict[str, Any]:
    """Fetch account assets / balance for the configured account."""
    cfg = config or load_config()
    _assert_profile(cfg)
    trade = _trade_client(cfg)
    assets = _safe_call(trade, "get_assets", account=cfg.account) or _safe_call(trade, "get_assets")
    rows = [_asset_to_dict(item) for item in _as_iter(assets)]
    return {
        "status": "ok",
        "profile": cfg.profile,
        "account": cfg.account,
        "is_paper": is_paper_account(cfg.account),
        "assets": rows,
    }


def get_positions(config: TigerConfig | None = None) -> dict[str, Any]:
    """Fetch current positions for the configured account."""
    cfg = config or load_config()
    _assert_profile(cfg)
    trade = _trade_client(cfg)
    positions = _safe_call(trade, "get_positions", account=cfg.account) or _safe_call(trade, "get_positions")
    rows = [_position_to_dict(item) for item in _as_iter(positions)]
    return {"status": "ok", "profile": cfg.profile, "account": cfg.account, "positions": rows}


def get_open_orders(config: TigerConfig | None = None, *, include_executions: bool = False) -> dict[str, Any]:
    """Fetch open orders and optionally recently filled orders."""
    cfg = config or load_config()
    _assert_profile(cfg)
    trade = _trade_client(cfg)
    open_orders = _safe_call(trade, "get_open_orders", account=cfg.account) or _safe_call(trade, "get_open_orders")
    result: dict[str, Any] = {
        "status": "ok",
        "profile": cfg.profile,
        "account": cfg.account,
        "open_orders": [_order_to_dict(item) for item in _as_iter(open_orders)],
    }
    if include_executions:
        filled = _safe_call(trade, "get_filled_orders", account=cfg.account) or _safe_call(trade, "get_filled_orders")
        result["executions"] = [_order_to_dict(item) for item in _as_iter(filled)]
    return result


def get_quote(symbol: str, *, config: TigerConfig | None = None) -> dict[str, Any]:
    """Fetch a top-of-book quote snapshot for symbol."""
    cfg = config or load_config()
    _assert_profile(cfg)
    quote = _quote_client(cfg)
    clean = symbol.strip().upper()
    briefs = _safe_call(quote, "get_stock_briefs", [clean])
    rows = [_quote_to_dict(item) for item in _as_iter(briefs)]
    payload = rows[0] if rows else {}
    return {"status": "ok", "symbol": clean, "quote": payload}


def get_historical_bars(
    symbol: str,
    *,
    config: TigerConfig | None = None,
    period: str = "1d",
    limit: int = 90,
) -> dict[str, Any]:
    """Fetch historical OHLCV bars for symbol."""
    cfg = config or load_config()
    _assert_profile(cfg)
    quote = _quote_client(cfg)
    clean = symbol.strip().upper()
    tiger_period = _PERIOD_MAP.get(period.strip(), "day")
    bars = _safe_call(quote, "get_bars", [clean], period=tiger_period, limit=int(limit))
    return {
        "status": "ok",
        "symbol": clean,
        "period": period,
        "bars": [_bar_to_dict(item) for item in _as_iter(bars)],
    }


# ── Write operations (fail closed, never raises) ────────────────────

def place_order(
    config: TigerConfig,
    *,
    symbol: str,
    side: str,
    quantity: float | None = None,
    notional: float | None = None,
    order_type: str = "market",
    limit_price: float | None = None,
    time_in_force: str = "day",
) -> dict[str, Any]:
    """Place a stock order against the account in config.

    Paper config drives sandbox orders; live config drives real orders.
    The connector only executes — authorization is the caller's responsibility.

    Args:
        config: Resolved TigerConfig.
        symbol: Stock symbol (e.g. AAPL).
        side: 'buy' or 'sell' (case-insensitive).
        quantity: Order size in units. Provide exactly one of quantity or notional.
        notional: Notional amount — Tiger has no notional path for stocks.
        order_type: 'market' or 'limit'.
        limit_price: Required for limit orders.
        time_in_force: 'day' or 'gtc'. Paper accounts force DAY.

    Returns:
        {'status': 'ok', 'order_id': str, ...} or {'status': 'error', 'error': str}.
        Never raises — all failures are in the envelope.
    """
    # Input validation (fail closed before touching the SDK)
    side_key = str(side or "").strip().lower()
    action = _ACTION_MAP.get(side_key)
    if action is None:
        return {"status": "error", "error": "side must be 'buy' or 'sell'"}

    if (quantity is None) == (notional is None):
        return {"status": "error", "error": "provide exactly one of quantity or notional"}
    if notional is not None:
        return {"status": "error", "error": "Tiger requires quantity (units), not notional"}

    try:
        qty = float(quantity)
    except (TypeError, ValueError):
        return {"status": "error", "error": "quantity must be a number"}
    if qty <= 0:
        return {"status": "error", "error": "quantity must be positive"}

    type_key = str(order_type or "").strip().lower()
    if type_key not in ("market", "limit"):
        return {"status": "error", "error": "order_type must be 'market' or 'limit'"}

    px: float | None = None
    if type_key == "limit":
        if limit_price is None:
            return {"status": "error", "error": "limit order requires limit_price"}
        try:
            px = float(limit_price)
        except (TypeError, ValueError):
            return {"status": "error", "error": "limit_price must be a number"}
        if px <= 0:
            return {"status": "error", "error": "limit_price must be positive"}

    tif_key = str(time_in_force or "").strip().lower()
    tif = _TIF_MAP.get(tif_key)
    if tif is None:
        return {"status": "error", "error": "time_in_force must be 'day' or 'gtc'"}

    clean_symbol = str(symbol or "").strip().upper()
    if not clean_symbol:
        return {"status": "error", "error": "symbol is required"}

    # Profile / environment guard
    try:
        _assert_profile(config)
    except (TigerProfileMismatchError, TigerConfigError) as exc:
        return {"status": "error", "error": str(exc)}

    # Paper accounts do not support GTC; force DAY rather than failing
    paper = is_paper_account(config.account)
    if paper and tif == "GTC":
        tif = "DAY"

    # Build + submit
    try:
        from tigeropen.common.util.contract_utils import stock_contract  # type: ignore
        from tigeropen.common.util.order_utils import limit_order, market_order  # type: ignore
    except ModuleNotFoundError as exc:
        return {"status": "error", "error": f"tigeropen is not installed ({exc})"}

    try:
        trade = _trade_client(config)
        contract = stock_contract(symbol=clean_symbol, currency="USD")
        if type_key == "limit":
            order = limit_order(
                account=config.account,
                contract=contract,
                action=action,
                quantity=qty,
                limit_price=px,
                time_in_force=tif,
            )
        else:
            order = market_order(
                account=config.account,
                contract=contract,
                action=action,
                quantity=qty,
                time_in_force=tif,
            )
        returned = trade.place_order(order)
        order_id = _obj_get(order, "id", None)
        if order_id is None:
            order_id = returned
    except Exception as exc:
        return {"status": "error", "error": str(exc)}

    if order_id is None:
        return {"status": "error", "error": "Tiger did not return an order id"}

    # Best-effort rejection check
    order_status = str(_obj_get(order, "status", "") or "")
    reason = _obj_get(order, "reason", None)
    if order_status.strip().lower() in ("rejected", "inactive") or (reason and str(reason).strip()):
        return {
            "status": "error",
            "error": f"Tiger rejected order: {reason or order_status}",
            "order_id": str(order_id),
            "symbol": clean_symbol,
        }

    return {
        "status": "ok",
        "order_id": str(order_id),
        "symbol": clean_symbol,
        "side": side_key,
        "profile": config.profile,
        "account": config.account,
        "is_paper": paper,
        "order_type": type_key,
        "quantity": qty,
        "limit_price": px,
        "time_in_force": tif,
    }


def cancel_order(config: TigerConfig, order_id: Any, *, symbol: str | None = None) -> dict[str, Any]:
    """Cancel a previously placed order. Never raises."""
    if order_id is None or str(order_id).strip() == "":
        return {"status": "error", "error": "order_id is required"}

    try:
        _assert_profile(config)
    except (TigerProfileMismatchError, TigerConfigError) as exc:
        return {"status": "error", "error": str(exc)}

    try:
        oid: Any = int(order_id)
    except (TypeError, ValueError):
        oid = order_id

    try:
        trade = _trade_client(config)
        try:
            trade.cancel_order(id=oid)
        except TypeError:
            trade.cancel_order(order_id=oid)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}

    result: dict[str, Any] = {
        "status": "ok",
        "order_id": str(order_id),
        "profile": config.profile,
        "account": config.account,
    }
    if symbol:
        result["symbol"] = str(symbol).strip().upper()
    return result


# ── Health check ────────────────────────────────────────────────────

def check_status(config: TigerConfig | None = None) -> dict[str, Any]:
    """Check SDK readiness, config completeness, and account identity."""
    cfg = config or load_config()
    report: dict[str, Any] = {
        "status": "ok",
        "config": {
            "tiger_id": cfg.tiger_id[:4] + "***" if cfg.tiger_id else "",
            "private_key_path": cfg.private_key_path,
            "account": cfg.account,
            "profile": cfg.profile,
        },
        "sdk": {"package": "tigeropen", "installed": tigeropen_available()},
    }

    missing = _missing_fields(cfg)
    if missing:
        report["status"] = "error"
        report["error"] = f"Tiger connector not configured: missing {', '.join(missing)}."
        return report

    if not report["sdk"]["installed"]:
        report["status"] = "error"
        report["error"] = "Optional dependency missing: install with `pip install tigeropen`."
        return report

    try:
        _assert_profile(cfg)
    except (TigerProfileMismatchError, TigerConfigError) as exc:
        report["status"] = "error"
        report["error"] = str(exc)
        return report

    try:
        snapshot = get_account_snapshot(cfg)
    except Exception as exc:
        report["status"] = "error"
        report["error"] = str(exc)
        return report

    report["account"] = {
        "account": cfg.account,
        "is_paper": is_paper_account(cfg.account),
        "profile": cfg.profile,
        "assets_currency": [row.get("currency") for row in snapshot.get("assets", [])],
    }
    return report