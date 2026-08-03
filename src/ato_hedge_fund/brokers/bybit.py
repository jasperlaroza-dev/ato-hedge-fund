"""Bybit broker connector for ATO Hedge Fund.

Provides REST API access to Bybit for crypto futures trading.
Built fresh for the ATO Hedge Fund project.

Auth: API key + HMAC SHA256 signature (per-request).
Endpoints: Testnet (api-testnet.bybit.com) or Mainnet (api.bybit.com).

Installation:
    No SDK needed — pure REST via httpx.

Configuration (config or env vars):
    api_key: BYBIT_API_KEY
    api_secret: BYBIT_API_SECRET
    testnet: true/false
    base_url: auto-selected based on testnet flag
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import time
from typing import Any

import pandas as pd

logger = logging.getLogger("ato_hedge_fund.brokers.bybit")

# ── Timeframe mapping ────────────────────────────────────────────────

_TIMEFRAME_MAP = {
    "1m": "1",
    "5m": "5",
    "15m": "15",
    "30m": "30",
    "1h": "60",
    "4h": "240",
    "1d": "D",
    "1w": "W",
    "1M": "M",
}

_BASE_URLS = {
    True: "https://api-testnet.bybit.com",
    False: "https://api.bybit.com",
}


class BybitClient:
    """Bybit V5 REST API client for crypto futures trading.

    Pure REST — no SDK dependency. Uses httpx for HTTP.

    Usage:
        client = BybitClient({"api_key": "...", "api_secret": "...", "testnet": True})
        df = client.get_candles("BTCUSDT", interval="15m", limit=200)
        price = client.get_price("BTCUSDT")
        balance = client.get_account()
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.api_key: str = (config or {}).get("api_key", "")
        self.api_secret: str = (config or {}).get("api_secret", "")
        self.testnet: bool = (config or {}).get("testnet", True)
        self.base_url: str = (config or {}).get(
            "base_url", _BASE_URLS.get(self.testnet, _BASE_URLS[True])
        )
        self.timeout: float = float((config or {}).get("timeout", 15.0))
        self.recv_window: str = "5000"

        if not self.api_key:
            self.api_key = os.environ.get("BYBIT_API_KEY", "")
        if not self.api_secret:
            self.api_secret = os.environ.get("BYBIT_API_SECRET", "")

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.api_secret)

    def _sign(self, timestamp: str, param_str: str) -> str:
        """HMAC SHA256 signature for authenticated requests."""
        return hmac.new(
            self.api_secret.encode("utf-8"),
            f"{timestamp}{self.api_key}{self.recv_window}{param_str}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def _auth_headers(self, param_str: str = "") -> dict[str, str]:
        timestamp = str(int(time.time() * 1000))
        return {
            "X-BAPI-API-KEY": self.api_key,
            "X-BAPI-TIMESTAMP": timestamp,
            "X-BAPI-RECV-WINDOW": self.recv_window,
            "X-BAPI-SIGN": self._sign(timestamp, param_str),
            "Content-Type": "application/json",
        }

    def _get(self, path: str, params: dict | None = None, auth: bool = False) -> dict | None:
        """Make a GET request to Bybit API."""
        import httpx
        url = f"{self.base_url}{path}"
        headers = {}
        param_str = ""

        if params:
            # Sort params for signature
            sorted_params = sorted(params.items())
            param_str = "&".join(f"{k}={v}" for k, v in sorted_params)

        if auth:
            headers = self._auth_headers(param_str)

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(url, headers=headers, params=params)
                if resp.status_code == 401:
                    logger.error("Bybit auth failed — check API key/secret")
                    return None
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            logger.error("Bybit request failed: %s", e)
            return None

    def _post(self, path: str, body: dict, auth: bool = True) -> dict | None:
        """Make a POST request to Bybit API."""
        import httpx
        import json as json_mod
        url = f"{self.base_url}{path}"
        body_str = json_mod.dumps(body, separators=(",", ":"))

        if auth:
            timestamp = str(int(time.time() * 1000))
            headers = {
                "X-BAPI-API-KEY": self.api_key,
                "X-BAPI-TIMESTAMP": timestamp,
                "X-BAPI-RECV-WINDOW": self.recv_window,
                "X-BAPI-SIGN": self._sign(timestamp, body_str),
                "Content-Type": "application/json",
            }
        else:
            headers = {"Content-Type": "application/json"}

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=headers, content=body_str)
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            logger.error("Bybit POST failed: %s", e)
            return None

    # ── Read operations ─────────────────────────────────────────────

    def get_account(self) -> dict[str, Any] | None:
        """Fetch account balance/equity."""
        if not self.configured:
            return None
        data = self._get("/v5/account/wallet/balance", {"accountType": "UNIFIED"}, auth=True)
        if data and data.get("retCode") == 0:
            accounts = data.get("result", {}).get("list", [])
            if accounts:
                acct = accounts[0]
                return {
                    "balance": float(acct.get("totalEquity", 0)),
                    "equity": float(acct.get("totalEquity", 0)),
                    "currency": "USDT",
                    "unrealized_pnl": float(acct.get("totalSessionPnl", 0)),
                    "available_balance": float(acct.get("totalAvailableBalance", 0)),
                }
        return None

    def get_price(self, symbol: str) -> dict[str, Any] | None:
        """Get current ticker price."""
        data = self._get("/v5/market/tickers", {"category": "linear", "symbol": symbol})
        if data and data.get("retCode") == 0:
            tickers = data.get("result", {}).get("list", [])
            if tickers:
                t = tickers[0]
                return {
                    "symbol": symbol,
                    "bid": float(t.get("bid1Price", 0)),
                    "ask": float(t.get("ask1Price", 0)),
                    "mid": (float(t.get("bid1Price", 0)) + float(t.get("ask1Price", 0))) / 2,
                    "last": float(t.get("lastPrice", 0)),
                    "volume": float(t.get("volume24h", 0)),
                }
        return None

    def get_candles(
        self,
        symbol: str,
        interval: str = "15m",
        limit: int = 200,
    ) -> pd.DataFrame | None:
        """Fetch historical OHLCV candles (klines).

        Args:
            symbol: Trading pair (e.g. "BTCUSDT")
            interval: 1m, 5m, 15m, 30m, 1h, 4h, 1d
            limit: Number of candles (max 1000)

        Returns:
            DataFrame with open, high, low, close, volume indexed by time (UTC)
        """
        bybit_interval = _TIMEFRAME_MAP.get(interval, "15")
        params = {
            "category": "linear",
            "symbol": symbol,
            "interval": bybit_interval,
            "limit": str(min(limit, 1000)),
        }
        data = self._get("/v5/market/kline", params)
        if not data or data.get("retCode") != 0:
            logger.error("Bybit kline error: %s", data.get("retMsg") if data else "no data")
            return None

        klines = data.get("result", {}).get("list", [])
        if not klines:
            return None

        # Bybit returns newest-first; reverse to oldest-first
        klines.reverse()

        rows = []
        for k in klines:
            # Bybit kline: [startTime, open, high, low, close, volume, turnover]
            rows.append({
                "time": pd.Timestamp(int(k[0]), unit="ms", tz="UTC"),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
            })

        df = pd.DataFrame(rows)
        df = df.set_index("time")
        df = df[["open", "high", "low", "close", "volume"]]
        df = df.sort_index()
        return df

    def get_positions(self, symbol: str | None = None) -> list[dict[str, Any]]:
        """Fetch open positions."""
        if not self.configured:
            return []
        params = {"category": "linear", "settleCoin": "USDT"}
        if symbol:
            params["symbol"] = symbol
        data = self._get("/v5/position/list", params, auth=True)
        if not data or data.get("retCode") != 0:
            return []
        positions = []
        for p in data.get("result", {}).get("list", []):
            size = float(p.get("size", 0))
            if size > 0:
                positions.append({
                    "symbol": p.get("symbol"),
                    "side": p.get("side"),
                    "size": size,
                    "entry_price": float(p.get("avgPrice", 0)),
                    "unrealized_pnl": float(p.get("unrealisedPnl", 0)),
                    "stop_loss": float(p.get("stopLoss", 0)) if p.get("stopLoss") else None,
                    "take_profit": float(p.get("takeProfit", 0)) if p.get("takeProfit") else None,
                })
        return positions

    # ── Write operations ─────────────────────────────────────────────

    def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str = "Market",
        stop_loss: float | None = None,
        take_profit: float | None = None,
        reduce_only: bool = False,
    ) -> dict[str, Any]:
        """Place a futures order via Bybit V5 API.

        Returns envelope dict — never raises.
        """
        if not self.configured:
            return {"status": "error", "error": "Bybit not configured"}

        side_key = str(side).strip().capitalize()
        if side_key not in ("Buy", "Sell"):
            return {"status": "error", "error": "side must be 'buy' or 'sell'"}
        if quantity <= 0:
            return {"status": "error", "error": "quantity must be positive"}

        body: dict[str, Any] = {
            "category": "linear",
            "symbol": symbol,
            "side": side_key,
            "orderType": order_type,
            "qty": str(quantity),
            "timeInForce": "GTC",
        }

        if reduce_only:
            body["reduceOnly"] = True
        if stop_loss is not None:
            body["stopLoss"] = str(stop_loss)
        if take_profit is not None:
            body["takeProfit"] = str(take_profit)

        data = self._post("/v5/order/create", body)
        if not data:
            return {"status": "error", "error": "no response from Bybit"}

        if data.get("retCode") == 0:
            order_id = data.get("result", {}).get("orderId", "")
            return {
                "status": "ok",
                "order_id": str(order_id),
                "symbol": symbol,
                "side": side_key.lower(),
                "quantity": quantity,
                "order_type": order_type,
            }
        else:
            return {
                "status": "error",
                "error": data.get("retMsg", "unknown error"),
                "symbol": symbol,
            }

    def cancel_order(self, order_id: str, symbol: str) -> dict[str, Any]:
        """Cancel an order by ID."""
        if not self.configured:
            return {"status": "error", "error": "Bybit not configured"}
        body = {"category": "linear", "symbol": symbol, "orderId": order_id}
        data = self._post("/v5/order/cancel", body)
        if data and data.get("retCode") == 0:
            return {"status": "ok", "order_id": order_id}
        return {"status": "error", "error": data.get("retMsg", "cancel failed") if data else "no response"}

    def close_position(self, symbol: str, side: str) -> dict[str, Any]:
        """Close a position by placing an opposite reduce-only order."""
        if not self.configured:
            return {"status": "error", "error": "Bybit not configured"}

        positions = self.get_positions(symbol)
        for p in positions:
            if p["side"] == side:
                close_side = "Sell" if side == "Buy" else "Buy"
                return self.place_order(
                    symbol=symbol,
                    side=close_side,
                    quantity=p["size"],
                    reduce_only=True,
                )
        return {"status": "error", "error": f"no {side} position for {symbol}"}