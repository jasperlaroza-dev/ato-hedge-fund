"""OANDA broker connector for ATO Hedge Fund.

Provides REST API access to OANDA for forex, CFDs, and commodities.
Built fresh for the ATO Hedge Fund project — not imported from ATO.

Auth: Bearer token (OANDA API key) + account ID.
Endpoints: Practice (api-fxpractice.oanda.com) or Live (api-fxtrade.oanda.com).

Installation:
    No SDK needed — pure REST via httpx/requests.

Configuration (config or env vars):
    api_key: OANDA_API_KEY
    account_id: OANDA_ACCOUNT_ID
    base_url: https://api-fxpractice.oanda.com (practice) or https://api-fxtrade.oanda.com (live)
"""

from __future__ import annotations

import logging
from typing import Any
from datetime import datetime, timezone

import pandas as pd

logger = logging.getLogger("ato_hedge_fund.brokers.oanda")

# ── Timeframe mapping ────────────────────────────────────────────────

_TIMEFRAME_MAP = {
    "5m": "M5",
    "15m": "M15",
    "30m": "M30",
    "1h": "H1",
    "4h": "H4",
    "1d": "D",
}

# ── Instrument mapping (ATO Hedge Fund ticker → OANDA instrument) ────

_INSTRUMENT_MAP = {
    "EURUSD=X": "EUR_USD",
    "GBPUSD=X": "GBP_USD",
    "USDJPY=X": "USD_JPY",
    "AUDUSD=X": "AUD_USD",
    "NZDUSD=X": "NZD_USD",
    "USDCAD=X": "USD_CAD",
    "USDCHF=X": "USD_CHF",
    "EURGBP=X": "EUR_GBP",
    "EURJPY=X": "EUR_JPY",
    "GBPJPY=X": "GBP_JPY",
    "AUDJPY=X": "AUD_JPY",
    "XAUUSD=X": "XAU_USD",
    "XAGUSD=X": "XAG_USD",
    # CFDs
    "ES=F": "US30_USD",  # E-mini S&P → OANDA US30
    "NQ=F": "NAS100_USD",
    "YM=F": "US30_USD",
    "RTY=F": "US2000_USD",
    "NG=F": "NATGAS_USD",
    "HG=F": "XCU_USD",
    "PA=F": "XPD_USD",
    "ZB=F": "10YR_USD",
    "ZN=F": "10YR_USD",
    "ZF=F": "5YR_USD",
}


class OandaClient:
    """OANDA REST API client for forex/CFD trading.

    Pure REST — no SDK dependency. Uses httpx for async-capable HTTP.

    Usage:
        client = OandaClient({"api_key": "...", "account_id": "..."})
        df = client.get_candles("EURUSD=X", timeframe="15m", count=200)
        price = client.get_price("EURUSD=X")
        balance = client.get_account()
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.api_key: str = (config or {}).get("api_key", "")
        self.account_id: str = (config or {}).get("account_id", "")
        self.base_url: str = (config or {}).get(
            "base_url", "https://api-fxpractice.oanda.com"
        )
        self.timeout: float = float((config or {}).get("timeout", 15.0))

        # Check for env vars
        import os
        if not self.api_key:
            self.api_key = os.environ.get("OANDA_API_KEY", "")
        if not self.account_id:
            self.account_id = os.environ.get("OANDA_ACCOUNT_ID", "")

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.account_id)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept-Datetime-Format": "RFC3339",
        }

    def _to_oanda_instrument(self, ticker: str) -> str:
        """Convert ATO Hedge Fund ticker to OANDA instrument format."""
        return _INSTRUMENT_MAP.get(ticker, ticker.replace("=X", "").replace("/", "_"))

    def _request(self, path: str, params: dict | None = None) -> dict | None:
        """Make a GET request to OANDA API."""
        import httpx
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(url, headers=self._headers(), params=params)
                if resp.status_code == 401:
                    logger.error("OANDA auth failed — check API key")
                    return None
                if resp.status_code == 404:
                    logger.error("OANDA instrument not found: %s", params)
                    return None
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            logger.error("OANDA request failed: %s", e)
            return None

    # ── Read operations ─────────────────────────────────────────────

    def get_account(self) -> dict[str, Any] | None:
        """Fetch account summary (balance, equity, currency)."""
        if not self.configured:
            logger.warning("OANDA not configured")
            return None
        path = f"/v3/accounts/{self.account_id}/summary"
        data = self._request(path)
        if data and "account" in data:
            acct = data["account"]
            return {
                "balance": float(acct.get("balance", 0)),
                "equity": float(acct.get("NAV", 0)),
                "currency": acct.get("currency", "USD"),
                "unrealized_pnl": float(acct.get("unrealizedPL", 0)),
                "margin_available": float(acct.get("marginAvailable", 0)),
            }
        return None

    def get_price(self, ticker: str) -> dict[str, Any] | None:
        """Get current price for a symbol."""
        if not self.configured:
            return None
        instrument = self._to_oanda_instrument(ticker)
        path = f"/v3/accounts/{self.account_id}/pricing"
        data = self._request(path, {"instruments": instrument})
        if data and "prices" in data and data["prices"]:
            price = data["prices"][0]
            bid = float(price.get("bids", [{}])[0].get("price", 0)) if price.get("bids") else 0
            ask = float(price.get("asks", [{}])[0].get("price", 0)) if price.get("asks") else 0
            mid = (bid + ask) / 2 if bid and ask else 0
            return {
                "symbol": ticker,
                "bid": bid,
                "ask": ask,
                "mid": mid,
                "time": price.get("time", ""),
            }
        return None

    def get_candles(
        self,
        ticker: str,
        timeframe: str = "15m",
        count: int = 200,
    ) -> pd.DataFrame | None:
        """Fetch historical OHLCV candles.

        Args:
            ticker: Symbol (e.g. "EURUSD=X")
            timeframe: 5m, 15m, 30m, 1h, 4h, 1d
            count: Number of candles (max 5000)

        Returns:
            DataFrame with open, high, low, close, volume indexed by time (UTC)
        """
        if not self.configured:
            logger.warning("OANDA not configured — returning None")
            return None

        instrument = self._to_oanda_instrument(ticker)
        oanda_tf = _TIMEFRAME_MAP.get(timeframe, "M15")
        path = f"/v3/instruments/{instrument}/candles"
        params = {
            "price": "M",  # midpoint prices
            "granularity": oanda_tf,
            "count": min(count, 5000),
        }

        data = self._request(path, params)
        if not data or "candles" not in data:
            return None

        candles = data["candles"]
        if not candles:
            return None

        rows = []
        for c in candles:
            if c.get("complete", False):
                mid = c.get("mid", {})
                rows.append({
                    "time": c.get("time", ""),
                    "open": float(mid.get("o", 0)),
                    "high": float(mid.get("h", 0)),
                    "low": float(mid.get("l", 0)),
                    "close": float(mid.get("c", 0)),
                    "volume": int(c.get("volume", 0)),
                })

        if not rows:
            return None

        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["time"])
        df = df.set_index("time")
        df = df[["open", "high", "low", "close", "volume"]]
        df = df.sort_index()
        return df

    def get_open_positions(self) -> list[dict[str, Any]]:
        """Fetch open positions."""
        if not self.configured:
            return []
        path = f"/v3/accounts/{self.account_id}/openPositions"
        data = self._request(path)
        if not data or "positions" not in data:
            return []
        positions = []
        for p in data["positions"]:
            long_units = float(p.get("long", {}).get("units", 0))
            short_units = float(p.get("short", {}).get("units", 0))
            if long_units or short_units:
                positions.append({
                    "instrument": p.get("instrument"),
                    "long_units": long_units,
                    "short_units": short_units,
                    "unrealized_pnl": float(p.get("unrealizedPL", 0)),
                })
        return positions

    # ── Write operations ─────────────────────────────────────────────

    def place_order(
        self,
        ticker: str,
        side: str,
        units: float,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        order_type: str = "market",
    ) -> dict[str, Any]:
        """Place a market or limit order via OANDA.

        Returns envelope dict — never raises.
        """
        if not self.configured:
            return {"status": "error", "error": "OANDA not configured"}

        instrument = self._to_oanda_instrument(ticker)
        side_key = str(side).strip().lower()
        if side_key not in ("buy", "sell"):
            return {"status": "error", "error": "side must be 'buy' or 'sell'"}
        if units <= 0:
            return {"status": "error", "error": "units must be positive"}

        # OANDA uses negative units for sell
        signed_units = units if side_key == "buy" else -units

        order_body: dict[str, Any] = {
            "order": {
                "instrument": instrument,
                "units": str(signed_units),
                "type": "MARKET" if order_type == "market" else "LIMIT",
                "positionFill": "DEFAULT",
            }
        }

        if stop_loss is not None:
            order_body["order"]["stopLoss"] = {"price": str(stop_loss)}
        if take_profit is not None:
            order_body["order"]["takeProfit"] = {"price": str(take_profit)}

        import httpx
        url = f"{self.base_url}/v3/accounts/{self.account_id}/orders"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    url, headers=self._headers(), json=order_body
                )
                resp.raise_for_status()
                data = resp.json()
                order_fill = data.get("orderFillTransaction", data.get("orderCreateTransaction", {}))
                return {
                    "status": "ok",
                    "order_id": str(order_fill.get("id", "")),
                    "symbol": ticker,
                    "side": side_key,
                    "units": signed_units,
                }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def close_position(self, ticker: str) -> dict[str, Any]:
        """Close all positions for a symbol."""
        if not self.configured:
            return {"status": "error", "error": "OANDA not configured"}
        instrument = self._to_oanda_instrument(ticker)
        import httpx
        url = f"{self.base_url}/v3/accounts/{self.account_id}/positions/{instrument}/close"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.put(url, headers=self._headers(), json={})
                resp.raise_for_status()
                return {"status": "ok", "symbol": ticker}
        except Exception as e:
            return {"status": "error", "error": str(e)}