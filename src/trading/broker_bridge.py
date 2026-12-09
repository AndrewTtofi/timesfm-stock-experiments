from __future__ import annotations

import json
import os
from pathlib import Path

import requests

from src.trading.live_tracker import fetch_latest_price_safe

DEFAULT_BROKER_KEYS_PATH = Path("data/broker_keys.json")
ALPACA_PAPER_URL = "https://paper-api.alpaca.markets/v2"
ALPACA_DATA_URL = "https://data.alpaca.markets/v2"


def load_broker_keys(path: str | Path = DEFAULT_BROKER_KEYS_PATH) -> dict[str, str]:
    """Load optional broker/data API keys from local gitignored JSON or env vars."""
    stored: dict[str, str] = {}
    p = Path(path)
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                stored = {str(k): str(v) for k, v in raw.items()}
        except Exception:
            pass
    return {
        "alpaca_api_key": (stored.get("alpaca_api_key") or os.getenv("ALPACA_API_KEY", "")).strip(),
        "alpaca_secret_key": (stored.get("alpaca_secret_key") or os.getenv("ALPACA_SECRET_KEY", "")).strip(),
        "finnhub_api_key": (stored.get("finnhub_api_key") or os.getenv("FINNHUB_API_KEY", "")).strip(),
        "ibkr_gateway_url": (stored.get("ibkr_gateway_url") or os.getenv("IBKR_GATEWAY_URL", "")).strip(),
    }


def save_broker_keys(
    alpaca_api_key: str,
    alpaca_secret_key: str,
    finnhub_api_key: str,
    ibkr_gateway_url: str,
    path: str | Path = DEFAULT_BROKER_KEYS_PATH,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "alpaca_api_key": alpaca_api_key.strip(),
        "alpaca_secret_key": alpaca_secret_key.strip(),
        "finnhub_api_key": finnhub_api_key.strip(),
        "ibkr_gateway_url": ibkr_gateway_url.strip(),
    }
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def fetch_realtime_quote(symbol: str, fallback: float = 0.0) -> tuple[float, str]:
    """Fetch freshest quote using Finnhub -> Alpaca IEX -> Yahoo Finance cascade."""
    sym = symbol.strip().upper()
    keys = load_broker_keys()

    # 1. Finnhub real-time US quote (if configured and equity/ETF symbol)
    if keys["finnhub_api_key"] and "=" not in sym and "-" not in sym:
        try:
            r = requests.get(
                "https://finnhub.io/api/v1/quote",
                params={"symbol": sym, "token": keys["finnhub_api_key"]},
                timeout=5,
            )
            if r.ok:
                c = float(r.json().get("c") or 0.0)
                if c > 0:
                    return c, "Finnhub Real-Time"
        except Exception:
            pass

    # 2. Alpaca IEX real-time latest trade (if configured)
    if keys["alpaca_api_key"] and keys["alpaca_secret_key"] and "=" not in sym and "-" not in sym:
        try:
            r = requests.get(
                f"{ALPACA_DATA_URL}/stocks/{sym}/trades/latest",
                headers={
                    "APCA-API-KEY-ID": keys["alpaca_api_key"],
                    "APCA-API-SECRET-KEY": keys["alpaca_secret_key"],
                },
                timeout=5,
            )
            if r.ok:
                p_val = float(r.json().get("trade", {}).get("p") or 0.0)
                if p_val > 0:
                    return p_val, "Alpaca IEX Real-Time"
        except Exception:
            pass

    # 3. Default zero-key Yahoo Finance live bar
    return fetch_latest_price_safe(sym, fallback=fallback), "Yahoo Finance"


def submit_alpaca_paper_bracket_order(
    ticker: str,
    side: str,
    notional_dollars: float,
    entry_price: float,
    stop_loss: float | None = None,
    take_profit: float | None = None,
) -> dict[str, object]:
    """Submit a paper-only order (bracket when whole shares + stops fit) to Alpaca Paper API."""
    keys = load_broker_keys()
    if not keys["alpaca_api_key"] or not keys["alpaca_secret_key"]:
        raise RuntimeError("Alpaca Paper API keys not configured.")

    headers = {
        "APCA-API-KEY-ID": keys["alpaca_api_key"],
        "APCA-API-SECRET-KEY": keys["alpaca_secret_key"],
    }
    sym = ticker.strip().upper()
    side_l = side.strip().lower()
    whole_qty = int(notional_dollars // entry_price) if entry_price > 0 else 0

    if side_l == "buy" and whole_qty >= 1 and stop_loss and take_profit and stop_loss < entry_price < take_profit:
        body: dict[str, object] = {
            "symbol": sym,
            "qty": str(whole_qty),
            "side": "buy",
            "type": "market",
            "time_in_force": "gtc",
            "order_class": "bracket",
            "take_profit": {"limit_price": f"{take_profit:.2f}"},
            "stop_loss": {"stop_price": f"{stop_loss:.2f}"},
        }
    else:
        body = {
            "symbol": sym,
            "notional": f"{notional_dollars:.2f}",
            "side": side_l,
            "type": "market",
            "time_in_force": "day",
        }

    resp = requests.post(f"{ALPACA_PAPER_URL}/orders", headers=headers, json=body, timeout=10)
    if not resp.ok:
        raise RuntimeError(f"Alpaca Paper order rejected ({resp.status_code}): {resp.text[:250]}")
    return resp.json()


def get_broker_connectivity_status() -> list[dict[str, str]]:
    """Return status cards for Local Paper, Alpaca Paper, Finnhub, and IBKR Gateway."""
    keys = load_broker_keys()
    cards = [
        {
            "name": "Local SQLite Paper Engine",
            "status": "CONNECTED",
            "detail": "Stocks/ETFs + Options + Futures paper execution active with $0 API keys.",
        }
    ]

    if keys["alpaca_api_key"] and keys["alpaca_secret_key"]:
        try:
            r = requests.get(
                f"{ALPACA_PAPER_URL}/account",
                headers={
                    "APCA-API-KEY-ID": keys["alpaca_api_key"],
                    "APCA-API-SECRET-KEY": keys["alpaca_secret_key"],
                },
                timeout=5,
            )
            if r.ok:
                eq = float(r.json().get("equity") or 0.0)
                cards.append(
                    {
                        "name": "Alpaca Paper + IEX Feed",
                        "status": "CONNECTED",
                        "detail": f"Paper server ready (Equity ${eq:,.2f} · Server-side Bracket Orders enabled).",
                    }
                )
            else:
                cards.append(
                    {"name": "Alpaca Paper + IEX Feed", "status": "ERROR", "detail": f"Auth error ({r.status_code})"}
                )
        except Exception as exc:
            cards.append({"name": "Alpaca Paper + IEX Feed", "status": "OFFLINE", "detail": str(exc)[:80]})
    else:
        cards.append(
            {
                "name": "Alpaca Paper + IEX Feed",
                "status": "NOT CONFIGURED",
                "detail": "Optional free keys for real-time US IEX quotes & broker-side bracket orders.",
            }
        )

    if keys["finnhub_api_key"]:
        cards.append(
            {
                "name": "Finnhub Real-Time Quotes",
                "status": "CONFIGURED",
                "detail": "Active real-time US stock quote override ahead of Yahoo Finance.",
            }
        )
    else:
        cards.append(
            {
                "name": "Finnhub Real-Time Quotes",
                "status": "NOT CONFIGURED",
                "detail": "Optional free Finnhub key for sub-second US stock quotes.",
            }
        )

    if keys["ibkr_gateway_url"]:
        try:
            r = requests.get(f"{keys['ibkr_gateway_url'].rstrip('/')}/v1/api/iserver/auth/status", verify=False, timeout=4)
            st_lbl = "CONNECTED" if r.ok else f"HTTP {r.status_code}"
        except Exception:
            st_lbl = "UNREACHABLE"
        cards.append(
            {
                "name": "IBKR Client Portal (Options/Futures)",
                "status": st_lbl,
                "detail": f"Gateway: {keys['ibkr_gateway_url']}",
            }
        )
    else:
        cards.append(
            {
                "name": "IBKR Client Portal (Options/Futures)",
                "status": "NOT CONFIGURED",
                "detail": "Optional local IBKR Gateway URL for live-paper Options & CME Micro Futures execution.",
            }
        )
    return cards
