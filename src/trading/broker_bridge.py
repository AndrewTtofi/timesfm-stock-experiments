from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import requests

from src.trading.live_tracker import fetch_latest_price_safe

DEFAULT_BROKER_KEYS_PATH = Path("data/broker_keys.json")
ALPACA_PAPER_URL = "https://paper-api.alpaca.markets/v2"
ALPACA_LIVE_URL = "https://api.alpaca.markets/v2"
ALPACA_DATA_URL = "https://data.alpaca.markets/v2"


def load_broker_keys(path: str | Path = DEFAULT_BROKER_KEYS_PATH) -> dict[str, str]:
    """Load strictly separated DEMO (Paper) and LIVE (Real Money) broker keys from local gitignored JSON or env."""
    stored: dict[str, str] = {}
    p = Path(path)
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                stored = {str(k): str(v) for k, v in raw.items()}
        except Exception:
            pass

    # Backward compatible: legacy alpaca_api_key maps strictly to DEMO (never LIVE!)
    demo_key = (
        stored.get("alpaca_demo_api_key")
        or stored.get("alpaca_api_key")
        or os.getenv("ALPACA_DEMO_API_KEY")
        or os.getenv("ALPACA_API_KEY", "")
    ).strip()
    demo_sec = (
        stored.get("alpaca_demo_secret_key")
        or stored.get("alpaca_secret_key")
        or os.getenv("ALPACA_DEMO_SECRET_KEY")
        or os.getenv("ALPACA_SECRET_KEY", "")
    ).strip()

    live_key = (stored.get("alpaca_live_api_key") or os.getenv("ALPACA_LIVE_API_KEY", "")).strip()
    live_sec = (stored.get("alpaca_live_secret_key") or os.getenv("ALPACA_LIVE_SECRET_KEY", "")).strip()

    return {
        "alpaca_demo_api_key": demo_key,
        "alpaca_demo_secret_key": demo_sec,
        "alpaca_live_api_key": live_key,
        "alpaca_live_secret_key": live_sec,
        "finnhub_api_key": (stored.get("finnhub_api_key") or os.getenv("FINNHUB_API_KEY", "")).strip(),
        "ibkr_demo_gateway_url": (
            stored.get("ibkr_demo_gateway_url")
            or stored.get("ibkr_gateway_url")
            or os.getenv("IBKR_DEMO_GATEWAY_URL")
            or os.getenv("IBKR_GATEWAY_URL", "")
        ).strip(),
        "ibkr_live_gateway_url": (
            stored.get("ibkr_live_gateway_url") or os.getenv("IBKR_LIVE_GATEWAY_URL", "")
        ).strip(),
    }


def save_broker_keys(
    alpaca_demo_api_key: str = "",
    alpaca_demo_secret_key: str = "",
    alpaca_live_api_key: str = "",
    alpaca_live_secret_key: str = "",
    finnhub_api_key: str = "",
    ibkr_demo_gateway_url: str = "",
    ibkr_live_gateway_url: str = "",
    path: str | Path = DEFAULT_BROKER_KEYS_PATH,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "alpaca_demo_api_key": alpaca_demo_api_key.strip(),
        "alpaca_demo_secret_key": alpaca_demo_secret_key.strip(),
        "alpaca_live_api_key": alpaca_live_api_key.strip(),
        "alpaca_live_secret_key": alpaca_live_secret_key.strip(),
        "finnhub_api_key": finnhub_api_key.strip(),
        "ibkr_demo_gateway_url": ibkr_demo_gateway_url.strip(),
        "ibkr_live_gateway_url": ibkr_live_gateway_url.strip(),
    }
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, p)


def _alpaca_endpoint_and_headers(
    account_mode: str,
    keys_path: str | Path = DEFAULT_BROKER_KEYS_PATH,
) -> tuple[str, dict[str, str]]:
    mode_u = account_mode.strip().upper()
    keys = load_broker_keys(keys_path)
    if mode_u == "LIVE":
        k, s = keys["alpaca_live_api_key"], keys["alpaca_live_secret_key"]
        if not k or not s:
            raise RuntimeError("Alpaca LIVE API keys are not configured. Enter your Live keys in Autopilot → Account Setup.")
        return ALPACA_LIVE_URL, {"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s}
    if mode_u == "DEMO":
        k, s = keys["alpaca_demo_api_key"], keys["alpaca_demo_secret_key"]
        if not k or not s:
            raise RuntimeError("Alpaca DEMO (Paper) API keys are not configured.")
        return ALPACA_PAPER_URL, {"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s}
    raise ValueError(f"Invalid account_mode={account_mode!r}; expected 'DEMO' or 'LIVE'.")


def fetch_realtime_quote(
    symbol: str,
    fallback: float = 0.0,
    keys_path: str | Path = DEFAULT_BROKER_KEYS_PATH,
) -> tuple[float, str]:
    """Fetch freshest quote using Finnhub -> Alpaca IEX (Demo or Live key) -> Yahoo Finance cascade."""
    sym = symbol.strip().upper()
    keys = load_broker_keys(keys_path)

    # 1. Finnhub real-time US quote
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

    # 2. Alpaca IEX real-time latest trade (read-only market data; prefers demo key, falls back to live key)
    alp_k = keys["alpaca_demo_api_key"] or keys["alpaca_live_api_key"]
    alp_s = keys["alpaca_demo_secret_key"] or keys["alpaca_live_secret_key"]
    if alp_k and alp_s and "=" not in sym and "-" not in sym:
        try:
            r = requests.get(
                f"{ALPACA_DATA_URL}/stocks/{sym}/trades/latest",
                headers={"APCA-API-KEY-ID": alp_k, "APCA-API-SECRET-KEY": alp_s},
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


def get_alpaca_account_info(
    account_mode: str = "DEMO",
    keys_path: str | Path = DEFAULT_BROKER_KEYS_PATH,
) -> dict[str, Any]:
    """Read-only fetch of Alpaca DEMO or LIVE account balances & open positions."""
    base_url, headers = _alpaca_endpoint_and_headers(account_mode, keys_path)
    acc_r = requests.get(f"{base_url}/account", headers=headers, timeout=8)
    if not acc_r.ok:
        raise RuntimeError(f"Alpaca {account_mode} account check failed ({acc_r.status_code}): {acc_r.text[:200]}")
    acc = acc_r.json()
    pos_r = requests.get(f"{base_url}/positions", headers=headers, timeout=8)
    positions = pos_r.json() if pos_r.ok and isinstance(pos_r.json(), list) else []

    eq = float(acc.get("equity") or 0.0)
    last_eq = float(acc.get("last_equity") or eq)
    day_pnl = eq - last_eq
    day_pnl_pct = (day_pnl / last_eq) * 100.0 if last_eq > 0 else 0.0
    return {
        "account_mode": account_mode.upper(),
        "endpoint": base_url,
        "account_number": str(acc.get("account_number") or ""),
        "status": str(acc.get("status") or ""),
        "cash": float(acc.get("cash") or 0.0),
        "buying_power": float(acc.get("buying_power") or 0.0),
        "equity": eq,
        "day_pnl": round(day_pnl, 2),
        "day_pnl_pct": round(day_pnl_pct, 2),
        "positions_count": len(positions),
        "positions": positions,
    }


def get_alpaca_market_clock(
    account_mode: str = "DEMO",
    keys_path: str | Path = DEFAULT_BROKER_KEYS_PATH,
) -> dict[str, Any]:
    """Fetch official US equity market open/closed status from Alpaca /v2/clock."""
    base_url, headers = _alpaca_endpoint_and_headers(account_mode, keys_path)
    r = requests.get(f"{base_url}/clock", headers=headers, timeout=8)
    if not r.ok:
        raise RuntimeError(f"Alpaca {account_mode} clock check failed ({r.status_code}): {r.text[:200]}")
    data = r.json()
    return {
        "is_open": bool(data.get("is_open", False)),
        "next_open": str(data.get("next_open") or ""),
        "next_close": str(data.get("next_close") or ""),
        "timestamp": str(data.get("timestamp") or ""),
    }


def get_alpaca_open_orders(
    account_mode: str = "DEMO",
    keys_path: str | Path = DEFAULT_BROKER_KEYS_PATH,
) -> list[dict[str, Any]]:
    """Fetch all currently open/pending Alpaca orders (including accepted off-hours orders)."""
    base_url, headers = _alpaca_endpoint_and_headers(account_mode, keys_path)
    r = requests.get(
        f"{base_url}/orders",
        headers=headers,
        params={"status": "open", "limit": 500},
        timeout=8,
    )
    if not r.ok:
        raise RuntimeError(f"Alpaca {account_mode} open orders check failed ({r.status_code}): {r.text[:200]}")
    data = r.json()
    return data if isinstance(data, list) else []


def extract_pending_order_symbols(open_orders: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Return (pending_buy_symbols, pending_market_sell_symbols) from Alpaca open orders.

    Protective bracket exit legs (limit/stop/stop_limit sells attached to filled positions) are
    intentionally excluded from pending_market_sell_symbols so legitimate SELL/TRIM signals can
    still cancel child legs and exit cleanly.
    """
    pending_buys: set[str] = set()
    pending_market_sells: set[str] = set()
    for o in open_orders:
        sym = str(o.get("symbol") or "").strip().upper()
        if not sym:
            continue
        side = str(o.get("side") or "").strip().lower()
        otype = str(o.get("type") or "").strip().lower()
        if side == "buy":
            pending_buys.add(sym)
        elif side == "sell" and otype == "market":
            pending_market_sells.add(sym)
    return pending_buys, pending_market_sells


def cancel_alpaca_order(
    order_id: str,
    account_mode: str = "DEMO",
    keys_path: str | Path = DEFAULT_BROKER_KEYS_PATH,
) -> bool:
    """Cancel a single open Alpaca order by ID."""
    base_url, headers = _alpaca_endpoint_and_headers(account_mode, keys_path)
    r = requests.delete(f"{base_url}/orders/{order_id}", headers=headers, timeout=8)
    return bool(r.ok)


def ratchet_alpaca_trailing_stop(
    ticker: str,
    held_qty: float,
    live_price: float,
    candidate_stop: float,
    open_orders: list[dict[str, Any]],
    account_mode: str = "DEMO",
    keys_path: str | Path = DEFAULT_BROKER_KEYS_PATH,
) -> tuple[bool, str]:
    """Ratchet an Alpaca stop-loss order upward (or attach a protective stop if none exists).

    - Never lowers an existing stop.
    - Never sets a stop above 99.5% of live_price (avoids immediate accidental market fill).
    - Uses ``PATCH /v2/orders/{id}`` when an existing stop leg is present; otherwise attaches
      a GTC whole-share stop order only if no other sell order is locking those shares.
    """
    sym = ticker.strip().upper()
    new_stop = round(float(candidate_stop), 2)
    if new_stop <= 0 or live_price <= 0 or new_stop >= round(live_price * 0.995, 2):
        return False, ""

    base_url, headers = _alpaca_endpoint_and_headers(account_mode, keys_path)
    sym_sell_orders = [
        o
        for o in open_orders
        if str(o.get("symbol") or "").strip().upper() == sym
        and str(o.get("side") or "").strip().lower() == "sell"
    ]
    stop_orders = [
        o for o in sym_sell_orders if str(o.get("type") or "").strip().lower() in ("stop", "stop_limit")
    ]

    if stop_orders:
        updated_any = False
        notes: list[str] = []
        for so in stop_orders:
            oid = str(so.get("id") or "")
            old_stop = float(so.get("stop_price") or 0.0)
            if not oid or new_stop <= old_stop + 0.01:
                continue
            r = requests.patch(
                f"{base_url}/orders/{oid}",
                headers=headers,
                json={"stop_price": f"{new_stop:.2f}"},
                timeout=8,
            )
            if r.ok:
                updated_any = True
                notes.append(f"${old_stop:,.2f} → ${new_stop:,.2f}")
        if updated_any:
            return True, f"Alpaca trailing stop ratcheted UP on {sym}: {', '.join(notes)} (live ${live_price:,.2f})."
        return False, ""

    # No open stop order: attach a protective GTC stop for whole shares only if nothing else holds them
    whole_shares = int(math.floor(float(held_qty)))
    if whole_shares >= 1 and not sym_sell_orders:
        r = requests.post(
            f"{base_url}/orders",
            headers=headers,
            json={
                "symbol": sym,
                "qty": str(whole_shares),
                "side": "sell",
                "type": "stop",
                "stop_price": f"{new_stop:.2f}",
                "time_in_force": "gtc",
            },
            timeout=8,
        )
        if r.ok:
            return True, f"Attached protective Alpaca GTC stop on {sym} ({whole_shares} sh @ ${new_stop:,.2f}, live ${live_price:,.2f})."
    return False, ""


def _cancel_open_alpaca_orders_for_symbol(
    base_url: str,
    headers: dict[str, str],
    sym: str,
) -> int:
    """Cancel any open/pending Alpaca orders for a single symbol. Returns count cancelled."""
    cancelled = 0
    try:
        open_r = requests.get(
            f"{base_url}/orders",
            headers=headers,
            params={"status": "open", "symbols": sym},
            timeout=8,
        )
        if open_r.ok and isinstance(open_r.json(), list):
            for o in open_r.json():
                oid = o.get("id")
                if oid:
                    del_r = requests.delete(f"{base_url}/orders/{oid}", headers=headers, timeout=6)
                    if del_r.ok:
                        cancelled += 1
    except Exception:
        pass
    return cancelled


def _close_alpaca_position_atomic(
    base_url: str,
    headers: dict[str, str],
    sym: str,
    account_mode: str,
) -> dict[str, object]:
    """Atomically cancel child bracket/stop orders and liquidate 100% of an open Alpaca position."""
    resp = requests.delete(
        f"{base_url}/positions/{sym}",
        headers=headers,
        params={"cancel_orders": "true"},
        timeout=10,
    )
    if not resp.ok:
        raise RuntimeError(
            f"Alpaca {account_mode} close position {sym} rejected ({resp.status_code}): {resp.text[:250]}"
        )
    return resp.json()


def submit_alpaca_order(
    ticker: str,
    side: str,
    notional_dollars: float,
    entry_price: float,
    account_mode: str = "DEMO",
    stop_loss: float | None = None,
    take_profit: float | None = None,
    keys_path: str | Path = DEFAULT_BROKER_KEYS_PATH,
    close_position: bool = False,
) -> dict[str, object]:
    """Submit an order strictly to Alpaca Paper (DEMO) or Alpaca Live (LIVE).

    For SELL orders:
    - When ``close_position=True`` (or the requested notional is >=98.5% of the live Alpaca position),
      uses Alpaca's atomic ``DELETE /v2/positions/{symbol}?cancel_orders=true`` endpoint so fractional
      price-tick rounding never requests more shares than held (preventing HTTP 40310000 rejections).
    - For partial trims, cancels open child legs and submits an exact share ``qty`` capped strictly
      at the live held quantity (and refuses to short if the position is already closed).
    """
    base_url, headers = _alpaca_endpoint_and_headers(account_mode, keys_path)
    sym = ticker.strip().upper()
    side_l = side.strip().lower()
    whole_qty = int(notional_dollars // entry_price) if entry_price > 0 else 0

    if side_l == "sell":
        if close_position:
            return _close_alpaca_position_atomic(base_url, headers, sym, account_mode)

        # Inspect live position so partial trims never overshoot available shares or short a closed position
        held_qty: float | None = None
        live_pos_price: float = entry_price
        try:
            pos_r = requests.get(f"{base_url}/positions/{sym}", headers=headers, timeout=8)
            if pos_r.status_code == 404:
                raise RuntimeError(
                    f"Alpaca {account_mode} has no open position in {sym} (404) — skipping SELL to avoid shorting."
                )
            if pos_r.ok and isinstance(pos_r.json(), dict):
                pos_data = pos_r.json()
                held_qty = float(pos_data.get("qty") or 0.0)
                cur_p = float(pos_data.get("current_price") or 0.0)
                if cur_p > 0:
                    live_pos_price = cur_p
        except RuntimeError:
            raise
        except Exception:
            held_qty = None

        if held_qty is not None:
            if held_qty <= 1e-8:
                raise RuntimeError(
                    f"Alpaca {account_mode} held qty for {sym} is 0 — skipping SELL to avoid shorting."
                )
            ref_price = live_pos_price if live_pos_price > 0 else entry_price
            desired_qty = (notional_dollars / ref_price) if ref_price > 0 else held_qty
            # Full exit (or within 1.5% / overshooting due to quote tick): close atomically
            if desired_qty >= held_qty * 0.985:
                return _close_alpaca_position_atomic(base_url, headers, sym, account_mode)

            # Partial TRIM: release any held bracket legs, then sell exact floored share qty <= held_qty
            cancelled = _cancel_open_alpaca_orders_for_symbol(base_url, headers, sym)
            if cancelled > 0:
                time.sleep(0.25)

            if held_qty >= 1.0 and abs(held_qty - round(held_qty)) < 1e-6 and desired_qty >= 1.0:
                sell_qty_str = str(min(int(math.floor(desired_qty)), int(round(held_qty))))
            else:
                safe_qty = min(math.floor(desired_qty * 1_000_000) / 1_000_000, held_qty)
                if safe_qty <= 1e-6:
                    return _close_alpaca_position_atomic(base_url, headers, sym, account_mode)
                sell_qty_str = f"{safe_qty:.6f}".rstrip("0").rstrip(".")

            body: dict[str, object] = {
                "symbol": sym,
                "qty": sell_qty_str,
                "side": "sell",
                "type": "market",
                "time_in_force": "day",
            }
            resp = requests.post(f"{base_url}/orders", headers=headers, json=body, timeout=10)
            if not resp.ok:
                raise RuntimeError(f"Alpaca {account_mode} order rejected ({resp.status_code}): {resp.text[:250]}")
            return resp.json()

        # Fallback if GET /positions/{sym} was temporarily unavailable: release child orders first
        cancelled = _cancel_open_alpaca_orders_for_symbol(base_url, headers, sym)
        if cancelled > 0:
            time.sleep(0.25)

    if side_l == "buy" and whole_qty >= 1 and stop_loss and take_profit and stop_loss < entry_price < take_profit:
        body = {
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

    resp = requests.post(f"{base_url}/orders", headers=headers, json=body, timeout=10)
    if not resp.ok:
        raise RuntimeError(f"Alpaca {account_mode} order rejected ({resp.status_code}): {resp.text[:250]}")
    return resp.json()


# Backward-compatible alias strictly locked to DEMO (paper)
def submit_alpaca_paper_bracket_order(
    ticker: str,
    side: str,
    notional_dollars: float,
    entry_price: float,
    stop_loss: float | None = None,
    take_profit: float | None = None,
) -> dict[str, object]:
    return submit_alpaca_order(
        ticker=ticker,
        side=side,
        notional_dollars=notional_dollars,
        entry_price=entry_price,
        account_mode="DEMO",
        stop_loss=stop_loss,
        take_profit=take_profit,
    )


def emergency_cancel_and_flatten_alpaca(
    account_mode: str = "DEMO",
    close_positions: bool = True,
    keys_path: str | Path = DEFAULT_BROKER_KEYS_PATH,
) -> list[str]:
    """Cancel all open Alpaca orders (and optionally liquidate positions) during Master Kill-Switch."""
    base_url, headers = _alpaca_endpoint_and_headers(account_mode, keys_path)
    msgs: list[str] = []
    r_ord = requests.delete(f"{base_url}/orders", headers=headers, timeout=10)
    msgs.append(f"Alpaca {account_mode}: Cancel open orders → HTTP {r_ord.status_code}")
    if close_positions:
        r_pos = requests.delete(f"{base_url}/positions", headers=headers, timeout=10)
        msgs.append(f"Alpaca {account_mode}: Flatten open positions → HTTP {r_pos.status_code}")
    return msgs


def get_broker_connectivity_status(
    account_mode: str = "DEMO",
    keys_path: str | Path = DEFAULT_BROKER_KEYS_PATH,
) -> list[dict[str, str]]:
    """Return separate connection health cards for DEMO and LIVE accounts."""
    keys = load_broker_keys(keys_path)
    cards: list[dict[str, str]] = []

    if account_mode.upper() == "DEMO":
        cards.append(
            {
                "name": "DEMO · Local SQLite Paper Engine",
                "status": "CONNECTED",
                "detail": "Built-in Stocks/ETFs + Options + Futures virtual simulator ($0 keys).",
            }
        )
        if keys["alpaca_demo_api_key"] and keys["alpaca_demo_secret_key"]:
            try:
                info = get_alpaca_account_info("DEMO", keys_path)
                cards.append(
                    {
                        "name": "DEMO · Alpaca Paper API",
                        "status": "CONNECTED",
                        "detail": f"Paper Equity ${info['equity']:,.2f} · Cash ${info['cash']:,.2f} · {info['positions_count']} open pos.",
                    }
                )
            except Exception as exc:
                cards.append({"name": "DEMO · Alpaca Paper API", "status": "ERROR", "detail": str(exc)[:90]})
        else:
            cards.append(
                {
                    "name": "DEMO · Alpaca Paper API",
                    "status": "NOT CONFIGURED",
                    "detail": "Optional free Alpaca Paper keys for broker-side paper bracket orders.",
                }
            )
        ibkr_url = keys["ibkr_demo_gateway_url"]
        ibkr_lbl = "DEMO · IBKR Paper Gateway"
    else:
        if keys["alpaca_live_api_key"] and keys["alpaca_live_secret_key"]:
            try:
                info = get_alpaca_account_info("LIVE", keys_path)
                cards.append(
                    {
                        "name": "LIVE · Alpaca Real-Money API",
                        "status": "CONNECTED",
                        "detail": f"REAL Equity ${info['equity']:,.2f} · Buying Power ${info['buying_power']:,.2f} · {info['positions_count']} open pos.",
                    }
                )
            except Exception as exc:
                cards.append({"name": "LIVE · Alpaca Real-Money API", "status": "ERROR", "detail": str(exc)[:90]})
        else:
            cards.append(
                {
                    "name": "LIVE · Alpaca Real-Money API",
                    "status": "NOT CONFIGURED",
                    "detail": "Add your Alpaca LIVE API keys below when you are ready to connect a real funded account.",
                }
            )
        ibkr_url = keys["ibkr_live_gateway_url"]
        ibkr_lbl = "LIVE · IBKR Real-Money Gateway"

    if ibkr_url:
        try:
            r = requests.get(f"{ibkr_url.rstrip('/')}/v1/api/iserver/auth/status", verify=False, timeout=4)
            st_lbl = "CONNECTED" if r.ok else f"HTTP {r.status_code}"
        except Exception:
            st_lbl = "UNREACHABLE"
        cards.append({"name": ibkr_lbl, "status": st_lbl, "detail": f"Gateway: {ibkr_url}"})
    else:
        cards.append(
            {
                "name": ibkr_lbl,
                "status": "NOT CONFIGURED",
                "detail": "Optional IBKR Client Portal URL for Options & CME Micro Futures.",
            }
        )

    cards.append(
        {
            "name": "Market Data · Finnhub Real-Time",
            "status": "CONFIGURED" if keys["finnhub_api_key"] else "NOT CONFIGURED",
            "detail": (
                "Sub-second US stock quotes active (read-only)."
                if keys["finnhub_api_key"]
                else "Optional free Finnhub key for real-time US stock quotes (Yahoo Finance active by default)."
            ),
        }
    )
    return cards
