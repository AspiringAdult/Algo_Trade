"""
=============================================================================
EXECUTION LAYER — v2
=============================================================================
Changes from v1:
  • Market orders replaced with limit + chase logic by default.
    ORDER_TYPE in config toggles behaviour.  Chase: submit at Ask, wait
    LIMIT_CHASE_DELAY_SEC, cancel if unfilled, resubmit at new Ask, repeat
    up to LIMIT_CHASE_ATTEMPTS times.
  • record_open / record_close wrapped in explicit BEGIN/COMMIT transactions.
    If any write fails, the whole sequence rolls back — no half-states.
  • compute_size now delegates to quant.vol_based_size() which uses ATR-based
    risk-dollar sizing instead of fixed percentage.
=============================================================================
"""

import sqlite3
import logging
import requests
import time
from datetime import datetime
from typing import Optional

from config import (
    ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_BASE_URL,
    ORDER_TYPE, LIMIT_CHASE_ATTEMPTS, LIMIT_CHASE_DELAY_SEC,
)

logger = logging.getLogger("eidolon.exec")


def _alpaca_headers() -> dict:
    return {
        "APCA-API-KEY-ID":     ALPACA_API_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY,
        "Content-Type":        "application/json",
    }


# ─── POSITION SIZING ─────────────────────────────────────────────────────────

def compute_size(conn: sqlite3.Connection, signal: dict) -> int:
    """
    Delegates to quant.vol_based_size() which sizes based on ATR stop distance.
    Falls back to 0 if capital state is missing.
    """
    from quant import vol_based_size

    row = conn.execute("SELECT available FROM capital_state WHERE id=1").fetchone()
    if row is None:
        logger.error("Capital state missing — cannot size position")
        return 0

    equity    = row[0]
    price     = signal["price"]
    stop_loss = signal.get("stop_loss", price)  # fallback = no risk sizing possible

    qty = vol_based_size(equity, price, stop_loss)
    logger.debug("Vol-based size: equity=%.2f price=%.2f stop=%.2f → %d shares", equity, price, stop_loss, qty)
    return qty


# ─── ALPACA ORDER HELPERS ────────────────────────────────────────────────────

def _fetch_ask(symbol: str) -> Optional[float]:
    """Get the current Ask price for limit order pricing."""
    url = f"{ALPACA_BASE_URL}/v2/stocks/{symbol}/quotes/latest"
    try:
        resp = requests.get(url, headers=_alpaca_headers(), timeout=10)
        resp.raise_for_status()
        data = resp.json().get("quote", {})
        ask = float(data.get("ap", 0))
        return ask if ask > 0 else None
    except Exception as e:
        logger.warning("Failed to fetch Ask for %s: %s", symbol, e)
        return None


def _submit_order(symbol: str, qty: int, side: str, order_type: str, limit_price: Optional[float] = None) -> Optional[dict]:
    """Low-level single order submission to Alpaca."""
    payload = {
        "symbol":        symbol,
        "qty":           str(qty),
        "side":          side,
        "type":          order_type,
        "time_in_force": "gtc" if order_type == "market" else "day",
    }
    if order_type == "limit" and limit_price:
        payload["limit_price"] = str(round(limit_price, 2))

    url = f"{ALPACA_BASE_URL}/v2/orders"
    try:
        resp = requests.post(url, json=payload, headers=_alpaca_headers(), timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.error("Order submission failed (%s %s): %s", side.upper(), symbol, e)
        return None


def _cancel_order(order_id: str) -> bool:
    """Cancel an existing order by ID."""
    url = f"{ALPACA_BASE_URL}/v2/orders/{order_id}"
    try:
        resp = requests.delete(url, headers=_alpaca_headers(), timeout=10)
        # 204 = success, 422 = already filled/cancelled (also fine)
        return resp.status_code in (200, 204, 422)
    except Exception as e:
        logger.error("Cancel failed for order %s: %s", order_id, e)
        return False


def _check_order_status(order_id: str) -> Optional[dict]:
    """Poll order status from Alpaca."""
    url = f"{ALPACA_BASE_URL}/v2/orders/{order_id}"
    try:
        resp = requests.get(url, headers=_alpaca_headers(), timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.warning("Order status check failed for %s: %s", order_id, e)
        return None


# ─── MAIN ENTRY: PLACE ORDER ─────────────────────────────────────────────────

def place_order(conn: sqlite3.Connection, signal: dict) -> Optional[dict]:
    """
    Submit an order to Alpaca.

    If ORDER_TYPE == "limit":
        1. Fetch current Ask.
        2. Submit limit order at Ask.
        3. Wait LIMIT_CHASE_DELAY_SEC.
        4. If not filled, cancel and resubmit at new Ask.
        5. Repeat up to LIMIT_CHASE_ATTEMPTS.  Give up if still unfilled.

    If ORDER_TYPE == "market":
        Submit a single market order (legacy behaviour, not recommended).
    """
    qty = signal.get("size", 0)
    if qty <= 0:
        qty = compute_size(conn, signal)
    if qty <= 0:
        logger.warning("Cannot size position for %s — skipping", signal["symbol"])
        return None
    signal["size"] = qty

    side   = "buy" if signal["action"] == "BUY" else "sell"
    symbol = signal["symbol"]

    # ── market order path (simple, legacy) ──
    if ORDER_TYPE == "market":
        order = _submit_order(symbol, qty, side, "market")
        if order:
            logger.info("Market order submitted: %s %s x%d", side.upper(), symbol, qty)
        return order

    # ── limit order + chase path ──
    for attempt in range(1, LIMIT_CHASE_ATTEMPTS + 1):
        ask = _fetch_ask(symbol)
        if ask is None:
            # fall back to signal price if we can't get a live quote
            ask = signal["price"]
            logger.warning("Could not fetch Ask for %s — using signal price %.2f", symbol, ask)

        # for a sell, price at Bid would be more appropriate, but Ask is
        # conservative (we accept slightly worse fill to guarantee execution)
        limit_price = ask if side == "buy" else signal["price"]

        order = _submit_order(symbol, qty, side, "limit", limit_price)
        if order is None:
            logger.error("Limit order submission failed on attempt %d/%d", attempt, LIMIT_CHASE_ATTEMPTS)
            continue

        order_id = order.get("id")
        logger.info("Limit order #%d: %s %s x%d @ %.2f (id=%s)",
                    attempt, side.upper(), symbol, qty, limit_price, order_id)

        # wait and check fill
        time.sleep(LIMIT_CHASE_DELAY_SEC)
        status = _check_order_status(order_id)

        if status and status.get("status") == "filled":
            logger.info("Order %s filled on attempt %d", order_id, attempt)
            # record actual fill price if available
            filled_price = status.get("filled_price")
            if filled_price:
                signal["price"] = float(filled_price)
                slippage = abs(float(filled_price) - limit_price)
                signal["slippage"] = slippage
            return status

        # not filled — cancel and chase
        if order_id:
            cancelled = _cancel_order(order_id)
            logger.info("Chase attempt %d: cancel=%s, will resubmit at new Ask", attempt, cancelled)

    # exhausted all chase attempts
    logger.warning("Limit chase exhausted for %s %s after %d attempts — aborting",
                   side.upper(), symbol, LIMIT_CHASE_ATTEMPTS)
    return None


# ─── RECORD THE TRADE (atomic transactions) ─────────────────────────────────

def record_open(conn: sqlite3.Connection, signal: dict, order: dict, regime: str, rag_context: str = ""):
    """
    Write to open_positions + trade_ledger + capital_state in a single
    transaction.  If any statement fails, nothing is committed.
    """
    now  = datetime.now().isoformat()
    cost = signal["price"] * signal["size"]
    slippage = signal.get("slippage", 0.0)

    try:
        conn.execute("BEGIN")

        conn.execute("""
            INSERT INTO open_positions
                (symbol, side, size, entry_price, stop_loss, take_profit, strategy, opened_at, regime_at_open)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            signal["symbol"], signal["action"], signal["size"], signal["price"],
            signal.get("stop_loss"), signal.get("take_profit"),
            signal["strategy"], now, regime,
        ))

        conn.execute("""
            INSERT INTO trade_ledger
                (symbol, side, size, entry_price, slippage, strategy, regime, rag_context, status, opened_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)
        """, (
            signal["symbol"], signal["action"], signal["size"], signal["price"],
            slippage, signal["strategy"], regime, rag_context, now,
        ))

        conn.execute("""
            UPDATE capital_state
            SET available   = available - ?,
                margin_used = margin_used + ?,
                daily_low   = MIN(daily_low, available - ?),
                updated_at  = CURRENT_TIMESTAMP
            WHERE id = 1
        """, (cost, cost, cost))

        conn.execute("COMMIT")
        logger.info("record_open committed: %s %s x%d @ %.2f (slippage=%.4f)",
                    signal["action"], signal["symbol"], signal["size"], signal["price"], slippage)

    except Exception as e:
        conn.execute("ROLLBACK")
        logger.error("record_open ROLLED BACK: %s", e)
        raise


def record_close(conn: sqlite3.Connection, symbol: str, exit_price: float, fees: float = 0.0):
    """
    Close a position atomically: update trade_ledger, delete from open_positions,
    return capital.  All-or-nothing.
    """
    pos = conn.execute(
        "SELECT id, side, size, entry_price FROM open_positions WHERE symbol = ? LIMIT 1",
        (symbol,)
    ).fetchone()

    if pos is None:
        logger.warning("No open position found for %s to close", symbol)
        return None

    pos_id, side, size, entry_price = pos
    pnl_per_share = (exit_price - entry_price) if side == "BUY" else (entry_price - exit_price)
    gross_pnl     = pnl_per_share * size
    net_pnl       = gross_pnl - fees
    now           = datetime.now().isoformat()
    proceeds      = exit_price * size
    original_cost = entry_price * size

    try:
        conn.execute("BEGIN")

        conn.execute("""
            UPDATE trade_ledger
            SET exit_price = ?, pnl = ?, fees = ?, status = 'CLOSED', closed_at = ?
            WHERE symbol = ? AND status = 'OPEN'
        """, (exit_price, net_pnl, fees, now, symbol))

        conn.execute("DELETE FROM open_positions WHERE id = ?", (pos_id,))

        conn.execute("""
            UPDATE capital_state
            SET available   = available + ?,
                margin_used = margin_used - ?,
                updated_at  = CURRENT_TIMESTAMP
            WHERE id = 1
        """, (proceeds, original_cost))

        conn.execute("COMMIT")
        logger.info("record_close committed: %s PnL=%.2f fees=%.2f", symbol, net_pnl, fees)
        return {"symbol": symbol, "pnl": net_pnl, "fees": fees, "exit_price": exit_price}

    except Exception as e:
        conn.execute("ROLLBACK")
        logger.error("record_close ROLLED BACK for %s: %s", symbol, e)
        raise


# ─── EXIT CONDITIONS ─────────────────────────────────────────────────────────

def check_exit_conditions(conn: sqlite3.Connection, current_prices: dict):
    """Scan open positions for SL/TP hits.  Each close is its own transaction."""
    from database import get_open_positions
    positions = get_open_positions(conn)

    for pos in positions:
        symbol = pos["symbol"]
        price  = current_prices.get(symbol)
        if price is None:
            continue

        hit_stop = False
        hit_take = False

        if pos["side"] == "BUY":
            if pos["stop_loss"] and price <= pos["stop_loss"]:
                hit_stop = True
            if pos["take_profit"] and price >= pos["take_profit"]:
                hit_take = True
        else:
            if pos["stop_loss"] and price >= pos["stop_loss"]:
                hit_stop = True
            if pos["take_profit"] and price <= pos["take_profit"]:
                hit_take = True

        if hit_stop:
            logger.info("STOP-LOSS hit: %s @ %.2f (stop=%.2f)", symbol, price, pos["stop_loss"])
            record_close(conn, symbol, price, fees=1.0)
        elif hit_take:
            logger.info("TAKE-PROFIT hit: %s @ %.2f (target=%.2f)", symbol, price, pos["take_profit"])
            record_close(conn, symbol, price, fees=1.0)
