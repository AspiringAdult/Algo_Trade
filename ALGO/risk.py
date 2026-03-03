"""
=============================================================================
RISK FIREWALL — v2
=============================================================================
New in v2 vs v1:
  • check_duplicate     — time-windowed: also scans trade_ledger for recent
                          attempts on the same symbol+side (not just open pos).
  • check_stop_distance — enforces MIN_STOP_DISTANCE_PCT.  If quant produced
                          a stop that's too close, it clamps it rather than
                          rejecting outright (prevents immediate SL hits).
  • check_daily_trade_cap — rejects if trades opened today >= MAX_DAILY_TRADES.
  • check_correlation   — if new symbol is highly correlated (> threshold)
                          with any existing open position, the signal's size
                          field is halved.  If halved size < 1 share, reject.
  • All checks still return (bool, str).  Gate still short-circuits.
=============================================================================
"""

import sqlite3
import logging
from datetime import datetime, timedelta
from typing import Tuple, Dict, List

from config import (
    MAX_DAILY_DRAWDOWN,
    MAX_POSITION_PCT,
    MIN_LIQUIDITY_SPREAD,
    MAX_OPEN_POSITIONS,
    FAT_FINGER_PRICE_PCT,
    MIN_STOP_DISTANCE_PCT,
    DUPLICATE_WINDOW_SEC,
    MAX_DAILY_TRADES,
    CORRELATION_THRESHOLD,
)
from database import get_capital, count_open_positions, get_open_positions

logger = logging.getLogger("eidolon.risk")


# ─── INDIVIDUAL CHECKS ───────────────────────────────────────────────────────

def check_drawdown(conn: sqlite3.Connection) -> Tuple[bool, str]:
    cap = get_capital(conn)
    if cap is None:
        return False, "Capital state not initialised"
    current_value = cap["available"] + cap["margin_used"]
    drawdown = (cap["daily_high"] - current_value) / cap["daily_high"] if cap["daily_high"] > 0 else 0
    if drawdown > MAX_DAILY_DRAWDOWN:
        return False, f"Daily drawdown breached: {drawdown:.2%} > {MAX_DAILY_DRAWDOWN:.2%}"
    return True, ""


def check_position_size(conn: sqlite3.Connection, signal: dict) -> Tuple[bool, str]:
    cap = get_capital(conn)
    if cap is None:
        return False, "Capital state not initialised"
    trade_value = signal["price"] * signal.get("size", 0)
    max_allowed = cap["total_capital"] * MAX_POSITION_PCT
    if trade_value > max_allowed:
        return False, f"Position size ${trade_value:.2f} > max ${max_allowed:.2f} ({MAX_POSITION_PCT:.0%} of capital)"
    return True, ""


def check_open_position_cap(conn: sqlite3.Connection) -> Tuple[bool, str]:
    count = count_open_positions(conn)
    if count >= MAX_OPEN_POSITIONS:
        return False, f"Open positions ({count}) at cap ({MAX_OPEN_POSITIONS})"
    return True, ""


def check_liquidity(spread_pct: float) -> Tuple[bool, str]:
    if spread_pct is None:
        return False, "Could not fetch spread data"
    if spread_pct > MIN_LIQUIDITY_SPREAD:
        return False, f"Spread {spread_pct:.2%} > threshold {MIN_LIQUIDITY_SPREAD:.2%}"
    return True, ""


def check_fat_finger(signal: dict, last_price: float) -> Tuple[bool, str]:
    if last_price <= 0:
        return False, "No last price available for sanity check"
    deviation = abs(signal["price"] - last_price) / last_price
    if deviation > FAT_FINGER_PRICE_PCT:
        return False, (
            f"Fat-finger: signal ${signal['price']:.2f} deviates {deviation:.2%} "
            f"from last ${last_price:.2f}"
        )
    return True, ""


def check_duplicate(conn: sqlite3.Connection, signal: dict) -> Tuple[bool, str]:
    """
    Two-layer duplicate prevention:
      1. Any currently open position on same symbol+side → reject.
      2. Any trade_ledger entry (OPEN *or* REJECTED) on same symbol+side
         within DUPLICATE_WINDOW_SEC → reject.  Catches re-submissions after
         a late broker rejection.
    """
    symbol = signal["symbol"]
    action = signal["action"]

    # layer 1: open positions
    row = conn.execute(
        "SELECT id FROM open_positions WHERE symbol = ? AND side = ?",
        (symbol, action)
    ).fetchone()
    if row:
        return False, f"Duplicate: open {action} on {symbol} exists"

    # layer 2: recent ledger activity within the time window
    cutoff = (datetime.now() - timedelta(seconds=DUPLICATE_WINDOW_SEC)).strftime("%Y-%m-%d %H:%M:%S")
    row = conn.execute("""
        SELECT id FROM trade_ledger
        WHERE symbol = ? AND side = ? AND opened_at >= ?
        ORDER BY opened_at DESC LIMIT 1
    """, (symbol, action, cutoff)).fetchone()
    if row:
        return False, (
            f"Duplicate: {action} {symbol} attempted within last "
            f"{DUPLICATE_WINDOW_SEC}s"
        )
    return True, ""


def check_stop_loss_valid(signal: dict) -> Tuple[bool, str]:
    """
    Validates stop-loss direction AND enforces a minimum distance from entry.
    If the stop is too close, it clamps it to MIN_STOP_DISTANCE_PCT rather
    than rejecting — this prevents quant edge cases from silently dying.
    """
    price = signal["price"]
    stop  = signal.get("stop_loss")

    if stop is None:
        return False, "No stop-loss specified"

    # direction check
    if signal["action"] == "BUY" and stop >= price:
        return False, f"BUY stop-loss (${stop}) must be below entry (${price})"
    if signal["action"] == "SELL" and stop <= price:
        return False, f"SELL stop-loss (${stop}) must be above entry (${price})"

    # minimum distance clamp
    min_dist = price * MIN_STOP_DISTANCE_PCT
    actual_dist = abs(price - stop)
    if actual_dist < min_dist:
        # clamp outward to the minimum
        if signal["action"] == "BUY":
            signal["stop_loss"] = round(price - min_dist, 4)
        else:
            signal["stop_loss"] = round(price + min_dist, 4)
        logger.info(
            "Stop-loss clamped from %.4f to %.4f (min_dist=%.4f)",
            stop, signal["stop_loss"], min_dist
        )

    return True, ""


def check_daily_trade_cap(conn: sqlite3.Connection) -> Tuple[bool, str]:
    """Reject if we've already opened MAX_DAILY_TRADES today."""
    from datetime import date
    today = date.today().isoformat()
    row = conn.execute("""
        SELECT COUNT(*) FROM trade_ledger
        WHERE date(opened_at) = ? AND status != 'REJECTED'
    """, (today,)).fetchone()
    count = row[0] if row else 0
    if count >= MAX_DAILY_TRADES:
        return False, f"Daily trade cap reached ({count}/{MAX_DAILY_TRADES})"
    return True, ""


def check_correlation(signal: dict, corr_matrix: Dict, open_symbols: List[str]) -> Tuple[bool, str]:
    """
    If the candidate symbol is highly correlated with any open position,
    halve the signal's size.  If that puts us below 1 share, reject entirely.

    corr_matrix comes from quant.correlation_matrix() — precomputed once per tick.
    """
    if not open_symbols or not corr_matrix:
        return True, ""   # no open positions or no correlation data → fine

    from quant import max_correlation_to_open
    max_corr = max_correlation_to_open(signal["symbol"], corr_matrix, open_symbols)

    if abs(max_corr) > CORRELATION_THRESHOLD:
        # halve the size
        original_size = signal.get("size", 0)
        new_size      = original_size // 2
        if new_size < 1:
            return False, (
                f"Correlation {max_corr:.2f} with open position exceeds "
                f"{CORRELATION_THRESHOLD} — would be <1 share after halving"
            )
        signal["size"] = new_size
        logger.info(
            "Correlation guard: %s corr=%.2f, size halved %d → %d",
            signal["symbol"], max_corr, original_size, new_size
        )
    return True, ""


# ─── MAIN GATE ───────────────────────────────────────────────────────────────

def risk_gate(
    conn: sqlite3.Connection,
    signal: dict,
    spread_pct: float = None,
    last_price: float = None,
    corr_matrix: Dict = None,
    open_symbols: List[str] = None,
) -> Tuple[bool, str]:
    """
    Run every risk check in priority order.  Short-circuits on first failure.

    New params vs v1:
      corr_matrix   — from quant.correlation_matrix()
      open_symbols  — list of symbols currently in open_positions
    """
    checks = [
        ("Drawdown",          lambda: check_drawdown(conn)),
        ("Daily Trade Cap",   lambda: check_daily_trade_cap(conn)),
        ("Open Position Cap", lambda: check_open_position_cap(conn)),
        ("Duplicate",         lambda: check_duplicate(conn, signal)),
        ("Position Size",     lambda: check_position_size(conn, signal)),
        ("Stop Loss Valid",   lambda: check_stop_loss_valid(signal)),
        ("Liquidity",         lambda: check_liquidity(spread_pct)),
        ("Fat Finger",        lambda: check_fat_finger(signal, last_price or signal["price"])),
        ("Correlation",       lambda: check_correlation(signal, corr_matrix or {}, open_symbols or [])),
    ]

    for name, check_fn in checks:
        passed, reason = check_fn()
        if not passed:
            logger.warning("RISK GATE BLOCKED [%s]: %s", name, reason)
            return False, f"[{name}] {reason}"

    logger.info("RISK GATE APPROVED: %s %s @ %.2f (size=%d)",
                signal["action"], signal["symbol"], signal["price"], signal.get("size", 0))
    return True, ""
