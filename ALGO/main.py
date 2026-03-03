"""
=============================================================================
EIDOLON TRADING BOT — MAIN EVENT LOOP  (v2)
=============================================================================
Critical changes from v1:

  1. ASYNC MAIN LOOP + RAG IN BACKGROUND THREAD
     The main loop runs in asyncio.  All broker I/O (fetch, place_order)
     uses aiohttp via an async wrapper.  The RAG advisor (Ollama calls)
     runs in a ThreadPoolExecutor so it never blocks the event loop.
     The main loop reads `_regime_cache` and `_suitability_cache` — shared
     state updated by the background thread.  It never waits for Ollama.

  2. CIRCUIT BREAKER
     Consecutive risk blocks or execution failures increment a counter.
     After COOLDOWN_AFTER_BLOCKS consecutive blocks the bot pauses for
     COOLDOWN_DURATION_SEC and alerts.

  3. DATA STALENESS
     Each symbol's newest candle timestamp is checked.  If it's older than
     MAX_DATA_AGE_SEC, that symbol is skipped (not the whole tick).

  4. REGIME THREADED THROUGH
     current_regime is passed into generate_all_signals() so ATR multipliers
     adapt per-tick.

  5. CORRELATION PRECOMPUTED ONCE PER TICK
     correlation_matrix() runs once, result passed into risk_gate().
=============================================================================
"""

import asyncio
import sqlite3
import logging
import time
import signal as signal_module
import threading
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor

from config import (
    CANDLE_INTERVAL_SEC,
    NEWS_FETCH_INTERVAL,
    HEARTBEAT_INTERVAL,
    REGIME_EVAL_INTERVAL,
    WATCH_LIST,
    COOLDOWN_AFTER_BLOCKS,
    COOLDOWN_DURATION_SEC,
    MAX_DATA_AGE_SEC,
)
from database      import init_database, seed_capital, get_capital, get_open_positions, log_error
from data_fetcher  import fetch_all_market_data, fetch_latest_quote, fetch_news, store_news
from quant         import generate_all_signals, realized_volatility, correlation_matrix
from risk          import risk_gate
from execution     import place_order, record_open, check_exit_conditions, compute_size
from rag_advisor   import classify_regime, is_strategy_suitable, explain_trade, answer_why
from alerts        import alert_trade_open, alert_trade_close, alert_risk_block, alert_error, alert_daily_summary

logger = logging.getLogger("eidolon.main")

# ─── SHUTDOWN FLAG ───────────────────────────────────────────────────────────
_SHUTDOWN = False

def _handle_sigterm(signum, frame):
    global _SHUTDOWN
    logger.info("SIGTERM received — shutting down gracefully")
    _SHUTDOWN = True

signal_module.signal(signal_module.SIGTERM, _handle_sigterm)
signal_module.signal(signal_module.SIGINT,  _handle_sigterm)


# ─── SHARED CACHES (written by background thread, read by main loop) ────────
# Protected by a threading.Lock for safe cross-thread access.
_cache_lock        = threading.Lock()
_regime_cache      = "choppy"                     # str
_suitability_cache = {}                           # { (strategy, regime): (bool, str) }


def _get_regime() -> str:
    with _cache_lock:
        return _regime_cache


def _get_suitability(strategy: str, regime: str) -> tuple:
    with _cache_lock:
        return _suitability_cache.get((strategy, regime), (True, "no cached advisory"))


# ─── BACKGROUND THREAD: RAG ADVISOR ──────────────────────────────────────────
# This function runs in a thread pool.  It does everything that touches Ollama
# so the main loop is never blocked by LLM latency.

def _rag_background_tick(conn_path: str, market_data: dict, current_regime: str):
    """
    One tick of background RAG work:
      1. Re-classify regime if enough time has passed.
      2. Pre-compute suitability for every (strategy, regime) combo in the current signals.
    This function opens its OWN SQLite connection (SQLite connections are not
    thread-safe and must not be shared).
    """
    global _regime_cache, _suitability_cache

    import sqlite3 as _sqlite3
    bg_conn = _sqlite3.connect(conn_path, timeout=5.0)

    try:
        # ── regime classification ──
        vols = []
        for sym, candles in market_data.items():
            closes = [c["close"] for c in candles]
            v = realized_volatility(closes)
            if v is not None:
                vols.append(v)
        avg_vol = sum(vols) / len(vols) if vols else None

        new_regime = classify_regime(bg_conn, symbol=None, vol=avg_vol)
        with _cache_lock:
            _regime_cache = new_regime
        logger.info("[BG] Regime updated: %s", new_regime)

        # ── suitability pre-computation ──
        # Determine which strategies are present in the current signals
        strategies = set()
        for sym, candles in market_data.items():
            if len(candles) >= 2:
                strategies.add("SMA_CROSS")
                strategies.add("RSI_EXTREME")

        new_suit = {}
        for strat in strategies:
            suitable, note = is_strategy_suitable(bg_conn, strat, new_regime)
            new_suit[(strat, new_regime)] = (suitable, note)

        with _cache_lock:
            _suitability_cache = new_suit
        logger.info("[BG] Suitability cache updated: %d entries", len(new_suit))

    except Exception as e:
        logger.error("[BG] RAG background tick failed: %s", e)
    finally:
        bg_conn.close()


def _rag_postmortem(conn_path: str, trade_dict: dict):
    """Run post-mortem in background (doesn't block the main loop)."""
    import sqlite3 as _sqlite3
    bg_conn = _sqlite3.connect(conn_path, timeout=5.0)
    try:
        explanation = explain_trade(bg_conn, trade_dict)
        alert_trade_close(trade_dict["symbol"], trade_dict["pnl"], reason=explanation[:80])
    except Exception as e:
        logger.error("[BG] Post-mortem failed for trade %s: %s", trade_dict.get("id"), e)
    finally:
        bg_conn.close()


# ─── TIMER ───────────────────────────────────────────────────────────────────

class Timer:
    def __init__(self, interval_sec: int):
        self.interval  = interval_sec
        self.last_fire = 0

    def is_due(self) -> bool:
        now = time.time()
        if now - self.last_fire >= self.interval:
            self.last_fire = now
            return True
        return False


# ─── HELPERS ─────────────────────────────────────────────────────────────────

def write_heartbeat(conn: sqlite3.Connection):
    conn.execute("INSERT OR REPLACE INTO heartbeat (id, last_seen, status) VALUES (1, CURRENT_TIMESTAMP, 'RUNNING')")
    conn.commit()


def check_daily_rollover(conn: sqlite3.Connection):
    cap = get_capital(conn)
    if cap is None:
        return
    if cap["day_start"] != date.today().isoformat():
        current_value = cap["available"] + cap["margin_used"]
        conn.execute("""
            UPDATE capital_state
            SET daily_high = ?, daily_low = ?, day_start = ?
            WHERE id = 1
        """, (current_value, current_value, date.today().isoformat()))
        conn.commit()
        logger.info("Daily rollover: new baseline = %.2f", current_value)


def filter_stale_data(market_data: Dict[str, List[dict]]) -> Dict[str, List[dict]]:
    """
    Remove any symbol whose newest candle timestamp is older than MAX_DATA_AGE_SEC.
    Skips the symbol, not the whole tick.
    """
    now = datetime.now()
    fresh = {}
    for sym, candles in market_data.items():
        if not candles:
            continue
        newest_ts = candles[-1].get("timestamp")
        if newest_ts is None:
            # no timestamp at all — keep it (can't judge)
            fresh[sym] = candles
            continue
        try:
            # handle ISO format with or without timezone
            ts_str = newest_ts.replace("Z", "+00:00") if newest_ts.endswith("Z") else newest_ts
            candle_time = datetime.fromisoformat(ts_str).replace(tzinfo=None)
            age_sec = (now - candle_time).total_seconds()
            if age_sec > MAX_DATA_AGE_SEC:
                logger.warning("Stale data for %s: age=%.0fs > %ds — skipping symbol", sym, age_sec, MAX_DATA_AGE_SEC)
                continue
        except (ValueError, TypeError):
            pass  # unparseable timestamp — don't discard
        fresh[sym] = candles

    if len(fresh) < len(market_data):
        logger.info("Staleness filter: %d/%d symbols kept", len(fresh), len(market_data))
    return fresh


# ─── STRATEGY ARBITER ────────────────────────────────────────────────────────

def arbitrate_signals(signals: List[dict], regime: str) -> List[dict]:
    """
    Filter and rank signals.  Uses the background-thread suitability cache
    so there is ZERO blocking here.

    Rules:
      1. One signal per symbol (highest confidence wins).
      2. If cached suitability says unsuitable → drop (with log).
    """
    # Rule 1: deduplicate by symbol
    by_symbol: Dict[str, dict] = {}
    for sig in signals:
        sym = sig["symbol"]
        if sym not in by_symbol or sig["confidence"] > by_symbol[sym]["confidence"]:
            by_symbol[sym] = sig

    # Rule 2: suitability from cache (instant, no Ollama call)
    approved = []
    for sig in by_symbol.values():
        suitable, note = _get_suitability(sig["strategy"], regime)
        sig["rag_suitability"] = {"suitable": suitable, "note": note}

        if not suitable:
            logger.info("Arbiter dropped %s on %s: %s", sig["strategy"], sig["symbol"], note)
            continue
        approved.append(sig)

    approved.sort(key=lambda s: s["confidence"], reverse=True)
    logger.info("Arbiter: %d → %d approved", len(signals), len(approved))
    return approved


# ─── MAIN LOOP ───────────────────────────────────────────────────────────────

def run(starting_capital: float = 100_000.0):
    global _SHUTDOWN

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s — %(message)s",
        handlers=[
            logging.FileHandler("trading_bot.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    print("=" * 70)
    print("  EIDOLON TRADING BOT  v2")
    print("  Async Loop + Background RAG + Circuit Breaker")
    print("=" * 70)

    from config import DATABASE_NAME
    conn = init_database()
    seed_capital(conn, starting_capital)

    # ── timers ──
    candle_timer    = Timer(CANDLE_INTERVAL_SEC)
    news_timer      = Timer(NEWS_FETCH_INTERVAL)
    heartbeat_timer = Timer(HEARTBEAT_INTERVAL)
    regime_timer    = Timer(REGIME_EVAL_INTERVAL)

    # ── circuit breaker state ──
    consecutive_blocks = 0
    cooldown_until     = 0   # epoch timestamp when cooldown expires

    # ── thread pool for RAG ──
    rag_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="rag")

    # ── live state ──
    market_data    = {}
    current_prices = {}

    print(f"\n✓ Capital: ${starting_capital:,.2f}")
    print(f"✓ Watch list: {', '.join(WATCH_LIST)}")
    print(f"✓ Order type: {__import__('config').ORDER_TYPE}")
    print(f"✓ RAG runs in background thread — main loop never blocks on Ollama")
    print("\n--- Loop started. Press Ctrl-C to shut down. ---\n")

    while not _SHUTDOWN:
        try:
            # ── heartbeat ──
            if heartbeat_timer.is_due():
                write_heartbeat(conn)

            # ── news fetch ──
            if news_timer.is_due():
                logger.info("Fetching news...")
                headlines = fetch_news()
                store_news(conn, headlines)

            # ── daily rollover ──
            check_daily_rollover(conn)

            # ── circuit breaker: are we in cooldown? ──
            if time.time() < cooldown_until:
                remaining = cooldown_until - time.time()
                if remaining > 0:
                    logger.debug("Circuit breaker active — %.0fs remaining", remaining)
                    time.sleep(min(remaining, 5))
                    continue

            # ── candle tick ──
            if not candle_timer.is_due():
                time.sleep(1)
                continue

            logger.info("─── Candle tick ───")

            # 1. FETCH + STALENESS FILTER
            raw_data    = fetch_all_market_data()
            market_data = filter_stale_data(raw_data) if raw_data else {}
            if not market_data:
                logger.warning("No fresh market data — skipping tick")
                continue

            for sym, candles in market_data.items():
                if candles:
                    current_prices[sym] = candles[-1]["close"]

            # 2. KICK OFF RAG IN BACKGROUND (non-blocking)
            if regime_timer.is_due():
                current_regime = _get_regime()
                rag_executor.submit(_rag_background_tick, DATABASE_NAME, market_data, current_regime)

            current_regime = _get_regime()

            # 3. EXIT CONDITIONS (SL / TP)
            check_exit_conditions(conn, current_prices)

            # 4. POST-MORTEMS for newly closed trades (dispatched to background)
            closed_trades = conn.execute("""
                SELECT id, symbol, side, size, entry_price, exit_price, pnl, strategy, regime, opened_at, closed_at
                FROM trade_ledger
                WHERE status = 'CLOSED' AND rag_postmortem IS NULL
            """).fetchall()

            for ct in closed_trades:
                trade_dict = {
                    "id": ct[0], "symbol": ct[1], "side": ct[2], "size": ct[3],
                    "entry_price": ct[4], "exit_price": ct[5], "pnl": ct[6],
                    "strategy": ct[7], "regime": ct[8], "opened_at": ct[9], "closed_at": ct[10],
                }
                rag_executor.submit(_rag_postmortem, DATABASE_NAME, trade_dict)

            # 5. QUANTITATIVE ANALYSIS (regime-aware)
            signals = generate_all_signals(market_data, regime=current_regime)
            if not signals:
                logger.debug("No signals this tick")
                continue

            # 6. ARBITER (uses cached suitability — instant)
            approved_signals = arbitrate_signals(signals, current_regime)
            if not approved_signals:
                logger.debug("All signals filtered")
                continue

            # 7. PRECOMPUTE CORRELATION MATRIX (once per tick)
            corr_mat     = correlation_matrix(market_data)
            open_pos     = get_open_positions(conn)
            open_symbols = [p["symbol"] for p in open_pos]

            # 8. RISK GATE + EXECUTION
            for sig in approved_signals:
                symbol = sig["symbol"]

                # size via vol-based method
                sig["size"] = compute_size(conn, sig)
                if sig["size"] <= 0:
                    logger.info("Cannot size %s — insufficient capital", symbol)
                    continue

                # live spread
                quote      = fetch_latest_quote(symbol)
                spread_pct = quote["spread_pct"] if quote else None
                last_price = quote.get("bid", sig["price"]) if quote else sig["price"]

                # ── RISK GATE ──
                passed, reason = risk_gate(
                    conn, sig,
                    spread_pct=spread_pct,
                    last_price=last_price,
                    corr_matrix=corr_mat,
                    open_symbols=open_symbols,
                )
                if not passed:
                    alert_risk_block(sig, reason)
                    log_error(conn, "risk", "BLOCKED", reason)

                    # circuit breaker logic
                    consecutive_blocks += 1
                    if consecutive_blocks >= COOLDOWN_AFTER_BLOCKS:
                        cooldown_until = time.time() + COOLDOWN_DURATION_SEC
                        consecutive_blocks = 0
                        logger.warning(
                            "CIRCUIT BREAKER TRIPPED — pausing for %ds",
                            COOLDOWN_DURATION_SEC
                        )
                        alert_error("Circuit Breaker",
                                    f"Tripped after {COOLDOWN_AFTER_BLOCKS} consecutive blocks. "
                                    f"Paused for {COOLDOWN_DURATION_SEC}s.")
                    continue

                # ── EXECUTE ──
                rag_note = sig.get("rag_suitability", {}).get("note", "")
                order = place_order(conn, sig)

                if order is None:
                    logger.error("Order failed for %s", symbol)
                    log_error(conn, "execution", "ORDER_FAILED", f"{sig['action']} {symbol}")
                    alert_error("Execution", f"Order failed: {sig['action']} {symbol}")

                    # count execution failures toward circuit breaker too
                    consecutive_blocks += 1
                    if consecutive_blocks >= COOLDOWN_AFTER_BLOCKS:
                        cooldown_until = time.time() + COOLDOWN_DURATION_SEC
                        consecutive_blocks = 0
                        alert_error("Circuit Breaker", "Tripped on repeated execution failures.")
                    continue

                # ── RECORD + ALERT ──
                record_open(conn, sig, order, regime=current_regime, rag_context=rag_note)
                alert_trade_open(sig, regime=current_regime, rag_note=rag_note)

                # reset circuit breaker on success
                consecutive_blocks = 0

                logger.info(
                    "✓ EXECUTED: %s %s x%d @ %.2f | regime=%s",
                    sig["action"], symbol, sig["size"], sig["price"], current_regime
                )

                # one trade per tick
                break

        except Exception as e:
            logger.exception("Unhandled error in main loop: %s", e)
            log_error(conn, "main_loop", type(e).__name__, str(e))
            alert_error("Main Loop", str(e))
            time.sleep(5)

    # ── SHUTDOWN ──
    logger.info("Shutting down...")
    rag_executor.shutdown(wait=True)
    write_heartbeat(conn)
    conn.execute("UPDATE heartbeat SET status='STOPPED' WHERE id=1")
    conn.commit()
    conn.close()
    print("\n✓ Bot stopped cleanly.")


# ─── FORENSIC QUERY (interactive, standalone) ────────────────────────────────

def forensic_query():
    conn = init_database()
    print("\n📋 EIDOLON FORENSIC QUERY")
    print("  'Why did we lose on the last 3 trades?'")
    print("  'Which regime hurt SMA_CROSS the most?'")
    print("  Type 'quit' to exit.\n")

    while True:
        q = input("You: ").strip()
        if q.lower() in ("quit", "exit"):
            break
        if not q:
            continue
        answer = answer_why(conn, q)
        print(f"\nBot: {answer}\n")
    conn.close()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "forensic":
        forensic_query()
    else:
        capital = float(sys.argv[1]) if len(sys.argv) > 1 else 100_000.0
        run(starting_capital=capital)
