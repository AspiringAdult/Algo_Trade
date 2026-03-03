"""
=============================================================================
DATA FETCHER — FAST TRACK (Market) + SLOW TRACK (News/Context)
=============================================================================
Two independent data streams:

  FAST TRACK  → OHLCV candles from Alpaca.  Called every CANDLE_INTERVAL_SEC.
                Returns a dict { symbol: [candle, ...] }  ready for indicators.

  SLOW TRACK  → News headlines from NewsAPI.  Called every NEWS_FETCH_INTERVAL.
                Stores headlines in market_context table for RAG to query.

Neither track blocks the other.  If one fails, the other keeps running.
=============================================================================
"""

import logging
import time
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import requests

from config import (
    ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_BASE_URL,
    NEWS_API_KEY, WATCH_LIST,
    TRADE_FETCH_LIMIT, TRADE_CACHE_TTL_SEC, TRADE_FETCH_TIMEOUT,
)

logger = logging.getLogger("eidolon.data")


# ─── ALPACA HELPERS ──────────────────────────────────────────────────────────

def _alpaca_headers() -> dict:
    return {
        "APCA-API-KEY-ID":     ALPACA_API_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY,
    }


# ─── FAST TRACK: OHLCV ───────────────────────────────────────────────────────

def fetch_ohlcv(symbol: str, limit: int = 60) -> Optional[List[dict]]:
    """
    Fetch the last `limit` 1-minute bars for a symbol from Alpaca.
    Returns a list of dicts with keys: open, high, low, close, volume, timestamp.
    Returns None on any error (caller keeps going).
    """
    url = f"{ALPACA_BASE_URL}/v2/stocks/{symbol}/bars"
    params = {
        "limit":     limit,
        "timeframe": "1Min",
    }
    try:
        resp = requests.get(url, headers=_alpaca_headers(), params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        bars = []
        for bar in data.get("bars", []):
            bars.append({
                "timestamp": bar.get("t"),
                "open":      float(bar.get("o", 0)),
                "high":      float(bar.get("h", 0)),
                "low":       float(bar.get("l", 0)),
                "close":     float(bar.get("c", 0)),
                "volume":    int(bar.get("v", 0)),
            })
        logger.debug("Fetched %d bars for %s", len(bars), symbol)
        return bars

    except Exception as e:
        logger.warning("OHLCV fetch failed for %s: %s", symbol, e)
        return None


def fetch_all_market_data(symbols: List[str] = None) -> Dict[str, List[dict]]:
    """
    Fetch OHLCV for every symbol in the watch-list.
    Returns { symbol: [bars] }.  Missing symbols are simply absent from the dict.
    """
    if symbols is None:
        symbols = WATCH_LIST

    result = {}
    for sym in symbols:
        bars = fetch_ohlcv(sym)
        if bars:
            result[sym] = bars
    return result


def fetch_latest_quote(symbol: str) -> Optional[dict]:
    """
    Fetch the latest bid/ask quote for spread calculation.
    Returns { bid, ask, spread_pct } or None.
    """
    url = f"{ALPACA_BASE_URL}/v2/stocks/{symbol}/quotes/latest"
    try:
        resp = requests.get(url, headers=_alpaca_headers(), timeout=10)
        resp.raise_for_status()
        data = resp.json().get("quote", {})
        bid = float(data.get("bp", 0))
        ask = float(data.get("ap", 0))
        mid  = (bid + ask) / 2 if (bid + ask) > 0 else 1
        return {
            "bid":        bid,
            "ask":        ask,
            "spread_pct": (ask - bid) / mid,
        }
    except Exception as e:
        logger.warning("Quote fetch failed for %s: %s", symbol, e)
        return None



# ─── STREAM B: TICK DATA ─────────────────────────────────────────────────────
# Per-symbol TTL cache.  Shape: { symbol: {"fetched_at": float, "trades": [...]} }
# Stores raw trade dicts only.  No derived metrics cached here.
_TRADE_CACHE: Dict[str, dict] = {}


def _infer_taker_side(trades: List[dict]) -> List[dict]:
    """
    Walk the trade list in time order and stamp each trade with a taker_side
    based on price movement relative to the previous trade.

    Rules (standard Lee-Ready proxy):
        price > prev_price  →  "buy"   (buyer crossed the spread)
        price < prev_price  →  "sell"  (seller crossed the spread)
        price == prev_price →  None    (neutral — do not guess)

    The first trade in the sequence has no predecessor, so it stays None.
    The list is mutated in place and also returned for chaining.
    """
    prev_price = None
    for trade in trades:
        price = trade["price"]
        if prev_price is None:
            trade["taker_side"] = None          # no predecessor
        elif price > prev_price:
            trade["taker_side"] = "buy"
        elif price < prev_price:
            trade["taker_side"] = "sell"
        else:
            trade["taker_side"] = None          # equal — stay neutral
        prev_price = price
    return trades


def fetch_recent_trades(symbol: str) -> List[dict]:
    """
    Return the most recent trades for `symbol`, using a TTL cache to avoid
    hammering the broker API on every loop iteration.

    Cache logic:
        • If we have a cached entry for this symbol AND it is younger than
          TRADE_CACHE_TTL_SEC → return it immediately (zero network call).
        • Otherwise hit Alpaca, normalise, infer taker side, cache, return.

    Fail-soft contract:
        • Returns [] on ANY failure (network error, bad payload, timeout).
        • Never raises.  Callers treat [] as "no microstructure evidence"
          and degrade gracefully rather than crashing.

    Each trade dict contains exactly:
        price       float   – execution price
        size        int     – shares traded
        timestamp   str     – ISO-8601 millisecond timestamp from the exchange
        taker_side  str|None – "buy", "sell", or None (inferred)
    """
    now = time.time()

    # ── cache hit? ──
    cached = _TRADE_CACHE.get(symbol)
    if cached and (now - cached["fetched_at"]) < TRADE_CACHE_TTL_SEC:
        logger.debug("Trade cache HIT for %s (age=%.2fs)", symbol, now - cached["fetched_at"])
        return cached["trades"]

    # ── cache miss — fetch from Alpaca ──
    url = f"{ALPACA_BASE_URL}/v2/stocks/{symbol}/trades"
    params = {
        "limit":     TRADE_FETCH_LIMIT,
        "sort":      "desc",         # newest first (last N trades, not first N)
    }

    try:
        resp = requests.get(url, headers=_alpaca_headers(), params=params, timeout=TRADE_FETCH_TIMEOUT)
        resp.raise_for_status()
        raw = resp.json().get("trades", [])

        trades = []
        for t in raw:
            trades.append({
                "price":      float(t.get("p", 0)),
                "size":       int(t.get("s", 0)),
                "timestamp":  t.get("t", ""),      # ISO string, kept as-is
                "taker_side": None,                 # filled by inference below
            })

        # ── reverse to chronological order (oldest first) ──
        # We fetched desc (newest first) to get RECENT trades.
        # Now flip the list so taker-side inference walks forward in time.
        trades.reverse()

        # ── ordering sanity check ──
        # Alpaca returns asc by default; verify and warn if violated.
        # We do NOT sort — we preserve API order for same-timestamp trades.
        for i in range(1, len(trades)):
            if trades[i]["timestamp"] < trades[i - 1]["timestamp"]:
                logger.warning(
                    "Trade ordering violation at index %d for %s "
                    "(t[%d]=%s < t[%d]=%s). Preserving API order.",
                    i, symbol, i, trades[i]["timestamp"], i - 1, trades[i - 1]["timestamp"]
                )
                break   # one warning is enough; don't spam

        # ── infer taker side ──
        _infer_taker_side(trades)

        # ── write cache ──
        _TRADE_CACHE[symbol] = {
            "fetched_at": now,
            "trades":     trades,
        }

        logger.debug("Fetched %d trades for %s (fresh)", len(trades), symbol)
        return trades

    except Exception as e:
        # fail-soft: log and return empty.  Bot keeps running on candle data.
        logger.warning("Trade fetch failed for %s: %s", symbol, e)
        return []


def get_trade_freshness(symbol: str) -> Optional[float]:
    """
    Return the age in seconds of the cached trade data for `symbol`,
    or None if there is no cached entry at all.

    Intended for quant.py to discount confidence when tick data is stale:
        age = get_trade_freshness("AAPL")
        if age is not None and age > TRADE_CACHE_TTL_SEC * 2:
            confidence *= 0.5   # data is old, cut confidence
    """
    cached = _TRADE_CACHE.get(symbol)
    if cached is None:
        return None
    return time.time() - cached["fetched_at"]


# ─── SLOW TRACK: NEWS ────────────────────────────────────────────────────────

def fetch_news(symbols: List[str] = None) -> List[dict]:
    """
    Fetch recent news headlines from NewsAPI.
    Returns a list of { symbol (or None for macro), headline, source }.
    """
    if symbols is None:
        symbols = WATCH_LIST

    if not NEWS_API_KEY or NEWS_API_KEY == "YOUR_NEWSAPI_KEY":
        logger.debug("NewsAPI key not configured — skipping news fetch")
        return []

    all_headlines = []

    # ── per-symbol news ──
    for sym in symbols:
        try:
            resp = requests.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q":       sym,
                    "apiKey":  NEWS_API_KEY,
                    "pageSize": 5,
                    "sortBy":  "publishedAt",
                    "language": "en",
                },
                timeout=10
            )
            resp.raise_for_status()
            for article in resp.json().get("articles", []):
                all_headlines.append({
                    "symbol":   sym,
                    "headline": article.get("title", ""),
                    "source":   article.get("source", {}).get("name", ""),
                })
        except Exception as e:
            logger.warning("News fetch failed for %s: %s", sym, e)

    # ── macro news (market-wide) ──
    try:
        resp = requests.get(
            "https://newsapi.org/v2/top-headlines",
            params={
                "category": "business",
                "apiKey":   NEWS_API_KEY,
                "pageSize": 5,
                "language": "en",
            },
            timeout=10
        )
        resp.raise_for_status()
        for article in resp.json().get("articles", []):
            all_headlines.append({
                "symbol":   None,   # macro = no specific ticker
                "headline": article.get("title", ""),
                "source":   article.get("source", {}).get("name", ""),
            })
    except Exception as e:
        logger.warning("Macro news fetch failed: %s", e)

    logger.info("Fetched %d headlines", len(all_headlines))
    return all_headlines


def store_news(conn: sqlite3.Connection, headlines: List[dict]):
    """Persist headlines into market_context for RAG to query."""
    if not headlines:
        return
    conn.executemany(
        "INSERT INTO market_context (symbol, headline, source) VALUES (?,?,?)",
        [(h["symbol"], h["headline"], h["source"]) for h in headlines]
    )
    conn.commit()
    logger.debug("Stored %d headlines", len(headlines))


def get_recent_news(conn: sqlite3.Connection, symbol: str = None, hours: int = 24) -> List[str]:
    """
    Pull recent headlines from the DB.  If symbol is None, returns macro news.
    Used by the RAG advisor to build context.
    """
    cutoff = (datetime.now() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    if symbol:
        rows = conn.execute(
            "SELECT headline FROM market_context WHERE symbol=? AND fetched_at >= ? ORDER BY fetched_at DESC LIMIT 20",
            (symbol, cutoff)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT headline FROM market_context WHERE symbol IS NULL AND fetched_at >= ? ORDER BY fetched_at DESC LIMIT 20",
            (cutoff,)
        ).fetchall()
    return [r[0] for r in rows]
