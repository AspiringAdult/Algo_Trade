"""
=============================================================================
RAG ADVISOR — "THE BRAIN"
=============================================================================
This is the original Eidolon RAG system, repurposed.

What changed from main.py:
  - No input() loop.  No user-facing chat.
  - No action generation.  It never calls place_order.
  - The embedding model, FAISS index, chunking, and Ollama calls are
    carried over verbatim (same model, same normalization, same retry logic).

What it does now:
  1. classify_regime(news_headlines)  →  "high_vol" | "trending" | "choppy" | "news_driven"
  2. explain_trade(trade_record)      →  human-readable post-mortem string
  3. answer_why(query)                →  forensic query over past trades + context

Hard rule: RAG can read everything.  RAG can write explanations.
           RAG can NEVER trigger execution.
=============================================================================
"""

import sqlite3
import logging
import numpy as np
import faiss
import time
import tempfile
import shutil
import os
from typing import List, Optional, Tuple

import ollama
from sentence_transformers import SentenceTransformer

from config import (
    EMBEDDING_MODEL_NAME, EMBEDDING_DIMENSION,
    VECTOR_INDEX_FILE, DEFAULT_TOP_K, OLLAMA_MODEL,
)
from data_fetcher import get_recent_news

logger = logging.getLogger("eidolon.rag")

# ─── GLOBALS (same pattern as original main.py) ─────────────────────────────
_EMBEDDING_MODEL: Optional[SentenceTransformer] = None


def get_embedding_model() -> SentenceTransformer:
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
        _EMBEDDING_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info("Embedding model loaded")
    return _EMBEDDING_MODEL


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Identical to original main.py."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / (norms + 1e-10)


# ─── FAISS INDEX MANAGEMENT (carried over verbatim) ─────────────────────────

def create_faiss_index() -> faiss.Index:
    base = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
    return faiss.IndexIDMap(base)


def load_index(path: str) -> Optional[faiss.Index]:
    if os.path.exists(path):
        try:
            return faiss.read_index(path)
        except Exception as e:
            logger.error("Failed to load index %s: %s", path, e)
    return None


def save_index_atomic(index: faiss.Index, path: str):
    """Atomic write — same as original."""
    try:
        with tempfile.NamedTemporaryFile(mode="wb", delete=False, suffix=".faiss") as tmp:
            temp_path = tmp.name
            faiss.write_index(index, temp_path)
        shutil.move(temp_path, path)
    except Exception as e:
        logger.error("Index save failed: %s", e)
        if "temp_path" in dir() and os.path.exists(temp_path):
            os.remove(temp_path)
        raise


# ─── OLLAMA WRAPPER (carried over, with retry) ──────────────────────────────

def _call_ollama(prompt: str, temperature: float = 0.3, max_retries: int = 3) -> Optional[str]:
    """Simple wrapper. Returns the text content or None."""
    for attempt in range(max_retries):
        try:
            resp = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": temperature, "num_ctx": 4096},
            )
            return resp["message"]["content"].strip()
        except Exception as e:
            logger.warning("Ollama attempt %d/%d failed: %s", attempt + 1, max_retries, e)
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    logger.error("Ollama failed after %d attempts", max_retries)
    return None


# ─── 1. REGIME CLASSIFICATION ────────────────────────────────────────────────

VALID_REGIMES = {"high_vol", "trending", "choppy", "news_driven"}


def classify_regime(conn: sqlite3.Connection, symbol: str = None, vol: float = None) -> str:
    """
    Uses recent news + optional realized volatility to classify the current
    market regime via Ollama.

    Returns one of: high_vol | trending | choppy | news_driven
    Falls back to "choppy" if LLM fails.
    """
    # gather context
    ticker_news  = get_recent_news(conn, symbol=symbol, hours=6)  if symbol else []
    macro_news   = get_recent_news(conn, symbol=None,  hours=6)
    all_news     = ticker_news + macro_news

    if not all_news:
        logger.debug("No news available for regime classification")
        return "choppy"

    news_text = "\n".join(f"- {h}" for h in all_news[:15])
    vol_line  = f"\nRecent annualised volatility: {vol:.2%}" if vol else ""

    prompt = f"""You are a market regime classifier.  Based ONLY on these inputs, classify the market into exactly one regime.

Recent headlines:
{news_text}
{vol_line}

Regime definitions:
- high_vol: Elevated volatility, large price swings, uncertainty
- trending: Strong directional momentum, one-sided price action
- choppy:   Sideways, range-bound, no clear direction
- news_driven: A single macro event (earnings, FOMC, geopolitical) is dominating price action

Respond with ONLY one word: high_vol, trending, choppy, or news_driven."""

    result = _call_ollama(prompt, temperature=0.1)

    if result and result.lower().strip() in VALID_REGIMES:
        regime = result.lower().strip()
        logger.info("Regime classified as: %s (symbol=%s)", regime, symbol)
        return regime

    logger.warning("Regime classification returned invalid: '%s', defaulting to choppy", result)
    return "choppy"


# ─── 2. STRATEGY SUITABILITY CHECK ───────────────────────────────────────────

def is_strategy_suitable(conn: sqlite3.Connection, strategy: str, regime: str) -> Tuple[bool, str]:
    """
    Ask Ollama: given this regime, should we trust signals from this strategy?
    Returns (suitable: bool, explanation: str).

    This is advisory only — it does NOT block execution (that's risk.py's job).
    """
    prompt = f"""You are a trading advisor.  A quantitative strategy called "{strategy}" has generated a signal.
The current market regime is: {regime}

Quick assessment: Is "{strategy}" likely to perform well in a "{regime}" regime?
Answer in exactly two parts:
1) YES or NO
2) One sentence explaining why.

Format: YES/NO | explanation"""

    result = _call_ollama(prompt, temperature=0.2)
    if result is None:
        return True, "RAG unavailable — defaulting to suitable"

    parts = result.split("|", 1)
    suitable = "YES" in parts[0].upper()
    explanation = parts[1].strip() if len(parts) > 1 else parts[0].strip()
    return suitable, explanation


# ─── 3. POST-TRADE EXPLANATION (stored in trade_ledger.rag_postmortem) ───────

def explain_trade(conn: sqlite3.Connection, trade: dict) -> str:
    """
    After a trade closes, generate a forensic explanation.

    Input: trade dict from trade_ledger (must include symbol, strategy,
           entry_price, exit_price, pnl, opened_at, closed_at)
    Output: explanation string stored in the DB.
    """
    symbol    = trade.get("symbol", "?")
    strategy  = trade.get("strategy", "?")
    pnl       = trade.get("pnl", 0)
    opened    = trade.get("opened_at", "?")
    closed    = trade.get("closed_at", "?")

    # pull news that was live during the trade window
    news_at_open  = get_recent_news(conn, symbol=symbol, hours=2)
    macro_at_open = get_recent_news(conn, symbol=None,  hours=2)
    context_news  = "\n".join(f"- {h}" for h in (news_at_open + macro_at_open)[:10])

    outcome = "profitable" if pnl > 0 else "a loss" if pnl < 0 else "break-even"

    prompt = f"""A trade just closed.  Write a brief post-mortem (2-3 sentences).

Trade details:
- Symbol:      {symbol}
- Strategy:    {strategy}
- Entry price: ${trade.get('entry_price', 0):.2f}
- Exit price:  ${trade.get('exit_price', 0):.2f}
- P&L:         ${pnl:.2f} ({outcome})
- Opened:      {opened}
- Closed:      {closed}
- Regime:      {trade.get('regime', 'unknown')}

Market context (news around trade time):
{context_news if context_news else '(no news available)'}

Explain why this trade worked or failed, referencing the context above."""

    result = _call_ollama(prompt, temperature=0.4)
    explanation = result if result else "RAG explanation unavailable."

    # persist
    conn.execute(
        "UPDATE trade_ledger SET rag_postmortem = ? WHERE id = ?",
        (explanation, trade.get("id"))
    )
    conn.commit()

    # also store in audit log for future vector search
    conn.execute(
        "INSERT INTO rag_audit_log (query, explanation, trade_id) VALUES (?,?,?)",
        (f"postmortem:{symbol}:{strategy}", explanation, trade.get("id"))
    )
    conn.commit()

    logger.info("Post-mortem written for trade %s", trade.get("id"))
    return explanation


# ─── 4. FORENSIC QUERY ("Why did we…?") ─────────────────────────────────────

def answer_why(conn: sqlite3.Connection, query: str) -> str:
    """
    Free-form forensic query over past trades and audit logs.
    Example queries:
      "Why did we lose money on the last 3 trades?"
      "Which regime killed SMA_CROSS?"

    Pulls relevant audit logs + trade data, feeds to Ollama.
    """
    # pull recent closed trades
    trades = conn.execute("""
        SELECT symbol, strategy, regime, entry_price, exit_price, pnl, rag_postmortem
        FROM trade_ledger
        WHERE status = 'CLOSED'
        ORDER BY closed_at DESC
        LIMIT 10
    """).fetchall()

    trade_text = ""
    for t in trades:
        trade_text += (
            f"- {t[0]} | {t[1]} | regime={t[2]} | "
            f"entry=${t[3]:.2f} exit=${t[4]:.2f} PnL=${t[5]:.2f} | "
            f"note: {t[6] or 'none'}\n"
        )

    prompt = f"""You are a trading forensic analyst.  Answer this question using ONLY the data below.

Question: {query}

Recent closed trades:
{trade_text if trade_text else '(no closed trades yet)'}

Be specific.  Reference trade details.  If you cannot answer from the data, say so."""

    result = _call_ollama(prompt, temperature=0.3)
    return result if result else "Insufficient data to answer."
