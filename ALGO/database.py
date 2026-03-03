"""
=============================================================================
DATABASE — STATE PERSISTENCE & CRASH RECOVERY
=============================================================================
This is the single source of truth for the bot's state.
If the process dies and restarts, everything is rebuilt from here.

Tables:
  TRADING STATE        → open_positions, trade_ledger, capital_state
  SYSTEM HEALTH        → heartbeat, error_log
  PERFORMANCE          → daily_performance, strategy_stats
  RAG / MEMORY         → market_context (news), rag_audit_log
  (original tables)    → mind_chunks, conversation_memory, user_preferences,
                          ingestion_log  (kept for RAG advisor compatibility)
=============================================================================
"""

import sqlite3
import logging
from config import DATABASE_NAME

logger = logging.getLogger("eidolon.db")


def init_database() -> sqlite3.Connection:
    """
    Create every table the bot needs. All CREATE statements are IF NOT EXISTS
    so this is safe to call on every startup — it's idempotent.
    """
    conn = sqlite3.connect(DATABASE_NAME, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL")   # survive crashes mid-write
    conn.execute("PRAGMA foreign_keys=ON")
    c = conn.cursor()

    # ── TRADING STATE ────────────────────────────────────────────────────
    c.execute("""
        CREATE TABLE IF NOT EXISTS open_positions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol          TEXT    NOT NULL,
            side            TEXT    NOT NULL CHECK(side IN ('BUY','SELL')),
            size            REAL    NOT NULL,
            entry_price     REAL    NOT NULL,
            stop_loss       REAL,
            take_profit     REAL,
            strategy        TEXT    NOT NULL,
            opened_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            regime_at_open  TEXT
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS trade_ledger (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol          TEXT    NOT NULL,
            side            TEXT    NOT NULL CHECK(side IN ('BUY','SELL')),
            size            REAL    NOT NULL,
            entry_price     REAL    NOT NULL,
            exit_price      REAL,
            pnl             REAL,
            fees            REAL    DEFAULT 0,
            slippage        REAL    DEFAULT 0,
            strategy        TEXT    NOT NULL,
            regime          TEXT,
            rag_context     TEXT,            -- what RAG said at entry
            rag_postmortem  TEXT,            -- filled after close
            status          TEXT    NOT NULL CHECK(status IN ('OPEN','CLOSED','REJECTED')),
            opened_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            closed_at       TIMESTAMP,
            rejection_reason TEXT
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS capital_state (
            id              INTEGER PRIMARY KEY CHECK(id = 1),   -- singleton row
            total_capital   REAL    NOT NULL,
            available       REAL    NOT NULL,
            margin_used     REAL    NOT NULL DEFAULT 0,
            daily_high      REAL    NOT NULL,
            daily_low       REAL    NOT NULL,
            day_start       DATE    NOT NULL,
            updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ── SYSTEM HEALTH ────────────────────────────────────────────────────
    c.execute("""
        CREATE TABLE IF NOT EXISTS heartbeat (
            id              INTEGER PRIMARY KEY CHECK(id = 1),   -- singleton
            last_seen       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            status          TEXT    DEFAULT 'RUNNING'
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS error_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            component       TEXT    NOT NULL,
            error_type      TEXT    NOT NULL,
            message         TEXT    NOT NULL,
            logged_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ── PERFORMANCE ──────────────────────────────────────────────────────
    c.execute("""
        CREATE TABLE IF NOT EXISTS daily_performance (
            day             DATE    PRIMARY KEY,
            trades_opened   INTEGER DEFAULT 0,
            trades_closed   INTEGER DEFAULT 0,
            gross_pnl       REAL    DEFAULT 0,
            fees_total      REAL    DEFAULT 0,
            max_drawdown    REAL    DEFAULT 0,
            win_count       INTEGER DEFAULT 0,
            loss_count      INTEGER DEFAULT 0
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS strategy_stats (
            strategy        TEXT    NOT NULL,
            regime          TEXT    NOT NULL,
            wins            INTEGER DEFAULT 0,
            losses          INTEGER DEFAULT 0,
            total_pnl       REAL    DEFAULT 0,
            PRIMARY KEY (strategy, regime)
        )
    """)

    # ── RAG / MARKET CONTEXT ─────────────────────────────────────────────
    c.execute("""
        CREATE TABLE IF NOT EXISTS market_context (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol          TEXT,                        -- NULL = macro
            headline        TEXT    NOT NULL,
            source          TEXT,
            fetched_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS rag_audit_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            query           TEXT    NOT NULL,
            regime_result   TEXT,
            explanation     TEXT,
            trade_id        INTEGER REFERENCES trade_ledger(id),
            logged_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ── ORIGINAL RAG TABLES (kept intact for advisor compatibility) ──────
    c.execute("""
        CREATE TABLE IF NOT EXISTS mind_chunks (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            content         TEXT    NOT NULL,
            source_file     TEXT    NOT NULL,
            chunk_index     INTEGER NOT NULL,
            ingested_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            char_count      INTEGER,
            metadata        TEXT
        )
    """)
    c.execute("CREATE INDEX IF NOT EXISTS idx_source ON mind_chunks(source_file)")

    c.execute("""
        CREATE TABLE IF NOT EXISTS conversation_memory (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            summary         TEXT    NOT NULL,
            memory_type     TEXT,
            timestamp       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            importance      INTEGER DEFAULT 5
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS user_preferences (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            preference_key  TEXT    NOT NULL,
            preference_value TEXT   NOT NULL,
            created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS ingestion_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            source_file     TEXT    NOT NULL,
            chunks_added    INTEGER,
            chunks_failed   INTEGER DEFAULT 0,
            status          TEXT,
            status_detail   TEXT,
            ingested_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ── INDEXES FOR HOT PATHS ────────────────────────────────────────────
    c.execute("CREATE INDEX IF NOT EXISTS idx_positions_symbol ON open_positions(symbol)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_ledger_status   ON trade_ledger(status)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_ledger_symbol   ON trade_ledger(symbol)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_context_time    ON market_context(fetched_at)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_errors_time     ON error_log(logged_at)")

    conn.commit()
    logger.info("Database initialised (%s)", DATABASE_NAME)
    return conn


# ─── HELPERS ─────────────────────────────────────────────────────────────────

def seed_capital(conn: sqlite3.Connection, amount: float):
    """Write the starting capital row. Call once on first run."""
    from datetime import date
    conn.execute("""
        INSERT OR IGNORE INTO capital_state (id, total_capital, available, daily_high, daily_low, day_start)
        VALUES (1, ?, ?, ?, ?, ?)
    """, (amount, amount, amount, amount, date.today().isoformat()))
    conn.commit()


def get_capital(conn: sqlite3.Connection) -> dict:
    """Read the singleton capital row."""
    row = conn.execute("SELECT total_capital, available, margin_used, daily_high, daily_low, day_start FROM capital_state WHERE id=1").fetchone()
    if row is None:
        return None
    return {
        "total_capital": row[0],
        "available":     row[1],
        "margin_used":   row[2],
        "daily_high":    row[3],
        "daily_low":     row[4],
        "day_start":     row[5],
    }


def get_open_positions(conn: sqlite3.Connection) -> list:
    """Return all currently open positions."""
    rows = conn.execute("""
        SELECT id, symbol, side, size, entry_price, stop_loss, take_profit, strategy, opened_at, regime_at_open
        FROM open_positions
    """).fetchall()
    keys = ["id","symbol","side","size","entry_price","stop_loss","take_profit","strategy","opened_at","regime_at_open"]
    return [dict(zip(keys, r)) for r in rows]


def count_open_positions(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM open_positions").fetchone()[0]


def log_error(conn: sqlite3.Connection, component: str, error_type: str, message: str):
    conn.execute(
        "INSERT INTO error_log (component, error_type, message) VALUES (?,?,?)",
        (component, error_type, message)
    )
    conn.commit()
