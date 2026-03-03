"""
=============================================================================
HEARTBEAT MONITOR
=============================================================================
Run this as a SEPARATE process (cron every 2 minutes, or a systemd timer).
It checks whether the main bot is still alive by reading the heartbeat table.

If the bot has been silent for > 3x HEARTBEAT_INTERVAL, it fires an alert.

Usage:
    python monitor.py

Exit codes:
    0 — bot is alive
    1 — bot is DEAD (or never started)
=============================================================================
"""

import sqlite3
import sys
import time
from datetime import datetime

# pull config without importing the full bot
sys.path.insert(0, ".")
from config import DATABASE_NAME, HEARTBEAT_INTERVAL, DISCORD_WEBHOOK_URL
from alerts import alert_error

STALENESS_THRESHOLD = HEARTBEAT_INTERVAL * 3   # seconds


def check_heartbeat() -> bool:
    """
    Returns True if the bot is alive, False if it's dead or missing.
    """
    try:
        conn = sqlite3.connect(DATABASE_NAME, timeout=5.0)
        row = conn.execute(
            "SELECT last_seen, status FROM heartbeat WHERE id=1"
        ).fetchone()
        conn.close()

        if row is None:
            print("❌ No heartbeat record found — bot has never started or DB is missing.")
            return False

        last_seen_str, status = row

        # parse timestamp
        try:
            last_seen = datetime.fromisoformat(last_seen_str)
        except ValueError:
            # SQLite sometimes returns slightly different formats
            last_seen = datetime.strptime(last_seen_str, "%Y-%m-%d %H:%M:%S")

        elapsed = (datetime.now() - last_seen).total_seconds()

        if status == "STOPPED":
            print(f"⚠️  Bot status is STOPPED (last seen {elapsed:.0f}s ago)")
            return False

        if elapsed > STALENESS_THRESHOLD:
            print(f"❌ DEAD: Last heartbeat was {elapsed:.0f}s ago (threshold: {STALENESS_THRESHOLD}s)")
            return False

        print(f"✓ Bot alive — last heartbeat {elapsed:.0f}s ago (status: {status})")
        return True

    except Exception as e:
        print(f"❌ Monitor error: {e}")
        return False


if __name__ == "__main__":
    alive = check_heartbeat()

    if not alive:
        alert_error("HEARTBEAT MONITOR", "Bot heartbeat is stale or missing — check if the process crashed.")
        sys.exit(1)

    sys.exit(0)
