"""
=============================================================================
ALERTS — THE BOT'S VOICE
=============================================================================
All external notifications go through here.  If DISCORD_WEBHOOK_URL is not
set, alerts are logged but not sent (zero noise in development).

Alert types:
  TRADE_OPEN      — a signal was approved and executed
  TRADE_CLOSE     — a position was closed (SL / TP / manual)
  RISK_BLOCK      — risk firewall vetoed a trade
  HEARTBEAT_MISS  — monitoring script detected a dead heartbeat
  DAILY_SUMMARY   — end-of-day performance snapshot
=============================================================================
"""

import logging
import requests
from typing import Optional

from config import DISCORD_WEBHOOK_URL

logger = logging.getLogger("eidolon.alerts")


def _send_webhook(message: str) -> bool:
    """Send a message to Discord via webhook. Returns True on success."""
    if not DISCORD_WEBHOOK_URL:
        logger.debug("No webhook configured — alert logged only: %s", message[:80])
        return False

    try:
        resp = requests.post(
            DISCORD_WEBHOOK_URL,
            json={"content": message},
            timeout=10,
        )
        resp.raise_for_status()
        return True
    except Exception as e:
        logger.error("Webhook send failed: %s", e)
        return False


# ─── ALERT BUILDERS ─────────────────────────────────────────────────────────

def alert_trade_open(signal: dict, regime: str, rag_note: str = ""):
    msg = (
        f"🟢 **TRADE OPENED**\n"
        f"  Symbol:   `{signal['symbol']}`\n"
        f"  Action:   `{signal['action']}`\n"
        f"  Strategy: `{signal['strategy']}`\n"
        f"  Price:    `${signal['price']:.2f}`\n"
        f"  Size:     `{signal.get('size', '?')} shares`\n"
        f"  SL / TP:  `${signal.get('stop_loss', '?')}` / `${signal.get('take_profit', '?')}`\n"
        f"  Regime:   `{regime}`\n"
    )
    if rag_note:
        msg += f"  RAG note: _{rag_note}_\n"
    _send_webhook(msg)
    logger.info("Alert sent: TRADE_OPEN %s %s", signal["action"], signal["symbol"])


def alert_trade_close(symbol: str, pnl: float, reason: str = ""):
    emoji = "🟢" if pnl >= 0 else "🔴"
    msg = (
        f"{emoji} **TRADE CLOSED**\n"
        f"  Symbol: `{symbol}`\n"
        f"  P&L:    `${pnl:.2f}`\n"
    )
    if reason:
        msg += f"  Reason: `{reason}`\n"
    _send_webhook(msg)
    logger.info("Alert sent: TRADE_CLOSE %s PnL=%.2f", symbol, pnl)


def alert_risk_block(signal: dict, reason: str):
    msg = (
        f"🛡️ **RISK BLOCK**\n"
        f"  Would-be trade: `{signal['action']} {signal['symbol']}` via `{signal['strategy']}`\n"
        f"  Blocked because: _{reason}_\n"
    )
    _send_webhook(msg)
    logger.info("Alert sent: RISK_BLOCK %s — %s", signal["symbol"], reason)


def alert_daily_summary(stats: dict):
    """
    stats dict expected keys:
      trades_opened, trades_closed, gross_pnl, win_count, loss_count, max_drawdown
    """
    win_rate = (
        stats["win_count"] / (stats["win_count"] + stats["loss_count"]) * 100
        if (stats["win_count"] + stats["loss_count"]) > 0 else 0
    )
    msg = (
        f"📊 **DAILY SUMMARY**\n"
        f"  Trades opened:  `{stats['trades_opened']}`\n"
        f"  Trades closed:  `{stats['trades_closed']}`\n"
        f"  Gross P&L:      `${stats['gross_pnl']:.2f}`\n"
        f"  Win rate:        `{win_rate:.1f}%`\n"
        f"  Max drawdown:   `{stats['max_drawdown']:.2%}`\n"
    )
    _send_webhook(msg)
    logger.info("Alert sent: DAILY_SUMMARY PnL=%.2f", stats["gross_pnl"])


def alert_error(component: str, message: str):
    msg = (
        f"⚠️ **ERROR in {component}**\n"
        f"  {message}\n"
    )
    _send_webhook(msg)
    logger.info("Alert sent: ERROR [%s]", component)
