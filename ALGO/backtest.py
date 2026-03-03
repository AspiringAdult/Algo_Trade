"""
=============================================================================
BACKTEST ENGINE
=============================================================================
Runs the EXACT same quant → risk → execution logic against historical data.
No broker calls.  No network.  Pure replay.

Usage:
    # with a CSV of 1-min OHLCV data:
    python backtest.py data/AAPL_1min.csv

CSV format expected (header required):
    timestamp,open,high,low,close,volume

The backtest:
  • Feeds candles one-by-one into generate_all_signals() (same code as live).
  • Runs risk checks (same logic, simulated capital state).
  • Simulates fills at close price + a configurable slippage model.
  • Tracks P&L, drawdown, win rate, strategy-by-regime breakdown.
  • Prints a summary report at the end.

No LLM / RAG calls during backtest (regime is set manually or cycled).
This is intentional — you backtest the math, not the LLM.
=============================================================================
"""

import csv
import logging
import math
import sys
from datetime import datetime
from typing import List, Dict, Optional, Tuple

from config import (
    MAX_DAILY_DRAWDOWN,
    MAX_POSITION_PCT,
    MAX_OPEN_POSITIONS,
    MIN_STOP_DISTANCE_PCT,
    RISK_PER_TRADE_PCT,
    REGIME_ATR_MULTIPLIERS,
    WATCH_LIST,
)
from quant import generate_all_signals, vol_based_size, correlation_matrix

logger = logging.getLogger("eidolon.backtest")

# ─── SIMULATED SLIPPAGE MODEL ────────────────────────────────────────────────
# Simple: fill price = close ± SLIPPAGE_BPS basis points
SLIPPAGE_BPS = 5   # 5 bps = 0.05 %
FEE_PER_TRADE = 1.0  # $1 flat commission per trade (conservative)


def _apply_slippage(price: float, action: str) -> float:
    """Buyer pays slightly more, seller receives slightly less."""
    slippage = price * (SLIPPAGE_BPS / 10_000)
    return price + slippage if action == "BUY" else price - slippage


# ─── DATA LOADER ─────────────────────────────────────────────────────────────

def load_csv(filepath: str) -> List[dict]:
    """
    Load a CSV into the same candle-dict format the live system uses.
    Tolerant of extra columns — only reads timestamp, open, high, low, close, volume.
    """
    candles = []
    with open(filepath, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                candles.append({
                    "timestamp": row.get("timestamp", row.get("date", "")),
                    "open":      float(row.get("open",  row.get("Open",  0))),
                    "high":      float(row.get("high",  row.get("High",  0))),
                    "low":       float(row.get("low",   row.get("Low",   0))),
                    "close":     float(row.get("close", row.get("Close", 0))),
                    "volume":    int(float(row.get("volume", row.get("Volume", 0)))),
                })
            except (ValueError, KeyError) as e:
                logger.warning("Skipped malformed row: %s", e)
    logger.info("Loaded %d candles from %s", len(candles), filepath)
    return candles


# ─── SIMULATED POSITION STATE ────────────────────────────────────────────────

class SimPosition:
    def __init__(self, symbol, action, size, entry_price, stop_loss, take_profit, strategy, regime):
        self.symbol      = symbol
        self.action      = action
        self.size        = size
        self.entry_price = entry_price
        self.stop_loss   = stop_loss
        self.take_profit = take_profit
        self.strategy   = strategy
        self.regime     = regime


class BacktestState:
    def __init__(self, starting_capital: float):
        self.capital        = starting_capital
        self.peak_capital   = starting_capital
        self.max_drawdown   = 0.0
        self.open_positions: List[SimPosition] = []
        self.trade_log: List[dict] = []       # closed trades
        self.rejected_log: List[dict] = []    # blocked by risk


# ─── SIMULATED RISK CHECKS ───────────────────────────────────────────────────

def _sim_risk_check(state: BacktestState, signal: dict) -> Tuple[bool, str]:
    """Mirror of risk.py checks, but against SimPosition state."""
    # drawdown
    current_value = state.capital
    if state.peak_capital > 0:
        dd = (state.peak_capital - current_value) / state.peak_capital
        if dd > MAX_DAILY_DRAWDOWN:
            return False, f"Drawdown {dd:.2%} > {MAX_DAILY_DRAWDOWN:.2%}"

    # open position cap
    if len(state.open_positions) >= MAX_OPEN_POSITIONS:
        return False, f"Open positions at cap ({MAX_OPEN_POSITIONS})"

    # duplicate
    for pos in state.open_positions:
        if pos.symbol == signal["symbol"] and pos.action == signal["action"]:
            return False, f"Duplicate: open {signal['action']} on {signal['symbol']}"

    # position size
    trade_value = signal["price"] * signal.get("size", 0)
    max_allowed = state.capital * MAX_POSITION_PCT  # use current equity as base
    if trade_value > max_allowed:
        return False, f"Size ${trade_value:.2f} > max ${max_allowed:.2f}"

    # stop-loss validity + min distance
    stop = signal.get("stop_loss")
    if stop is None:
        return False, "No stop-loss"
    price = signal["price"]
    if signal["action"] == "BUY" and stop >= price:
        return False, "BUY stop >= price"
    if signal["action"] == "SELL" and stop <= price:
        return False, "SELL stop <= price"
    min_dist = price * MIN_STOP_DISTANCE_PCT
    if abs(price - stop) < min_dist:
        # clamp
        if signal["action"] == "BUY":
            signal["stop_loss"] = round(price - min_dist, 4)
        else:
            signal["stop_loss"] = round(price + min_dist, 4)

    # capital sufficiency
    if trade_value > state.capital:
        return False, "Insufficient capital"

    return True, ""


# ─── CORE REPLAY LOOP ────────────────────────────────────────────────────────

def run_backtest(
    candles: List[dict],
    symbol: str = "SIM",
    starting_capital: float = 100_000.0,
    regime: str = "trending",
) -> BacktestState:
    """
    Replay `candles` through the full quant → risk → simulated execution pipeline.

    Args:
        candles:          List of OHLCV dicts (from load_csv or synthetic).
        symbol:           Ticker label for reporting.
        starting_capital: Paper capital to start with.
        regime:           Fixed regime string for this run.  To test regime
                          sensitivity, call run_backtest() multiple times with
                          different regime values.
    """
    state = BacktestState(starting_capital)
    # buffer: we feed candles one at a time into the signal generator
    buffer: List[dict] = []

    for i, candle in enumerate(candles):
        buffer.append(candle)
        current_price = candle["close"]

        # ── check exit conditions on all open positions ──
        closed_this_bar = []
        for pos in state.open_positions:
            hit_stop = False
            hit_take = False
            if pos.action == "BUY":
                if pos.stop_loss and current_price <= pos.stop_loss:
                    hit_stop = True
                if pos.take_profit and current_price >= pos.take_profit:
                    hit_take = True
            else:
                if pos.stop_loss and current_price >= pos.stop_loss:
                    hit_stop = True
                if pos.take_profit and current_price <= pos.take_profit:
                    hit_take = True

            if hit_stop or hit_take:
                exit_price  = _apply_slippage(current_price, "SELL" if pos.action == "BUY" else "BUY")
                pnl_per     = (exit_price - pos.entry_price) if pos.action == "BUY" else (pos.entry_price - exit_price)
                gross_pnl   = pnl_per * pos.size
                net_pnl     = gross_pnl - FEE_PER_TRADE

                state.capital += net_pnl
                state.trade_log.append({
                    "symbol":      pos.symbol,
                    "action":      pos.action,
                    "size":        pos.size,
                    "entry_price": pos.entry_price,
                    "exit_price":  exit_price,
                    "pnl":         net_pnl,
                    "strategy":    pos.strategy,
                    "regime":      pos.regime,
                    "exit_reason": "STOP" if hit_stop else "TAKE",
                    "bar_index":   i,
                })
                closed_this_bar.append(pos)

        for pos in closed_this_bar:
            state.open_positions.remove(pos)

        # update peak / drawdown
        if state.capital > state.peak_capital:
            state.peak_capital = state.capital
        dd = (state.peak_capital - state.capital) / state.peak_capital if state.peak_capital > 0 else 0
        if dd > state.max_drawdown:
            state.max_drawdown = dd

        # ── generate signals (same code as live) ──
        market_data = {symbol: list(buffer)}   # wrap in the dict format the dispatcher expects
        signals = generate_all_signals(market_data, regime=regime)

        for sig in signals:
            # size via vol-based method
            stop_dist = abs(sig["price"] - sig.get("stop_loss", sig["price"]))
            if stop_dist > 0:
                sig["size"] = vol_based_size(state.capital, sig["price"], sig.get("stop_loss", sig["price"]))
            else:
                sig["size"] = 0

            if sig["size"] <= 0:
                continue

            # risk check
            passed, reason = _sim_risk_check(state, sig)
            if not passed:
                state.rejected_log.append({
                    "symbol":  sig["symbol"],
                    "action":  sig["action"],
                    "reason":  reason,
                    "bar":     i,
                })
                continue

            # simulate fill
            fill_price = _apply_slippage(sig["price"], sig["action"])
            cost       = fill_price * sig["size"]
            state.capital -= cost + FEE_PER_TRADE

            state.open_positions.append(SimPosition(
                symbol      = sig["symbol"],
                action      = sig["action"],
                size        = sig["size"],
                entry_price = fill_price,
                stop_loss   = sig.get("stop_loss"),
                take_profit = sig.get("take_profit"),
                strategy    = sig["strategy"],
                regime      = regime,
            ))

            # only one trade per bar (mirrors live behaviour)
            break

    # ── force-close any remaining open positions at last price ──
    if candles:
        last_price = candles[-1]["close"]
        for pos in state.open_positions:
            exit_price = _apply_slippage(last_price, "SELL" if pos.action == "BUY" else "BUY")
            pnl_per    = (exit_price - pos.entry_price) if pos.action == "BUY" else (pos.entry_price - exit_price)
            net_pnl    = pnl_per * pos.size - FEE_PER_TRADE
            state.capital += net_pnl
            state.trade_log.append({
                "symbol":      pos.symbol,
                "action":      pos.action,
                "size":        pos.size,
                "entry_price": pos.entry_price,
                "exit_price":  exit_price,
                "pnl":         net_pnl,
                "strategy":    pos.strategy,
                "regime":      pos.regime,
                "exit_reason": "FORCED_CLOSE",
                "bar_index":   len(candles) - 1,
            })
        state.open_positions.clear()

    return state


# ─── REPORTING ───────────────────────────────────────────────────────────────

def print_report(state: BacktestState, symbol: str, regime: str, starting_capital: float):
    trades = state.trade_log
    wins   = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]

    total_pnl   = sum(t["pnl"] for t in trades)
    win_rate    = len(wins) / len(trades) * 100 if trades else 0
    avg_win     = sum(t["pnl"] for t in wins) / len(wins) if wins else 0
    avg_loss    = sum(t["pnl"] for t in losses) / len(losses) if losses else 0
    total_return = (state.capital - starting_capital) / starting_capital * 100

    # strategy breakdown
    by_strategy: Dict[str, list] = {}
    for t in trades:
        by_strategy.setdefault(t["strategy"], []).append(t)

    print("\n" + "=" * 70)
    print(f"  BACKTEST REPORT — {symbol} | regime={regime}")
    print("=" * 70)
    print(f"  Starting capital:  ${starting_capital:>12,.2f}")
    print(f"  Ending capital:    ${state.capital:>12,.2f}")
    print(f"  Total return:      {total_return:>+11.2f}%")
    print(f"  Total P&L:         ${total_pnl:>+12,.2f}")
    print(f"  Max drawdown:      {state.max_drawdown:>11.2%}")
    print(f"  Total trades:      {len(trades):>12d}")
    print(f"  Wins / Losses:     {len(wins)} / {len(losses)}")
    print(f"  Win rate:          {win_rate:>11.1f}%")
    print(f"  Avg win:           ${avg_win:>+12,.2f}")
    print(f"  Avg loss:          ${avg_loss:>+12,.2f}")
    print(f"  Rejected signals:  {len(state.rejected_log):>12d}")

    if by_strategy:
        print("\n  ── By Strategy ──")
        for strat, strat_trades in sorted(by_strategy.items()):
            s_wins  = sum(1 for t in strat_trades if t["pnl"] > 0)
            s_pnl   = sum(t["pnl"] for t in strat_trades)
            s_wr    = s_wins / len(strat_trades) * 100 if strat_trades else 0
            print(f"    {strat:20s}  trades={len(strat_trades):>4d}  wins={s_wr:5.1f}%  PnL=${s_pnl:>+10,.2f}")

    print("=" * 70)


# ─── REGIME SWEEP ────────────────────────────────────────────────────────────

def regime_sweep(candles: List[dict], symbol: str = "SIM", capital: float = 100_000.0):
    """Run the backtest once per regime and print a comparative table."""
    regimes = list(REGIME_ATR_MULTIPLIERS.keys())
    results = {}

    print(f"\n🔄 Running regime sweep ({len(regimes)} regimes) on {len(candles)} candles...")
    for regime in regimes:
        state = run_backtest(candles, symbol=symbol, starting_capital=capital, regime=regime)
        results[regime] = state
        trades = state.trade_log
        wins   = sum(1 for t in trades if t["pnl"] > 0)
        wr     = wins / len(trades) * 100 if trades else 0
        total_pnl = sum(t["pnl"] for t in trades)
        print(f"  {regime:15s}  trades={len(trades):>4d}  win_rate={wr:5.1f}%  PnL=${total_pnl:>+10,.2f}  maxDD={state.max_drawdown:.2%}")

    print("\n✓ Regime sweep complete.")
    return results


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python backtest.py <csv_file> [symbol] [regime|sweep]")
        print()
        print("  regime = one of: high_vol, trending, choppy, news_driven")
        print("  sweep  = run all regimes and compare")
        print()
        print("Example:")
        print("  python backtest.py data/AAPL_1min.csv AAPL sweep")
        sys.exit(1)

    csv_path = sys.argv[1]
    symbol   = sys.argv[2] if len(sys.argv) > 2 else "SIM"
    mode     = sys.argv[3] if len(sys.argv) > 3 else "trending"

    candles = load_csv(csv_path)
    if not candles:
        print("❌ No candles loaded. Check your CSV format.")
        sys.exit(1)

    if mode == "sweep":
        regime_sweep(candles, symbol=symbol)
    else:
        regime = mode if mode in REGIME_ATR_MULTIPLIERS else "trending"
        state  = run_backtest(candles, symbol=symbol, regime=regime)
        print_report(state, symbol, regime, 100_000.0)
