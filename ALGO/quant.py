"""
=============================================================================
QUANTITATIVE LAYER — v2
=============================================================================
Changes from v1:
  • Signal generators now accept `regime` and look up ATR multipliers from
    config.REGIME_ATR_MULTIPLIERS.  Same regime in → same stops out (pure).
  • correlation_matrix() added — used by risk.py to check portfolio overlap.
  • vol_based_size() added — replaces fixed MAX_POSITION_PCT with
    risk-dollar sizing: size = (equity * RISK_PER_TRADE_PCT) / stop_distance.
=============================================================================
"""

import math
import logging
from typing import List, Optional, Dict, Tuple

from config import (
    SMA_SHORT_WINDOW, SMA_LONG_WINDOW,
    RSI_PERIOD, RSI_OVERSOLD, RSI_OVERBOUGHT,
    REGIME_ATR_MULTIPLIERS, DEFAULT_ATR_MULTIPLIER,
    RISK_PER_TRADE_PCT, MAX_POSITION_PCT,
    CORRELATION_LOOKBACK,
)

logger = logging.getLogger("eidolon.quant")


# ─── INDICATOR PRIMITIVES ────────────────────────────────────────────────────

def sma(prices: List[float], window: int) -> List[float]:
    if len(prices) < window:
        return [None] * len(prices)
    result = [None] * (window - 1)
    for i in range(window - 1, len(prices)):
        result.append(sum(prices[i - window + 1:i + 1]) / window)
    return result


def rsi(prices: List[float], period: int = RSI_PERIOD) -> List[float]:
    if len(prices) < period + 1:
        return [None] * len(prices)

    changes = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    gains  = [max(c, 0) for c in changes]
    losses = [abs(min(c, 0)) for c in changes]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    rsi_values = [None] * period

    # Flat-price guard: if both avg_gain and avg_loss are zero,
    # the price series is completely flat → RSI = 50 (neutral)
    if avg_gain == 0 and avg_loss == 0:
        rsi_values.extend([50.0] * len(changes[period:]))
        return [None] + rsi_values

    for i in range(period, len(changes)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        
        # Also check during iteration
        if avg_gain == 0 and avg_loss == 0:
            rsi_values.append(50.0)
        else:
            rs = avg_gain / avg_loss if avg_loss != 0 else 100
            rsi_values.append(100 - (100 / (1 + rs)))

    return [None] + rsi_values


def atr(candles: List[dict], period: int = 14) -> List[float]:
    if len(candles) < period + 1:
        return [None] * len(candles)

    trs = [None]
    for i in range(1, len(candles)):
        high       = candles[i]["high"]
        low        = candles[i]["low"]
        prev_close = candles[i - 1]["close"]
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        trs.append(tr)

    result = [None] * period
    seed = sum(trs[1:period + 1]) / period
    result.append(seed)
    prev_atr = seed
    for i in range(period + 1, len(trs)):
        prev_atr = (prev_atr * (period - 1) + trs[i]) / period
        result.append(prev_atr)
    return result


def realized_volatility(prices: List[float], window: int = 20) -> Optional[float]:
    if len(prices) < window + 1:
        return None
    log_returns = [
        math.log(prices[i] / prices[i - 1])
        for i in range(len(prices) - window, len(prices))
    ]
    mean_r   = sum(log_returns) / len(log_returns)
    variance = sum((r - mean_r) ** 2 for r in log_returns) / (len(log_returns) - 1)
    return math.sqrt(variance) * math.sqrt(252)


# ─── PHASE 2: Z-SCORE TRANSFORMATIONS (Evidence Layer) ──────────────────────
# Every function in this section answers: "How many standard deviations from
# normal is this measurement?"  They return floats in the same language so
# they can be combined in an ensemble.

def get_sma_z_score(prices: List[float], window: int) -> float:
    """
    Measure how "stretched" the current price is from its SMA.

    Math:
        Z = (current_price - mean) / std_dev

    Output interpretation:
        +2.0 → price is 2σ above average (expensive / breakout)
         0.0 → price is exactly at average
        -2.0 → price is 2σ below average (cheap / crash)

    Volatility floor:
        std_dev is clamped to at least 0.1% of price to prevent z-score
        explosion during low-volatility regimes (e.g., lunch hour).
        Without this, a $0.01 move in a $100 stock could produce z=3.0.

    Returns 0.0 if insufficient data (< window prices) — neutral vote.
    """
    if len(prices) < window:
        return 0.0

    window_slice = prices[-window:]
    mean = sum(window_slice) / window
    variance = sum((p - mean) ** 2 for p in window_slice) / window
    std_dev  = math.sqrt(variance)

    # Volatility floor: std must be at least 0.1% of price
    current_price = prices[-1]
    min_std = abs(current_price) * 0.001
    if std_dev < min_std:
        std_dev = min_std

    if std_dev == 0:
        return 0.0   # flat prices at exactly zero → neutral

    z = (current_price - mean) / std_dev
    return z


def get_rsi_z_score(prices: List[float], period: int = 14) -> float:
    """
    Transform RSI (0–100 scale) into standard deviations.

    RSI overbought/oversold levels map cleanly to z-scores:
        RSI 70 (overbought) → +2.0σ
        RSI 50 (neutral)    →  0.0σ
        RSI 30 (oversold)   → -2.0σ

    Math:
        Z = (RSI - 50) / 10

    Returns 0.0 if insufficient data (neutral vote).
    """
    rsi_values = rsi(prices, period)
    if not rsi_values or rsi_values[-1] is None:
        return 0.0

    rsi_current = rsi_values[-1]
    z = (rsi_current - 50.0) / 10.0
    return z


def get_microstructure_z(trades: List[dict]) -> Tuple[float, float]:
    """
    Extract two z-scores from the trade tape:
        1. Imbalance Z  — pure buying vs selling pressure
        2. Momentum Z   — velocity of price ticks (up vs down)

    CRITICAL: Input must be in CHRONOLOGICAL order (oldest first).
    data_fetcher.fetch_recent_trades() guarantees this via reverse().
    Do NOT pass raw Alpaca desc-sorted data here.

    This function processes the ENTIRE trade list (no slicing).
    If you want to limit to recent N trades, slice BEFORE calling:
        recent = trades[-200:]  # last 200 = most recent (list is chronological)
        imbal_z, mom_z = get_microstructure_z(recent)

    Input: trades from fetch_recent_trades(), each with:
        {price, size, timestamp, taker_side}

    Imbalance math:
        buy_vol   = sum(size where taker_side == "buy")
        sell_vol  = sum(size where taker_side == "sell")
        ratio     = (buy_vol - sell_vol) / (buy_vol + sell_vol)  # -1 to +1
        imbal_z   = ratio * 3.0

    Momentum math:
        up_ticks   = count(price[i] > price[i-1])
        down_ticks = count(price[i] < price[i-1])
        ratio      = (up_ticks - down_ticks) / total_ticks
        momentum_z = ratio * 3.0

    Returns: (imbalance_z, momentum_z)
        Both are 0.0 if insufficient trades or all taker_side=None.
    """
    if not trades:
        return (0.0, 0.0)

    # ── IMBALANCE ──
    buy_vol  = 0.0
    sell_vol = 0.0
    for t in trades:
        if t["taker_side"] == "buy":
            buy_vol += t["size"]
        elif t["taker_side"] == "sell":
            sell_vol += t["size"]
        # taker_side=None (equal-price) → excluded from both numerator and denominator

    aggressive_vol = buy_vol + sell_vol
    if aggressive_vol > 0:
        imbalance_ratio = (buy_vol - sell_vol) / aggressive_vol
        imbalance_z     = imbalance_ratio * 3.0
    else:
        imbalance_z = 0.0   # no aggressive trades → neutral

    # ── TICK MOMENTUM ──
    up_ticks   = 0
    down_ticks = 0
    prev_price = None
    for t in trades:
        price = t["price"]
        if prev_price is not None:
            if price > prev_price:
                up_ticks += 1
            elif price < prev_price:
                down_ticks += 1
            # equal → neither (neutral tick)
        prev_price = price

    total_ticks = up_ticks + down_ticks
    if total_ticks > 0:
        momentum_ratio = (up_ticks - down_ticks) / total_ticks
        momentum_z     = momentum_ratio * 3.0
    else:
        momentum_z = 0.0   # all equal-price → neutral

    return (imbalance_z, momentum_z)



# ─── PHASE 3: ENSEMBLE (The Judge) ──────────────────────────────────────────

# Weight profiles: how much to trust each evidence source per regime
WEIGHT_PROFILES = {
    "default": {
        "sma":  0.30,
        "rsi":  0.25,
        "imb":  0.30,
        "mom":  0.15,
    },
    "trending": {
        "sma":  0.50,   # trust the trend
        "rsi":  0.10,   # ignore overbought in an uptrend
        "imb":  0.25,
        "mom":  0.15,
    },
    "choppy": {
        "sma":  0.15,   # moving averages lie in chop
        "rsi":  0.50,   # play the bounce
        "imb":  0.20,
        "mom":  0.15,
    },
    "high_vol": {
        "sma":  0.10,   # charts break in chaos
        "rsi":  0.10,
        "imb":  0.50,   # follow the tape
        "mom":  0.30,
    },
    "news_driven": {
        "sma":  0.10,
        "rsi":  0.10,
        "imb":  0.50,   # microstructure leads
        "mom":  0.30,
    },
}

# Decision threshold: require this much combined evidence to trade
EVIDENCE_THRESHOLD = 0.5


def get_composite_signal(
    symbol: str,
    candles: List[dict],
    trades: List[dict],
    regime: Optional[str] = None
) -> Optional[dict]:
    """
    The Phase 3 unified judge: combine all z-score evidence into a single
    probabilistic decision with continuous confidence.

    This replaces the old boolean signal generators (generate_sma_signal, etc.).
    It is the single source of trading decisions going forward.

    Algorithm:
        1. Compute all four z-scores (SMA, RSI, imbalance, momentum)
        2. Select weight profile based on regime
        3. Compute weighted sum: final_score = Σ(w_i * z_i)
        4. Soft-cap final_score at ±3.0 to prevent single-feature dominance
        5. If abs(final_score) < threshold → return None (noise, no trade)
        6. Scale confidence: (score - threshold) / (max_score - threshold)
        7. Return signal dict with action, confidence, metadata

    Weight profiles (regime-adaptive):
        - trending:     trust SMA (50%), distrust RSI (10%)
        - choppy:       trust RSI (50%), distrust SMA (15%)
        - high_vol:     trust microstructure (imb 50%, mom 30%)
        - news_driven:  trust microstructure (imb 50%, mom 30%)
        - default:      balanced (30/25/30/15)

    Returns:
        Signal dict if abs(score) >= threshold:
            {
                "symbol":     str,
                "action":     "BUY" | "SELL",
                "confidence": float [0, 1],
                "price":      float,
                "strategy":   "COMPOSITE",
                "metadata": {
                    "sma_z":       float,
                    "rsi_z":       float,
                    "imbal_z":     float,
                    "momentum_z":  float,
                    "final_score": float,
                    "regime":      str,
                    "weights":     dict,
                }
            }
        None if insufficient evidence (score below threshold).
    """
    if not candles or len(candles) < 2:
        return None

    closes = [c["close"] for c in candles]
    current_price = closes[-1]

    # ── 1. Compute all evidence ──
    sma_z    = get_sma_z_score(closes, 30)
    rsi_z    = get_rsi_z_score(closes, 14)
    imbal_z, mom_z = get_microstructure_z(trades)

    # ── 2. Select weight profile ──
    profile = WEIGHT_PROFILES.get(regime, WEIGHT_PROFILES["default"])
    w_sma = profile["sma"]
    w_rsi = profile["rsi"]
    w_imb = profile["imb"]
    w_mom = profile["mom"]

    # ── 3. Weighted sum ──
    raw_score = w_sma * sma_z + w_rsi * rsi_z + w_imb * imbal_z + w_mom * mom_z

    # ── 4. Soft cap (prevent single-feature dominance during spikes) ──
    final_score = max(min(raw_score, 3.0), -3.0)

    # ── 5. Threshold gate (noise filter) ──
    if abs(final_score) < EVIDENCE_THRESHOLD:
        logger.debug(
            "[Composite] %s: score=%.2f BELOW threshold %.2f — no trade",
            symbol, final_score, EVIDENCE_THRESHOLD
        )
        return None

    # ── 6. Direction + confidence ──
    if final_score > 0:
        action = "BUY"
    else:
        action = "SELL"

    # Confidence scales from 0 (at threshold) to 1 (at max_score = 3.0)
    # Formula: (|score| - threshold) / (max - threshold)
    numerator   = abs(final_score) - EVIDENCE_THRESHOLD
    denominator = 3.0 - EVIDENCE_THRESHOLD
    confidence  = numerator / denominator if denominator > 0 else 0.0
    confidence  = max(0.0, min(confidence, 1.0))   # clamp [0, 1]

    # ── 7. Metadata for logging / RAG explanation ──
    metadata = {
        "sma_z":       round(sma_z, 3),
        "rsi_z":       round(rsi_z, 3),
        "imbal_z":     round(imbal_z, 3),
        "momentum_z":  round(mom_z, 3),
        "final_score": round(final_score, 3),
        "regime":      regime or "default",
        "weights": {
            "sma": w_sma,
            "rsi": w_rsi,
            "imb": w_imb,
            "mom": w_mom,
        },
    }

    logger.info(
        "[Composite] %s: %s score=%.2f conf=%.2f | sma=%.2f rsi=%.2f imb=%.2f mom=%.2f (regime=%s)",
        symbol, action, final_score, confidence, sma_z, rsi_z, imbal_z, mom_z, regime or "default"
    )

    return {
        "symbol":     symbol,
        "action":     action,
        "confidence": confidence,
        "price":      current_price,
        "strategy":   "COMPOSITE",
        "metadata":   metadata,
    }


# ─── REGIME-ADAPTIVE ATR MULTIPLIERS ─────────────────────────────────────────

def _get_atr_multipliers(regime: Optional[str]) -> Tuple[float, float]:
    """Return (stop_mult, take_mult) for the given regime string."""
    if regime and regime in REGIME_ATR_MULTIPLIERS:
        return REGIME_ATR_MULTIPLIERS[regime]
    return DEFAULT_ATR_MULTIPLIER


def _compute_levels(price: float, action: str, current_atr: float, regime: Optional[str]) -> Tuple[float, float]:
    """
    Given price, direction, ATR and regime, return (stop_loss, take_profit).
    Pure function — no side effects.
    """
    sl_mult, tp_mult = _get_atr_multipliers(regime)

    if action == "BUY":
        stop = price - sl_mult * current_atr
        take = price + tp_mult * current_atr
    else:
        stop = price + sl_mult * current_atr
        take = price - tp_mult * current_atr

    return round(stop, 4), round(take, 4)


# ─── VOLATILITY-BASED POSITION SIZING ────────────────────────────────────────

def vol_based_size(equity: float, price: float, stop_loss: float) -> int:
    """
    Size = (equity * RISK_PER_TRADE_PCT) / |price - stop_loss|

    Capped at MAX_POSITION_PCT of equity as an absolute ceiling.
    Returns whole shares (floored), minimum 1 if affordable at all.
    """
    stop_distance = abs(price - stop_loss)
    if stop_distance <= 0 or price <= 0:
        return 0

    risk_dollars   = equity * RISK_PER_TRADE_PCT
    max_dollars    = equity * MAX_POSITION_PCT
    ideal_cost     = risk_dollars / stop_distance * price   # total $ if we size to risk target
    capped_cost    = min(ideal_cost, max_dollars)           # never exceed hard ceiling

    qty = int(capped_cost / price)
    return max(qty, 1) if capped_cost >= price else 0


# ─── CORRELATION ─────────────────────────────────────────────────────────────

def _log_returns(prices: List[float]) -> List[float]:
    """Simple log-return series."""
    return [math.log(prices[i] / prices[i - 1]) for i in range(1, len(prices)) if prices[i - 1] > 0]


def pearson_corr(xs: List[float], ys: List[float]) -> Optional[float]:
    """Pearson correlation between two equal-length lists.  Returns None if < 3 points."""
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    xs, ys = xs[:n], ys[:n]

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov    = sum((xs[i] - mean_x) * (ys[i] - mean_y) for i in range(n)) / n
    std_x  = math.sqrt(sum((x - mean_x) ** 2 for x in xs) / n)
    std_y  = math.sqrt(sum((y - mean_y) ** 2 for y in ys) / n)

    if std_x == 0 or std_y == 0:
        return 0.0
    return cov / (std_x * std_y)


def correlation_matrix(market_data: Dict[str, List[dict]], lookback: int = CORRELATION_LOOKBACK) -> Dict[Tuple[str, str], float]:
    """
    Compute pairwise Pearson correlation of log-returns across all symbols
    in market_data, using the last `lookback` candles.

    Returns { (symA, symB): corr } for every unique pair.
    """
    # extract log-return series per symbol
    series: Dict[str, List[float]] = {}
    for sym, candles in market_data.items():
        closes = [c["close"] for c in candles[-lookback - 1:]]  # need lookback+1 prices for lookback returns
        if len(closes) >= 3:
            series[sym] = _log_returns(closes)

    symbols = sorted(series.keys())
    result  = {}
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            c = pearson_corr(series[symbols[i]], series[symbols[j]])
            if c is not None:
                result[(symbols[i], symbols[j])] = c
    return result


def max_correlation_to_open(symbol: str, corr_matrix: Dict[Tuple[str, str], float], open_symbols: List[str]) -> float:
    """
    Given a candidate symbol and the precomputed correlation matrix,
    return the highest correlation between `symbol` and any symbol
    currently in open_symbols.  Returns 0.0 if no data.
    """
    worst = 0.0
    for os_ in open_symbols:
        key = (min(symbol, os_), max(symbol, os_))  # canonical ordering
        corr = corr_matrix.get(key, 0.0)
        if abs(corr) > abs(worst):
            worst = corr
    return worst


# ─── SIGNAL GENERATORS ───────────────────────────────────────────────────────

def generate_sma_signal(symbol: str, candles: List[dict], regime: Optional[str] = None) -> Optional[dict]:
    if len(candles) < SMA_LONG_WINDOW + 2:
        return None

    closes     = [c["close"] for c in candles]
    short_sma  = sma(closes, SMA_SHORT_WINDOW)
    long_sma   = sma(closes, SMA_LONG_WINDOW)

    if any(v is None for v in [short_sma[-1], short_sma[-2], long_sma[-1], long_sma[-2]]):
        return None

    prev_diff = short_sma[-2] - long_sma[-2]
    curr_diff = short_sma[-1] - long_sma[-1]

    action = None
    if prev_diff <= 0 and curr_diff > 0:
        action = "BUY"
    elif prev_diff >= 0 and curr_diff < 0:
        action = "SELL"
    if action is None:
        return None

    atr_values  = atr(candles, 14)
    current_atr = atr_values[-1] if atr_values[-1] else 0
    price       = closes[-1]
    stop, take  = _compute_levels(price, action, current_atr, regime)

    logger.info("SMA_CROSS signal: %s %s @ %.2f | regime=%s | SL=%.2f TP=%.2f",
                action, symbol, price, regime, stop, take)

    return {
        "strategy":    "SMA_CROSS",
        "symbol":      symbol,
        "action":      action,
        "price":       price,
        "stop_loss":   stop,
        "take_profit": take,
        "confidence":  abs(curr_diff) / price,
        "inputs": {
            "short_sma": round(short_sma[-1], 4),
            "long_sma":  round(long_sma[-1], 4),
            "atr":       round(current_atr, 4),
            "regime":    regime,
        },
    }


def generate_rsi_signal(symbol: str, candles: List[dict], regime: Optional[str] = None) -> Optional[dict]:
    if len(candles) < RSI_PERIOD + 2:
        return None

    closes     = [c["close"] for c in candles]
    rsi_values = rsi(closes, RSI_PERIOD)

    if rsi_values[-1] is None or rsi_values[-2] is None:
        return None

    action = None
    if rsi_values[-1] < RSI_OVERSOLD and rsi_values[-2] >= RSI_OVERSOLD:
        action = "BUY"
    elif rsi_values[-1] > RSI_OVERBOUGHT and rsi_values[-2] <= RSI_OVERBOUGHT:
        action = "SELL"
    if action is None:
        return None

    atr_values  = atr(candles, 14)
    current_atr = atr_values[-1] if atr_values[-1] else 0
    price       = closes[-1]
    stop, take  = _compute_levels(price, action, current_atr, regime)

    logger.info("RSI signal: %s %s @ %.2f (RSI=%.1f) | regime=%s | SL=%.2f TP=%.2f",
                action, symbol, price, rsi_values[-1], regime, stop, take)

    return {
        "strategy":    "RSI_EXTREME",
        "symbol":      symbol,
        "action":      action,
        "price":       price,
        "stop_loss":   stop,
        "take_profit": take,
        "confidence":  abs(rsi_values[-1] - 50) / 50,
        "inputs": {
            "rsi":      round(rsi_values[-1], 2),
            "prev_rsi": round(rsi_values[-2], 2),
            "atr":      round(current_atr, 4),
            "regime":   regime,
        },
    }


# ─── DISPATCHER ──────────────────────────────────────────────────────────────

def generate_all_signals(market_data: dict, regime: Optional[str] = None) -> List[dict]:
    """
    Run every strategy against every symbol.  Regime is threaded through
    to every generator so stops adapt to current conditions.
    """
    signals = []
    for symbol, candles in market_data.items():
        if not candles or len(candles) < 2:
            continue

        sig = generate_sma_signal(symbol, candles, regime)
        if sig:
            signals.append(sig)

        sig = generate_rsi_signal(symbol, candles, regime)
        if sig:
            signals.append(sig)

    signals.sort(key=lambda s: s.get("confidence", 0), reverse=True)
    logger.info("Generated %d raw signals across %d symbols (regime=%s)", len(signals), len(market_data), regime)
    return signals
