"""
Unit + integration test suite for Eidolon v2.
Covers: indicator math, vol-based sizing, regime levels, correlation,
        backtest replay, risk checks, and the stop-distance clamp.
"""
import sys, math
sys.path.insert(0, '.')

passed = 0
failed = 0

def check(name, got, expected, tol=1e-6):
    global passed, failed
    if isinstance(expected, float):
        ok = abs(got - expected) < tol
    else:
        ok = (got == expected)
    if ok:
        passed += 1
        print('    OK  ' + name)
    else:
        failed += 1
        print('    FAIL ' + name + '  got=' + repr(got) + '  expected=' + repr(expected))

# ══════════════════════════════════════════════════════════════════════════════
# INDICATOR PRIMITIVES
# ══════════════════════════════════════════════════════════════════════════════
from quant import sma, rsi, atr, realized_volatility

print('  SMA:')
prices = [1,2,3,4,5,6,7,8,9,10]
s = sma(prices, 3)
check('sma[2] = mean(1,2,3)',  s[2],  2.0)
check('sma[9] = mean(8,9,10)', s[9],  9.0)
check('sma[0] is None',        s[0],  None)
check('sma short input all None', sma([1,2], 5), [None, None])

print('  RSI:')
# Wilder RSI needs period+2 prices to produce one smoothed value.
# All-gains series: RSI converges toward 100 but never hits it exactly
# because the seed avg_loss is > 0 for the first period.
# With 17 all-gain prices (period=14): r[15] and r[16] should be ~99.01
all_up = list(range(1, 18))   # 17 prices
r = rsi(all_up, 14)
check('rsi length matches input', len(r), 17)
check('rsi[0..14] all None',      all(v is None for v in r[:15]), True)
check('rsi[15] is not None',      r[15] is not None, True)
check('rsi all-up > 95',          r[15] > 95.0, True)

# All-down series → RSI should be very low (near 0)
all_down = list(range(17, 0, -1))  # 17,16,...,1
r_down = rsi(all_down, 14)
check('rsi all-down < 5',         r_down[15] < 5.0, True)

# Flat series → RSI undefined (avg_gain=0, avg_loss=0) — should not crash
flat = [50.0] * 17
r_flat = rsi(flat, 14)
check('rsi flat does not crash',  r_flat is not None, True)

print('  ATR:')
# Candles with constant range: H-L = 1, prev_close = mid of previous bar
# True Range converges to 1.5 (max of H-L=1, |H-prev_close|=1.5, |L-prev_close|=0.5)
candles_atr = [{'high': 10+i, 'low': 9+i, 'close': 9.5+i} for i in range(20)]
a = atr(candles_atr, 14)
check('atr length = 20',       len(a), 20)
check('atr[0..13] all None',   all(v is None for v in a[:14]), True)
check('atr converges ~1.5',    round(a[-1], 1), 1.5)

print('  Realized Volatility:')
const = [100.0] * 25
v = realized_volatility(const, 20)
check('vol constant ~ 0',      abs(v) < 1e-10, True)
check('vol too-short = None',  realized_volatility([1,2,3], 20), None)

# Rising series should have non-zero vol
rising = [100.0 + i*0.5 for i in range(25)]
v2 = realized_volatility(rising, 20)
check('vol rising > 0',        v2 > 0, True)

# ══════════════════════════════════════════════════════════════════════════════
# CORRELATION
# ══════════════════════════════════════════════════════════════════════════════
from quant import pearson_corr, correlation_matrix, max_correlation_to_open

print('  Pearson Correlation:')
xs = [1,2,3,4,5]
check('perfect +1',            round(pearson_corr(xs, [2,4,6,8,10]), 4), 1.0)
check('perfect -1',            round(pearson_corr(xs, [10,8,6,4,2]), 4), -1.0)
check('<3 points = None',      pearson_corr([1,2], [3,4]), None)
check('constant y = 0',        pearson_corr(xs, [5,5,5,5,5]), 0.0)

print('  Correlation Matrix:')
md = {
    'A': [{'close': float(i)} for i in range(1, 65)],
    'B': [{'close': float(i*2)} for i in range(1, 65)],
    'C': [{'close': 100.0} for _ in range(64)],
}
cm = correlation_matrix(md, lookback=60)
check('A-B corr ~ 1.0',        round(cm.get(('A','B'), 0), 1), 1.0)
check('A-C corr = 0 (const)',  cm.get(('A','C'), 0), 0.0)

print('  max_correlation_to_open:')
mc = max_correlation_to_open('B', cm, ['A'])
check('B vs open=[A] ~ 1.0',   round(mc, 1), 1.0)
mc2 = max_correlation_to_open('C', cm, ['A', 'B'])
check('C vs open=[A,B] = 0',   mc2, 0.0)
mc3 = max_correlation_to_open('A', cm, [])
check('empty open_symbols = 0', mc3, 0.0)

# ══════════════════════════════════════════════════════════════════════════════
# VOL-BASED SIZING & REGIME LEVELS
# ══════════════════════════════════════════════════════════════════════════════
from quant import vol_based_size, _compute_levels

print('  Vol-Based Sizing:')
# equity=100k, price=100, stop=98 → stop_dist=2
# risk_dollars = 100k * 0.02 = 2000 → ideal 1000 shares ($100k)
# MAX_POSITION_PCT cap = 10% → $10k → 100 shares
check('capped at 100 shares',  vol_based_size(100_000, 100.0, 98.0), 100)

# equity=10k, price=50, stop=49 → risk=200 → 200 shares ($10k)
# cap = $1k → 20 shares
check('small account = 20',    vol_based_size(10_000, 50.0, 49.0), 20)

# zero stop distance → 0
check('zero stop_dist = 0',    vol_based_size(100_000, 100.0, 100.0), 0)

# price > equity → 0
check('cant afford = 0',       vol_based_size(50, 100.0, 98.0), 0)

print('  Regime-Adaptive Levels:')
# high_vol: sl=4x, tp=5x
s, t = _compute_levels(100.0, 'BUY', 2.0, 'high_vol')
check('high_vol BUY stop=92',  s, 92.0)
check('high_vol BUY take=110', t, 110.0)

# choppy: sl=1.5x, tp=2x
s2, t2 = _compute_levels(100.0, 'BUY', 2.0, 'choppy')
check('choppy BUY stop=97',    s2, 97.0)
check('choppy BUY take=104',   t2, 104.0)

# SELL direction: stop above, take below
s3, t3 = _compute_levels(100.0, 'SELL', 2.0, 'trending')
check('trending SELL stop=105', s3, 105.0)   # 100 + 2.5*2
check('trending SELL take=92',  t3, 92.0)    # 100 - 4.0*2

# unknown regime falls back to default (2x, 3x)
s4, t4 = _compute_levels(100.0, 'BUY', 2.0, 'unknown_regime')
check('unknown BUY stop=96',   s4, 96.0)
check('unknown BUY take=106',  t4, 106.0)

# ══════════════════════════════════════════════════════════════════════════════
# RISK: STOP-LOSS CLAMP
# ══════════════════════════════════════════════════════════════════════════════
from risk import check_stop_loss_valid

print('  Stop-Loss Clamp:')
# BUY stop too close (within 0.5% = MIN_STOP_DISTANCE_PCT)
sig_close = {'action': 'BUY', 'price': 100.0, 'stop_loss': 99.8}  # only 0.2% away
ok, _ = check_stop_loss_valid(sig_close)
check('close stop passes (clamped)', ok, True)
check('stop clamped to 99.5',       sig_close['stop_loss'], 99.5)

# SELL stop too close
sig_sell = {'action': 'SELL', 'price': 100.0, 'stop_loss': 100.2}
ok2, _ = check_stop_loss_valid(sig_sell)
check('sell close stop passes',     ok2, True)
check('sell stop clamped to 100.5', sig_sell['stop_loss'], 100.5)

# Stop on wrong side → rejected (not clamped)
sig_bad = {'action': 'BUY', 'price': 100.0, 'stop_loss': 101.0}
ok3, reason = check_stop_loss_valid(sig_bad)
check('wrong-side stop rejected',   ok3, False)

# No stop → rejected
sig_none = {'action': 'BUY', 'price': 100.0, 'stop_loss': None}
ok4, _ = check_stop_loss_valid(sig_none)
check('None stop rejected',         ok4, False)

# ══════════════════════════════════════════════════════════════════════════════
# BACKTEST REPLAY
# ══════════════════════════════════════════════════════════════════════════════
from backtest import run_backtest, BacktestState

print('  Backtest Replay:')
# Synthetic uptrend: 200 candles, +0.1 per bar
synthetic = []
price = 100.0
for i in range(200):
    price += 0.1
    synthetic.append({
        'timestamp': '2024-01-01T{:02d}:{:02d}:00'.format(i // 60, i % 60),
        'open':  price - 0.05,
        'high':  price + 0.2,
        'low':   price - 0.2,
        'close': price,
        'volume': 50000,
    })

state = run_backtest(synthetic, symbol='TEST', starting_capital=100_000, regime='trending')
check('bt ran without crash',   isinstance(state, BacktestState), True)
check('bt capital > 0',         state.capital > 0, True)
check('bt max_drawdown >= 0',   state.max_drawdown >= 0, True)
print('    -> {} trades, capital=${:,.2f}, maxDD={:.2%}'.format(
    len(state.trade_log), state.capital, state.max_drawdown))

# Flat market: almost no signals expected (no crossovers)
flat_candles = []
for i in range(200):
    flat_candles.append({
        'timestamp': '2024-01-01T{:02d}:{:02d}:00'.format(i // 60, i % 60),
        'open': 100.0, 'high': 100.1, 'low': 99.9, 'close': 100.0, 'volume': 10000,
    })
state_flat = run_backtest(flat_candles, symbol='FLAT', starting_capital=100_000, regime='choppy')
check('flat market few/no trades', len(state_flat.trade_log) <= 2, True)

# Regime sweep smoke test
from backtest import regime_sweep
print('  Regime Sweep:')
results = regime_sweep(synthetic, symbol='TEST', capital=100_000)
check('sweep returns 4 regimes',  len(results), 4)
check('all regimes have state',   all(isinstance(v, BacktestState) for v in results.values()), True)

# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
total = passed + failed
print('\n  ── Results: {} / {} passed ──'.format(passed, total))
if failed:
    print('  {} test(s) FAILED'.format(failed))
sys.exit(0 if failed == 0 else 1)
