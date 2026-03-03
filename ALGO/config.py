"""
=============================================================================
EIDOLON TRADING BOT — CONFIGURATION  (v2)
=============================================================================
All tunable parameters live here.

SECRETS  (API keys, webhooks) are read from environment variables first.
         Hardcoded fallbacks exist only so the file is self-documenting;
         never ship those values to production.
=============================================================================
"""
import os

# ─── BROKER / DATA (env-first) ───────────────────────────────────────────────
ALPACA_API_KEY        = os.environ.get("ALPACA_API_KEY",     "YOUR_ALPACA_API_KEY")
ALPACA_SECRET_KEY     = os.environ.get("ALPACA_SECRET_KEY",  "YOUR_ALPACA_SECRET_KEY")
ALPACA_BASE_URL       = os.environ.get("ALPACA_BASE_URL",    "https://paper-api.alpaca.markets")
NEWS_API_KEY          = os.environ.get("NEWS_API_KEY",       "YOUR_NEWSAPI_KEY")

# ─── TIMING ──────────────────────────────────────────────────────────────────
CANDLE_INTERVAL_SEC   = 60       # main loop tick
NEWS_FETCH_INTERVAL   = 300      # news poll
HEARTBEAT_INTERVAL    = 60       # heartbeat write
REGIME_EVAL_INTERVAL  = 600      # regime re-classification

# ─── EXECUTION ───────────────────────────────────────────────────────────────
ORDER_TYPE            = "limit"  # "limit" (safe default) or "market"
LIMIT_CHASE_ATTEMPTS  = 3        # how many times to re-price a limit order
LIMIT_CHASE_DELAY_SEC = 5        # seconds between chase attempts

# ─── RISK FIREWALL ───────────────────────────────────────────────────────────
MAX_DAILY_DRAWDOWN    = 0.05     # stop trading if down > 5 % today
MAX_POSITION_PCT      = 0.10     # hard ceiling (overridden by vol-sizing when lower)
MAX_LEVERAGE          = 1.0
MIN_LIQUIDITY_SPREAD  = 0.02
MAX_OPEN_POSITIONS    = 5
FAT_FINGER_PRICE_PCT  = 0.05
MIN_STOP_DISTANCE_PCT = 0.005    # stop-loss must be at least 0.5 % away from entry

# ─── DUPLICATE / COOLDOWN ────────────────────────────────────────────────────
DUPLICATE_WINDOW_SEC  = 300      # ignore same symbol+side if last attempt < 5 min ago
COOLDOWN_AFTER_BLOCKS = 3        # after N consecutive risk blocks -> pause
COOLDOWN_DURATION_SEC = 600      # pause duration (10 min)

# ─── PORTFOLIO RISK ──────────────────────────────────────────────────────────
CORRELATION_THRESHOLD = 0.8      # reject / half-size if new ticker corr > this with any open position
CORRELATION_LOOKBACK  = 60       # candles of history used to compute pairwise correlation

# ─── VOLATILITY-BASED SIZING ─────────────────────────────────────────────────
RISK_PER_TRADE_PCT    = 0.02     # risk 2 % of equity per trade (sized via ATR stop distance)

# ─── REGIME-ADAPTIVE ATR MULTIPLIERS ─────────────────────────────────────────
# { regime: (stop_loss_mult, take_profit_mult) }
REGIME_ATR_MULTIPLIERS = {
    "high_vol":    (4.0, 5.0),   # wide stops — noise is high
    "trending":    (2.5, 4.0),   # moderate
    "choppy":      (1.5, 2.0),   # tight leash — range-bound
    "news_driven": (3.0, 3.5),   # moderate-wide — unpredictable spikes
}
DEFAULT_ATR_MULTIPLIER = (2.0, 3.0)  # fallback if regime unknown

# ─── DAILY LIMITS ────────────────────────────────────────────────────────────
MAX_DAILY_TRADES      = 10       # hard cap on trades opened per calendar day

# ─── DATA STALENESS ──────────────────────────────────────────────────────────
MAX_DATA_AGE_SEC      = 120      # reject a symbol's data if newest candle is older than this

# ─── TICK DATA (Stream B) ────────────────────────────────────────────────────
TRADE_FETCH_LIMIT     = 1000     # how many recent trades to pull per API call
TRADE_CACHE_TTL_SEC   = 3        # seconds before a cached trade list expires
TRADE_FETCH_TIMEOUT   = 10       # network timeout for the trades endpoint

# ─── STRATEGY PARAMETERS ─────────────────────────────────────────────────────
SMA_SHORT_WINDOW      = 10
SMA_LONG_WINDOW       = 30
RSI_PERIOD            = 14
RSI_OVERSOLD          = 30
RSI_OVERBOUGHT        = 70
WATCH_LIST            = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

# ─── RAG / MEMORY ────────────────────────────────────────────────────────────
DATABASE_NAME         = "trading_mind.db"
VECTOR_INDEX_FILE     = "trading_vectors.faiss"
EMBEDDING_MODEL_NAME  = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION   = 384
CHUNK_SIZE            = 512
CHUNK_OVERLAP         = 100
DEFAULT_TOP_K         = 5

# ─── OLLAMA ──────────────────────────────────────────────────────────────────
OLLAMA_MODEL          = "llama3.2:1b"

# ─── ALERTS (env-first) ──────────────────────────────────────────────────────
DISCORD_WEBHOOK_URL   = os.environ.get("DISCORD_WEBHOOK_URL", None)
