import time

# This module stores stock prices in memory for a short time.
# It helps us avoid calling yfinance too often for the same ticker.
MARKET_CACHE = {}

# Keep cached prices for 30 minutes before treating them as old.
CACHE_TTL = 1800


# Look up a ticker in the in-memory cache and return the price if it is still fresh.
# If nothing is stored yet, or the cache expired, we return None so the
# caller can fetch live data.
def get_cached_price(ticker):
    ticker = ticker.upper()

    if ticker not in MARKET_CACHE:
        return None, "CACHE MISS"

    cached_item = MARKET_CACHE[ticker]
    current_time = time.time()

    if current_time - cached_item["timestamp"] < CACHE_TTL:
        return cached_item["price"], "CACHE HIT"

    return None, "CACHE EXPIRED"


# Save a stock price in memory along with the current timestamp.
# The next request for the same ticker can reuse this value until the TTL
# runs out.
def save_price_to_cache(ticker, price):
    ticker = ticker.upper()

    MARKET_CACHE[ticker] = {
        "price": price,
        "timestamp": time.time()
    }
