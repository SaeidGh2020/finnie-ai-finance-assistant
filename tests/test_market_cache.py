from unittest.mock import patch

from agents.market_agent import get_stock_price
from utils import market_cache

# When a ticker has never been cached, the lookup should report a cache miss.
# In that case the market agent is expected to fetch fresh data from yfinance.

def test_cache_miss():
    price, status = market_cache.get_cached_price("AAPL")

    assert price is None
    assert status == "CACHE MISS"


# After saving a price once, the next lookup should return the cached value.
# This confirms the basic happy path for the in-memory market cache.

def test_cache_hit():
    market_cache.save_price_to_cache("AAPL", 150.0)
    price, status = market_cache.get_cached_price("AAPL")

    assert price == 150.0
    assert status == "CACHE HIT"


# Ticker keys should behave the same whether they are saved as upper or
# lower case.
# Users and APIs may send either form, so the cache normalizes to
# uppercase internally.

def test_cache_is_case_insensitive():
    market_cache.save_price_to_cache("aapl", 180.0)
    price, status = market_cache.get_cached_price("AAPL")

    assert price == 180.0
    assert status == "CACHE HIT"


# If yfinance fails, the user should only see a friendly data status.
# The detailed exception should stay in the internal logs for debugging.
@patch("agents.market_agent.yf.Ticker", side_effect=Exception("API down"))
def test_stock_price_error_is_logged_and_user_friendly(mock_ticker, caplog):
    caplog.set_level("ERROR", logger="agents.market_agent")

    price, status = get_stock_price("AAPL")

    assert price is None
    assert status == "MARKET DATA UNAVAILABLE"
    assert "API down" not in status
    assert "Market agent failed to fetch price from yfinance." in caplog.text
