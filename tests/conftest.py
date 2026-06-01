import sys
from pathlib import Path
import pytest


# Add the project root to Python path so tests can import app modules directly.
# Without this line, imports like `from router import route_question`
# would fail in pytest.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# Clear in-memory caches before and after every test.
# This keeps cache tests isolated so one test does not affect another test's result.
@pytest.fixture(autouse=True)
def clear_in_memory_caches():
    from utils import market_cache
    from utils.retrieval_cache import clear_retrieval_cache

    market_cache.MARKET_CACHE.clear()
    clear_retrieval_cache()
    yield
    market_cache.MARKET_CACHE.clear()
    clear_retrieval_cache()
