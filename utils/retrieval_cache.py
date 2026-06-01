import time

# This module caches RAG retrieval results in memory for a short time.
# It helps avoid repeated Pinecone searches when the same question is asked again.

RETRIEVAL_CACHE = {}
RETRIEVAL_CACHE_TTL = 900


# Build one stable cache key from the question and retriever settings.
# Category and k are included so tax-only retrieval does not mix with general retrieval.
def build_retrieval_cache_key(query, category=None, k=5):
    normalized_query = " ".join(query.lower().split())
    normalized_category = str(category).strip().lower() if category else "all"

    return (normalized_category, k, normalized_query)


# Return cached documents if the query is still inside the TTL window.
# If the cache is missing or expired, callers should fetch from Pinecone again.
def get_cached_retrieval(query, category=None, k=5):
    cache_key = build_retrieval_cache_key(query, category, k)
    cached_item = RETRIEVAL_CACHE.get(cache_key)

    if not cached_item:
        return None, "RETRIEVAL CACHE MISS"

    if time.time() - cached_item["timestamp"] < RETRIEVAL_CACHE_TTL:
        return cached_item["docs"], "RETRIEVAL CACHE HIT"

    RETRIEVAL_CACHE.pop(cache_key, None)
    return None, "RETRIEVAL CACHE EXPIRED"


# Save retrieved documents with the current timestamp.
# The next identical retrieval can reuse these docs without another Pinecone call.
def save_retrieval_to_cache(query, docs, category=None, k=5):
    cache_key = build_retrieval_cache_key(query, category, k)

    RETRIEVAL_CACHE[cache_key] = {
        "docs": docs,
        "timestamp": time.time(),
    }


# Clear retrieval cache for tests or manual debugging.
# Keeping this as a helper avoids direct cache mutation in most call sites.
def clear_retrieval_cache():
    RETRIEVAL_CACHE.clear()
