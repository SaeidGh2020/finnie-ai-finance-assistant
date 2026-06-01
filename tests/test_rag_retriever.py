from unittest.mock import MagicMock, patch

from rag.qna_rag import CachedRetriever, build_metadata_filter, get_retriever
from utils.retrieval_cache import (
    build_retrieval_cache_key,
    get_cached_retrieval,
    save_retrieval_to_cache,
)


# When no category is given, we should not build a Pinecone metadata filter at all.
# This keeps general QnA retrieval open to documents from every finance folder.
def test_build_metadata_filter_returns_none_without_category():

    assert build_metadata_filter() is None
    assert build_metadata_filter(None) is None
    assert build_metadata_filter("") is None
    assert build_metadata_filter("   ") is None


# Category filters must use Pinecone's $eq operator so serverless indexes accept them.
# We also normalize the category to lowercase to match ingested document
# metadata.
def test_build_metadata_filter_uses_pinecone_eq_syntax():

    assert build_metadata_filter("tax") == {"category": {"$eq": "tax"}}
    assert build_metadata_filter(" TAX ") == {"category": {"$eq": "tax"}}


# get_retriever() without a category should pass only k to the vector store retriever.
# Normal retrieval must stay unchanged so the general QnA agent can search
# all docs.
@patch("rag.qna_rag.get_vector_store")
def test_get_retriever_without_category(mock_get_vector_store):
    mock_vector_store = MagicMock()
    mock_get_vector_store.return_value = mock_vector_store
    retriever = get_retriever()
    mock_vector_store.as_retriever.assert_called_once_with(
        search_kwargs={"k": 5}
    )

    assert isinstance(retriever, CachedRetriever)
    assert retriever.retriever is mock_vector_store.as_retriever.return_value


# get_retriever(category="tax") should attach the Pinecone metadata filter in search_kwargs.
# This is what limits tax answers to chunks uploaded from the tax folder only.
@patch("rag.qna_rag.get_vector_store")
def test_get_retriever_with_category_filter(mock_get_vector_store):
    mock_vector_store = MagicMock()
    mock_get_vector_store.return_value = mock_vector_store
    retriever = get_retriever(category="tax")
    mock_vector_store.as_retriever.assert_called_once_with(
        search_kwargs={
            "k": 5,
            "filter": {"category": {"$eq": "tax"}},
        }
    )
    
    assert isinstance(retriever, CachedRetriever)
    assert retriever.retriever is mock_vector_store.as_retriever.return_value


# Retrieval cache keys should separate category and k values.
# This prevents a tax-only result from being reused for a general search.
def test_retrieval_cache_key_includes_category_and_k():
    general_key = build_retrieval_cache_key("What is income tax?", category=None, k=5)
    tax_key = build_retrieval_cache_key("What is income tax?", category="tax", k=5)
    tax_key_k3 = build_retrieval_cache_key("What is income tax?", category="tax", k=3)

    assert general_key != tax_key
    assert tax_key != tax_key_k3


# Saving retrieval results should make the next identical lookup a cache hit.
# This checks the cache directly without making any Pinecone or OpenAI calls.
def test_retrieval_cache_hit():
    docs = [MagicMock(page_content="Income tax content")]

    save_retrieval_to_cache("What is income tax?", docs, category="tax", k=5)
    cached_docs, status = get_cached_retrieval(
        "What is income tax?",
        category="tax",
        k=5,
    )

    assert cached_docs == docs
    assert status == "RETRIEVAL CACHE HIT"


# CachedRetriever should call Pinecone only once for the same query.
# The second invoke should reuse the in-memory retrieval cache.
def test_cached_retriever_reuses_cached_docs():
    base_retriever = MagicMock()
    docs = [MagicMock(page_content="Diversification content")]
    base_retriever.invoke.return_value = docs

    retriever = CachedRetriever(base_retriever, category=None, k=5)

    first_result = retriever.invoke("What is diversification?")
    second_result = retriever.invoke("What is diversification?")

    assert first_result == docs
    assert second_result == docs
    base_retriever.invoke.assert_called_once_with("What is diversification?")

