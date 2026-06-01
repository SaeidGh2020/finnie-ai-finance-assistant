import os
from unittest.mock import patch

import pytest

from agents.qna_agent import (
    answer_general_question,
    get_agent_name,
    get_disclaimer,
    get_prompt_instructions,
)
# QnA should switch prompt instructions when category="tax" is used.
# This keeps tax answers educational and avoids legal or professional advice.
def test_qna_tax_prompt_settings():
    instructions = get_prompt_instructions(category="tax")

    assert "tax education assistant" in instructions
    assert "Do not give legal or professional tax advice" in instructions
    assert get_agent_name(category="tax") == "tax"
    assert get_disclaimer(category="tax") == (
        "Educational only, not legal or professional tax advice."
    )


# If tax retrieval fails inside QnA, the user should still see a friendly tax message.
# The real exception is logged internally and should not be exposed in the response.
@patch("agents.qna_agent.get_retriever", side_effect=Exception("API down"))
def test_qna_tax_category_handles_errors(mock_retriever, caplog):
    caplog.set_level("ERROR", logger="agents.qna_agent")
    answer = answer_general_question("What is income tax?", category="tax")

    assert answer == (
        "Tax service is not available right now. "
        "Please try again in a moment."
    )
    assert "API down" not in answer
    assert "category=tax" in caplog.text


# Optional live test: tax RAG should retrieve Incometax.docx chunks from Pinecone.
# Skip automatically when Pinecone credentials are not configured on this machine.
@pytest.mark.skipif(
    not os.getenv("PINECONE_API_KEY"),
    reason="PINECONE_API_KEY not set",
)
def test_tax_rag_retrieves_incometax_from_pinecone():
    from rag.qna_rag import get_retriever
    retriever = get_retriever(category="tax")
    docs = retriever.invoke("What is income tax?")

    assert len(docs) > 0
    assert any(
        doc.metadata.get("source") == "Incometax.docx"
        for doc in docs
    )
    assert all(doc.metadata.get("category") == "tax" for doc in docs)
