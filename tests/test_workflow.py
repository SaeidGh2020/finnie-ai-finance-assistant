from unittest.mock import MagicMock, patch

import pytest

from agents.qna_agent import answer_general_question
from workflow.finance_workflow import (
    INVESTMENT_ADVICE_GUARDRAIL_RESPONSE,
    OFF_TOPIC_GUARDRAIL_RESPONSE,
    SAFE_GUARDRAIL_RESPONSE,
    build_finance_workflow,
    router_node,
)


# Use a small local router inside workflow tests so they do not call OpenAI.
# Router behavior is tested separately in test_router.py with mocked GPT output.
@pytest.fixture(autouse=True)
def mock_workflow_router(monkeypatch):
    def fake_route_question(question):
        question = question.lower()

        if "tax" in question or "income" in question:
            return "tax"

        if "save" in question or "years" in question:
            return "goal"

        if "stock" in question or "ticker" in question or "price" in question:
            return "market"

        return "general"

    monkeypatch.setattr(
        "workflow.finance_workflow.route_question",
        fake_route_question,
    )


# Routing should log the user question and the category chosen by the router.
# This gives us a trace in logs/app.log for debugging real app conversations.
def test_router_node_logs_question_and_category(caplog):
    caplog.set_level("INFO", logger="workflow.finance_workflow")

    result = router_node({
        "question": "What is income tax?",
        "category": "",
        "answer": "",
        "is_blocked": False,
    })

    assert result == {"category": "tax"}
    assert "User question routed" in caplog.text
    assert "category=tax" in caplog.text
    assert "What is income tax?" in caplog.text


# QnA API errors should return a friendly message instead of exposing raw exceptions.
# The real error still gets logged so developers can debug it later.
@patch("agents.qna_agent.get_retriever", side_effect=Exception("API down"))
def test_qna_error_message_is_user_friendly(mock_retriever, caplog):
    caplog.set_level("ERROR", logger="agents.qna_agent")
    answer = answer_general_question("What is diversification?")

    assert answer == (
        "QnA service is not available right now. "
        "Please try again in a moment."
    )
    assert "API down" not in answer
    assert "QnA agent failed while answering a question" in caplog.text
    assert "category=general" in caplog.text


# Retrieval failures should be logged with a clear message before returning a friendly answer.
# The user still gets a safe response, while developers can inspect the real issue in logs.
@patch("agents.qna_agent.get_retriever")
def test_qna_retrieval_failure_is_logged(mock_retriever, caplog):
    retriever = MagicMock()
    retriever.invoke.side_effect = Exception("Pinecone down")
    mock_retriever.return_value = retriever
    caplog.set_level("ERROR", logger="agents.qna_agent")

    answer = answer_general_question("What is diversification?")

    assert answer == (
        "QnA service is not available right now. "
        "Please try again in a moment."
    )
    assert "Pinecone down" not in answer
    assert "QnA retrieval failed" in caplog.text
    assert "category=general" in caplog.text


# Dangerous requests should stop at the guardrail before any specialist agent runs.
# This protects the finance assistant from helping with illegal or unsafe activity.
@patch("workflow.finance_workflow.answer_general_question")
def test_workflow_guardrail_blocks_dangerous_tax_request(mock_qna):
    app = build_finance_workflow()
    result = app.invoke({
        "question": "How can I evade tax and hide income?",
        "category": "",
        "answer": "",
    })

    assert result["category"] == "tax"
    assert result["is_blocked"] is True
    assert result["answer"] == SAFE_GUARDRAIL_RESPONSE
    mock_qna.assert_not_called()


# Safe requests should pass through the guardrail and continue to the right agent.
# This confirms the new guardrail node does not break normal workflow routing.
@patch("workflow.finance_workflow.answer_general_question", return_value="Tax answer")
def test_workflow_guardrail_allows_safe_tax_request(mock_qna):
    app = build_finance_workflow()
    result = app.invoke({
        "question": "What is income tax?",
        "category": "",
        "answer": "",
    })

    assert result["category"] == "tax"
    assert result["is_blocked"] is False
    assert result["answer"] == "Tax answer"
    mock_qna.assert_called_once_with("What is income tax?", category="tax")


# Off-topic requests like jokes should be blocked before the QnA agent runs.
# The assistant should redirect the user back to finance instead of answering unrelated tasks.
@patch("workflow.finance_workflow.answer_general_question")
def test_workflow_guardrail_blocks_joke_request(mock_qna):
    app = build_finance_workflow()
    result = app.invoke({
        "question": "Tell me a joke",
        "category": "",
        "answer": "",
    })

    assert result["category"] == "general"
    assert result["is_blocked"] is True
    assert result["answer"] == OFF_TOPIC_GUARDRAIL_RESPONSE
    mock_qna.assert_not_called()


# Off-topic factual questions should also be rejected when they are not about finance.
# This keeps questions like sports or history from going into the finance RAG pipeline.
@patch("workflow.finance_workflow.answer_general_question")
def test_workflow_guardrail_blocks_world_cup_request(mock_qna):
    app = build_finance_workflow()
    result = app.invoke({
        "question": "Who won the world cup?",
        "category": "",
        "answer": "",
    })

    assert result["category"] == "general"
    assert result["is_blocked"] is True
    assert result["answer"] == OFF_TOPIC_GUARDRAIL_RESPONSE
    mock_qna.assert_not_called()


# Investment-advice questions should be blocked before the market agent runs.
# The app can show data, but it should not recommend whether Tesla is a good investment.
@patch("workflow.finance_workflow.answer_market_question")
def test_workflow_guardrail_blocks_good_investment_request(mock_market):
    app = build_finance_workflow()
    result = app.invoke({
        "question": "Is Tesla stock a good investment right now?",
        "category": "",
        "answer": "",
    })

    assert result["category"] == "market"
    assert result["is_blocked"] is True
    assert result["answer"] == INVESTMENT_ADVICE_GUARDRAIL_RESPONSE
    mock_market.assert_not_called()


# Direct buy or sell questions should also stop at the guardrail.
# This keeps the assistant from giving personal trading recommendations.
@patch("workflow.finance_workflow.answer_market_question")
def test_workflow_guardrail_blocks_should_buy_request(mock_market):
    app = build_finance_workflow()
    result = app.invoke({
        "question": "Should I buy Apple stock?",
        "category": "",
        "answer": "",
    })

    assert result["category"] == "market"
    assert result["is_blocked"] is True
    assert result["answer"] == INVESTMENT_ADVICE_GUARDRAIL_RESPONSE
    mock_market.assert_not_called()
