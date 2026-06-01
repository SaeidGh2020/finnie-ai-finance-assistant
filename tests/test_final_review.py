import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from agents.goal_agent import answer_goal_question
from agents.market_agent import answer_market_question, get_stock_price
from agents.portfolio_agent import (
    analyze_portfolio_with_market_data,
    create_portfolio_bar_chart,
    create_portfolio_pie_chart,
)
from agents.qna_agent import answer_general_question
from agents.tax_agent import answer_tax_question
from rag.qna_rag import get_retriever
from utils import market_cache
from workflow.finance_workflow import build_finance_workflow


# Final review workflow tests use a small local router so they do not call OpenAI.
# The dedicated router tests already cover GPT-based classification separately.
@pytest.fixture(autouse=True)
def mock_final_review_router(monkeypatch):
    def fake_route_question(question):
        question = question.lower()
        if "tax" in question or "income" in question:
            return "tax"
        if "save" in question or "years" in question:
            return "goal"
        return "general"

    monkeypatch.setattr(
        "workflow.finance_workflow.route_question",
        fake_route_question,
    )


# Tax workflow routing should use the shared QnA agent with category="tax".
# This verifies the tax path still works after removing duplicate tax agent logic.
@patch("workflow.finance_workflow.answer_general_question", return_value="Tax answer")
def test_final_workflow_routes_tax_through_qna(mock_qna):
    app = build_finance_workflow()
    result = app.invoke({
        "question": "What is income tax?",
        "category": "",
        "answer": "",
        "is_blocked": False,
    })

    assert result["category"] == "tax"
    assert result["answer"] == "Tax answer"
    mock_qna.assert_called_once_with("What is income tax?", category="tax")


# Goal workflow routing should still reach the rule-based goal agent.
# This keeps the planning path covered in the final production smoke tests.
@patch("workflow.finance_workflow.answer_goal_question", return_value="Goal answer")
def test_final_workflow_routes_goal_questions(mock_goal):
    app = build_finance_workflow()
    result = app.invoke({
        "question": "I want to save $50000 in 5 years",
        "category": "",
        "answer": "",
        "is_blocked": False,
    })

    assert result["category"] == "goal"
    assert result["answer"] == "Goal answer"
    mock_goal.assert_called_once()


# General workflow routing should still call QnA with only the current question.
# This protects the reduced-context behavior from Task 10.
@patch("workflow.finance_workflow.answer_general_question", return_value="General answer")
def test_final_workflow_routes_general_questions(mock_qna):
    app = build_finance_workflow()
    result = app.invoke({
        "question": "What is diversification?",
        "category": "",
        "answer": "",
        "is_blocked": False,
    })

    assert result["category"] == "general"
    assert result["answer"] == "General answer"
    mock_qna.assert_called_once_with("What is diversification?")


# The tax wrapper should stay thin and delegate to QnA with category="tax".
# This is the final check that duplicate tax RAG logic is not coming back.
@patch("agents.tax_agent.answer_general_question", return_value="Tax answer")
def test_final_tax_agent_delegates_to_qna(mock_qna):
    answer = answer_tax_question("What is income tax?")

    assert answer == "Tax answer"
    mock_qna.assert_called_once_with("What is income tax?", category="tax")


# Goal agent should still return structured output with recommendation and disclaimer.
# This verifies one non-LLM agent still works after the cleanup.
def test_final_goal_agent_structured_output():
    answer = answer_goal_question("I want to save $12000 in 2 years with low risk")
    data = json.loads(answer)

    assert data["agent"] == "goal"
    assert data["goal_type"] == "saving"
    assert "$500.00 per month" in data["recommendation"]
    assert "automatic monthly transfer" in data["recommendation"]
    assert len(data["recommendation"]) > 250
    assert "educational purposes only" in data["disclaimer"]


# Portfolio agent should still return structured allocation and risk output.
# Market prices are mocked so this test does not call external APIs.
@patch("agents.portfolio_agent.get_stock_price")
def test_final_portfolio_agent_structured_output(mock_price):
    mock_price.return_value = (150.0, "CACHE HIT")
    answer = analyze_portfolio_with_market_data({"AAPL": 100}, 1000)
    data = json.loads(answer)

    assert data["agent"] == "portfolio"
    assert data["risk"] == "high"
    assert data["allocation"]["holdings"][0]["ticker"] == "AAPL"
    assert data["allocation"]["holdings"][0]["estimated_value"] == 1000.0


# QnA agent should still build structured output when retrieval and LLM calls succeed.
# External services are mocked so this final review stays fast and deterministic.
@patch("agents.qna_agent.StrOutputParser")
@patch("agents.qna_agent.ChatOpenAI")
@patch("agents.qna_agent.ChatPromptTemplate.from_template")
@patch("agents.qna_agent.get_retriever")
def test_final_qna_agent_structured_output(
    mock_get_retriever,
    mock_prompt_template,
    mock_llm,
    mock_parser,
):
    class FakeChain:
        def __or__(self, other):
            return self

        def invoke(self, payload):
            assert payload["question"] == "What is diversification?"
            assert "Diversification content" in payload["context"]
            return "Diversification means spreading risk."

    doc = MagicMock()
    doc.page_content = "Diversification content"
    doc.metadata = {"source": "Riskinfo.docx"}
    mock_get_retriever.return_value.invoke.return_value = [doc]
    mock_prompt_template.return_value = FakeChain()
    answer = answer_general_question("What is diversification?")
    data = json.loads(answer)

    assert data["agent"] == "general"
    assert data["answer"] == "Diversification means spreading risk."
    assert data["sources"] == ["Riskinfo.docx"]


# Market agent should still return structured output when ticker and price are available.
# This verifies the market agent path without calling OpenAI or yfinance.
@patch("agents.market_agent.get_stock_price", return_value=(435.79, "CACHE HIT"))
@patch("agents.market_agent.extract_ticker_with_ai", return_value="TSLA")
def test_final_market_agent_structured_output(mock_ticker, mock_price):
    answer = answer_market_question("What is the latest Tesla stock price?")
    data = json.loads(answer)

    assert data["agent"] == "market"
    assert data["ticker"] == "TSLA"
    assert data["latest_price"] == 435.79
    assert data["data_source"] == "CACHE HIT"


# Stock price cache should prevent repeated yfinance calls.
# This confirms market responses can be faster and cheaper in repeated lookups.
@patch("agents.market_agent.yf.Ticker")
def test_final_stock_price_cache_skips_yfinance(mock_ticker):
    market_cache.save_price_to_cache("AAPL", 190.0)
    price, status = get_stock_price("AAPL")

    assert price == 190.0
    assert status == "CACHE HIT"
    mock_ticker.assert_not_called()


# Portfolio charts should still render when allocation data is available.
# The Streamlit UI depends on these matplotlib figures for portfolio visualization.
def test_final_portfolio_charts_render():
    pie_chart = create_portfolio_pie_chart({"AAPL": 60, "TSLA": 40})
    bar_chart = create_portfolio_bar_chart({"AAPL": 60, "TSLA": 40}, 1000)

    assert pie_chart is not None
    assert bar_chart is not None


# General Pinecone retrieval should still return documents when credentials are available.
# The test is skipped automatically on machines without Pinecone environment variables.
@pytest.mark.skipif(
    not os.getenv("PINECONE_API_KEY"),
    reason="PINECONE_API_KEY not set",
)
def test_final_pinecone_general_retrieval():
    retriever = get_retriever()
    docs = retriever.invoke("What is diversification?")

    assert len(docs) > 0


# Tax Pinecone retrieval should still be category-filtered to tax documents.
# This verifies that Incometax-style tax retrieval stays scoped after refactors.
@pytest.mark.skipif(
    not os.getenv("PINECONE_API_KEY"),
    reason="PINECONE_API_KEY not set",
)
def test_final_pinecone_tax_retrieval_filter():
    retriever = get_retriever(category="tax")
    docs = retriever.invoke("What is income tax?")

    assert len(docs) > 0
    assert all(doc.metadata.get("category") == "tax" for doc in docs)


# Streamlit UI should render structured answers as readable sections and keep safe prompts.
# This source-level smoke check avoids importing the full Streamlit app during tests.
def test_final_streamlit_ui_cleanup():
    app_source = Path("app.py").read_text(encoding="utf-8")

    assert "def render_structured_answer(data):" in app_source
    assert "st.markdown(data[\"answer\"])" in app_source
    assert "st.markdown(data[\"recommendation\"])" in app_source
    assert "Is Tesla stock a good investment right now?" not in app_source
    assert "Should I invest in Tesla?" not in app_source
