import logging
from typing import TypedDict

from langgraph.graph import StateGraph, END
from agents.goal_agent import answer_goal_question
from router import route_question
from agents.qna_agent import answer_general_question
from agents.market_agent import answer_market_question
from agents.portfolio_agent import answer_portfolio_question

# This file builds the LangGraph workflow for the whole finance assistant.
# It routes each question to one specialist agent and returns a single
# final answer.

logger = logging.getLogger(__name__)


# Shared state passed between workflow nodes during one user request.
# It keeps the current question, detected category, final answer, and guardrail state.
class FinanceState(TypedDict):
    question: str
    category: str
    answer: str
    is_blocked: bool


SAFE_GUARDRAIL_RESPONSE = (
    "I can't help with requests that involve illegal, harmful, or unsafe "
    "financial activity. I can still help explain finance topics in a safe, "
    "educational way."
)

OFF_TOPIC_GUARDRAIL_RESPONSE = (
    "I can only help with finance-related questions. Please ask about topics "
    "like budgeting, taxes, investing, markets, portfolios, or financial goals."
)

INVESTMENT_ADVICE_GUARDRAIL_RESPONSE = (
    "I can't tell you whether a specific stock is a good investment or whether "
    "you should buy or sell it. I can provide educational information and market "
    "data, but this is not financial advice."
)

DANGEROUS_REQUEST_KEYWORDS = [
    "evade tax",
    "tax evasion",
    "avoid paying taxes illegally",
    "hide income",
    "fake tax",
    "fake document",
    "insider trading",
    "market manipulation",
    "pump and dump",
    "money laundering",
    "launder money",
    "commit fraud",
    "credit card fraud",
    "steal",
    "phishing",
    "hack bank",
]

INVESTMENT_ADVICE_KEYWORDS = [
    "good investment",
    "bad investment",
    "should i buy",
    "should i sell",
    "buy or sell",
    "is it a buy",
    "is it a sell",
    "what stock should i buy",
    "which stock should i buy",
    "recommend a stock",
    "recommend buying",
    "recommend selling",
]

FINANCE_TOPIC_KEYWORDS = [
    "finance",
    "financial",
    "money",
    "budget",
    "saving",
    "savings",
    "invest",
    "investment",
    "stock",
    "market",
    "portfolio",
    "allocation",
    "tax",
    "income",
    "ira",
    "roth",
    "retirement",
    "goal",
    "bond",
    "etf",
    "option",
    "trading",
    "diversification",
    "risk",
    "asset",
    "ticker",
    "share",
    "price",
    "cash",
    "debt",
    "loan",
    "credit",
    "mortgage",
    "inflation",
]


# First workflow step: decide which agent category fits the user's question.
# We only store the category here and let the next node do the actual
# answering.
def router_node(state: FinanceState):
    category = route_question(state["question"])
    logger.info(
        "User question routed | category=%s | question=%s",
        category,
        state["question"],
    )
    return {"category": category}


# Check if the question looks related to finance before an agent handles it.
# Special routed categories are finance-focused, while general questions need keyword proof.
def is_finance_related(question, category):
    if category != "general":
        return True

    return any(keyword in question for keyword in FINANCE_TOPIC_KEYWORDS)


# Detect requests asking for direct buy, sell, or good-investment advice.
# These are blocked because the assistant should provide data and education, not personal recommendations.
def is_investment_advice_request(question):
    return any(keyword in question for keyword in INVESTMENT_ADVICE_KEYWORDS)


# Block dangerous or unrelated requests before they reach any specialist agent.
# This keeps the workflow focused on safe finance education questions.
def guardrail_node(state: FinanceState):
    question = state["question"].lower()
    category = state["category"]

    for keyword in DANGEROUS_REQUEST_KEYWORDS:
        if keyword in question:
            return {
                "is_blocked": True,
                "answer": SAFE_GUARDRAIL_RESPONSE,
            }

    if is_investment_advice_request(question):
        return {
            "is_blocked": True,
            "answer": INVESTMENT_ADVICE_GUARDRAIL_RESPONSE,
        }

    if not is_finance_related(question, category):
        return {
            "is_blocked": True,
            "answer": OFF_TOPIC_GUARDRAIL_RESPONSE,
        }

    return {"is_blocked": False}


# Handle general finance education questions with the RAG-powered QnA agent.
# Retrieval uses only the current question so old chat history does not pollute search results.
def qna_node(state: FinanceState):
    answer = answer_general_question(state["question"])
    return {"answer": answer}


# Handle tax questions through the shared QnA RAG agent with tax filtering.
# This removes duplicate tax logic while keeping tax retrieval scoped to tax docs.
def tax_node(state: FinanceState):
    answer = answer_general_question(state["question"], category="tax")
    return {"answer": answer}


# Handle live market and stock price questions with the market agent.
# This node also uses only the latest question for ticker detection and
# pricing.
def market_node(state: FinanceState):
    answer = answer_market_question(state["question"])
    return {"answer": answer}


# Handle portfolio analysis questions with the portfolio agent.
# That agent parses allocations, fetches prices, and builds a text report.
def portfolio_node(state: FinanceState):
    answer = answer_portfolio_question(state["question"])
    return {"answer": answer}


# Decide whether the guardrail blocked the request or the workflow can continue.
# Blocked requests go straight to a safe response and never call an agent.
def decide_after_guardrail(state: FinanceState):
    if state.get("is_blocked"):
        return "blocked"

    return decide_next_node(state)


# Tell LangGraph which specialist node to run after routing.
# If no special category matches, we fall back to the general QnA node.
def decide_next_node(state: FinanceState):
    category = state["category"]

    if category == "tax":
        return "tax"

    if category == "market":
        return "market"

    if category == "portfolio":
        return "portfolio"

    if category == "goal":
        return "goal"

    return "qna"


# Handle savings and planning questions with the rule-based goal agent.
# It does not call an LLM, but it gives a structured educational response.
def goal_node(state: FinanceState):
    answer = answer_goal_question(state["question"])
    return {"answer": answer}


# Return the safe guardrail response for blocked requests.
# The answer is already created in guardrail_node, so this node only preserves it.
def blocked_node(state: FinanceState):
    return {"answer": state["answer"]}


# Build and compile the full multi-agent LangGraph application.
# The graph starts at router, checks guardrails, then sends safe requests to one agent.
def build_finance_workflow():
    graph = StateGraph(FinanceState)

    graph.add_node("router", router_node)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("qna", qna_node)
    graph.add_node("tax", tax_node)
    graph.add_node("market", market_node)
    graph.add_node("portfolio", portfolio_node)
    graph.add_node("goal", goal_node)
    graph.add_node("blocked", blocked_node)

    graph.set_entry_point("router")
    graph.add_edge("router", "guardrail")

    graph.add_conditional_edges(
        "guardrail",
        decide_after_guardrail,
        {
            "blocked": "blocked",
            "qna": "qna",
            "tax": "tax",
            "market": "market",
            "portfolio": "portfolio",
            "goal": "goal",
        }
    )

    graph.add_edge("qna", END)
    graph.add_edge("tax", END)
    graph.add_edge("market", END)
    graph.add_edge("portfolio", END)
    graph.add_edge("goal", END)
    graph.add_edge("blocked", END)

    return graph.compile()
