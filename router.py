import logging
import os

from dotenv import load_dotenv
from openai import OpenAI

# This file decides which specialist agent should handle a user question.
# The main classifier uses GPT, and a small local fallback keeps the app usable if the API is unavailable.

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
logger = logging.getLogger(__name__)

ROUTER_CATEGORIES = {"general", "tax", "market", "portfolio", "goal"}


# Clean and validate the category returned by GPT before the workflow uses it.
# If GPT returns anything outside the allowed labels, we safely fall back to general.
def normalize_category(category):
    cleaned_category = category.strip().lower()

    if cleaned_category in ROUTER_CATEGORIES:
        return cleaned_category

    return "general"


# Ask GPT to classify the user's question into exactly one workflow category.
# The prompt is intentionally strict so the router only returns labels the graph understands.
def classify_question_with_gpt(question):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
You classify finance assistant questions.

Return exactly one category from this list:
general
tax
market
portfolio
goal

Use tax for tax, IRA, Roth, filing, deduction, or income tax questions.
Use market for stock prices, tickers, company shares, market trends, or live market data.
Use portfolio for holdings, allocations, percentages, diversification of a user's portfolio, or portfolio analysis.
Use goal for saving goals, retirement planning, budgeting plans, timelines, or monthly saving targets.
Use general for broad finance education or anything that does not clearly fit another category.
Return only the category word.
""",
            },
            {
                "role": "user",
                "content": question,
            },
        ],
    )

    return normalize_category(response.choices[0].message.content)


# Local fallback used only when GPT classification fails.
# This keeps routing reliable during API outages without exposing the error to users.
def fallback_route_question(question):
    question = question.lower()

    if (
        "portfolio" in question
        or "%" in question
        or "allocation" in question
        or "invested" in question
        or "my holdings" in question
    ):
        return "portfolio"

    if "tax" in question or "ira" in question or "roth" in question:
        return "tax"

    if (
        "stock" in question
        or "market" in question
        or "price" in question
        or "ticker" in question
        or "share price" in question
    ):
        return "market"

    if (
        "goal" in question
        or "save" in question
        or "saving" in question
        or "retirement" in question
        or "years" in question
        or "plan" in question
    ):
        return "goal"

    return "general"


# Read the user's question and return the best matching agent category.
# GPT is the primary classifier, while the fallback is only for API failures.
def route_question(question):
    try:
        return classify_question_with_gpt(question)
    except Exception:
        logger.exception("GPT router classification failed.")
        return fallback_route_question(question)
