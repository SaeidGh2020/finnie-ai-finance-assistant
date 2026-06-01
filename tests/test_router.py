from unittest.mock import patch

import pytest
from router import (
    fallback_route_question,
    normalize_category,
    route_question,
)


# Build a simple fake OpenAI response that looks like the real chat completion object.
# This lets us test GPT-based routing without calling the real OpenAI API.
def fake_openai_response(category):
    class Message:
        content = category

    class Choice:
        message = Message()

    class Response:
        choices = [Choice()]

    return Response()


# Check that GPT classifier output is accepted for each supported category.
# The router should return exactly the category that GPT selected.
@pytest.mark.parametrize(
    "question,expected",
    [
        ("My portfolio is 50% Apple", "portfolio"),
        ("50% Apple and 50% Tesla", "portfolio"),
        ("What is my allocation?", "portfolio"),
        ("What is income tax?", "tax"),
        ("What is a Roth IRA?", "tax"),
        ("What is Apple stock price?", "market"),
        ("Show me the ticker for Tesla", "market"),
        ("I want to save $50000 in 3 years", "goal"),
        ("What is diversification?", "general"),
        ("What is an ETF?", "general"),
        ("", "general"),
    ],
)
@patch("router.client.chat.completions.create")
def test_route_question_uses_gpt_classifier(mock_openai, question, expected):
    mock_openai.return_value = fake_openai_response(expected)

    assert route_question(question) == expected
    mock_openai.assert_called_once()


# Invalid GPT labels should never reach the workflow as real categories.
# When the model returns something unexpected, the router safely uses general.
def test_normalize_category_falls_back_to_general():
    assert normalize_category("tax") == "tax"
    assert normalize_category("MARKET") == "market"
    assert normalize_category("random-label") == "general"


# If GPT classification fails, the router should use the local fallback.
# This keeps the app working during temporary OpenAI outages.
@patch("router.client.chat.completions.create", side_effect=Exception("API down"))
def test_route_question_uses_fallback_when_gpt_fails(mock_openai, caplog):
    caplog.set_level("ERROR", logger="router")

    category = route_question("What is income tax?")

    assert category == "tax"
    assert "API down" not in category
    assert "GPT router classification failed." in caplog.text


# Portfolio fallback routing should still win when text also mentions stock or price.
# This matters during API outages because portfolio questions can include market words.
def test_fallback_portfolio_routes_before_market():
    question = "My portfolio has 50% Apple stock price"

    assert fallback_route_question(question) == "portfolio"
