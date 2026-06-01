import json
from unittest.mock import patch
from agents.portfolio_agent import (
    analyze_portfolio_with_market_data,
    calculate_portfolio_value,
    extract_portfolio,
    extract_total_amount,
)


# Read the total investment amount from text like "$10,000".
# If no amount is present, the parser should return None instead of guessing.

def test_extract_total_amount():

    assert extract_total_amount("portfolio with $10,000") == 10000.0
    assert extract_total_amount("no amount") is None


# Convert portfolio percentages into real dollar values for each ticker.
# This helper is used when the user gives both allocations and a total amount.

def test_calculate_portfolio_value():
    portfolio = {"AAPL": 50, "TSLA": 50}
    values = calculate_portfolio_value(portfolio, 10000)

    assert values["AAPL"] == 5000.0
    assert values["TSLA"] == 5000.0


# Parse "50% Apple and 50% Tesla" into ticker percentages using mocked AI
# ticker lookup.
# We mock ticker extraction here so the test does not call OpenAI during
# unit testing.

@patch("agents.portfolio_agent.extract_ticker_with_ai")
def test_extract_portfolio(mock_ticker):
    mock_ticker.side_effect = lambda name: {
        "apple": "AAPL",
        "tesla": "TSLA",
    }.get(name.strip().lower())
    question = "50% Apple and 50% Tesla with $10,000"
    portfolio = extract_portfolio(question)

    assert portfolio == {"AAPL": 50, "TSLA": 50}


# If the user gives no portfolio data, return a helpful instruction message.
# This prevents the agent from trying to analyze an empty portfolio dictionary.

def test_empty_portfolio_message():
    answer = analyze_portfolio_with_market_data({}, None)
    data = json.loads(answer)

    assert data["status"] == "needs_input"
    assert "Please enter your portfolio" in data["message"]


