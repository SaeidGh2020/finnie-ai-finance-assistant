import re
import matplotlib.pyplot as plt

from agents.market_agent import get_stock_price, extract_ticker_with_ai
from utils.structured_output import format_structured_output

# This agent reads portfolio percentages from user text and builds an analysis report.
# It also creates charts that the Streamlit app can display on the
# Portfolio page.


# Pull a total investment amount like $25,000 from the user's question.
# If no dollar value is found, the report can still show percentages and
# prices only.
def extract_total_amount(question):
    match = re.search(r"\$([\d,]+)", question)

    if match:
        return float(match.group(1).replace(",", ""))

    return None


# Parse allocation text such as "50% Apple and 50% Tesla" into ticker percentages.
# Company names are converted to tickers with the same AI helper used by
# the market agent.
def extract_portfolio(question):
    question = question.replace(" and ", ", ")

    matches = re.findall(
        r"(\d+)%\s+([A-Za-z\s]+?)(?=,|\s+\d+%|with|\$|$)",
        question,
        re.IGNORECASE
    )

    portfolio = {}

    for percent, asset in matches:
        ticker = extract_ticker_with_ai(asset)

        if ticker:
            portfolio[ticker] = int(percent)

    return portfolio


# Turn each portfolio percentage into a dollar value when a total amount is known.
# For example, 50% of $10,000 becomes $5,000 for that ticker.
def calculate_portfolio_value(portfolio, total_amount):
    values = {}

    for ticker, percent in portfolio.items():
        values[ticker] = (percent / 100) * total_amount

    return values


# Build the main portfolio analysis as a structured JSON-style response.
# The response keeps risk, allocation, market data, and recommendation in predictable fields.
def analyze_portfolio_with_market_data(portfolio, total_amount):
    if not portfolio:
        return format_structured_output({
            "agent": "portfolio",
            "status": "needs_input",
            "message": "Please enter your portfolio like: 50% Apple, 30% Tesla, 20% Nvidia.",
            "recommendation": "Add portfolio percentages so I can analyze allocation and risk.",
            "disclaimer": "Educational only, not financial advice.",
        })

    total_allocation = sum(portfolio.values())

    values = None
    if total_amount:
        values = calculate_portfolio_value(portfolio, total_amount)

    holdings = []

    for ticker, percent in portfolio.items():
        price, cache_status = get_stock_price(ticker)

        holding = {
            "ticker": ticker,
            "allocation_percent": percent,
            "latest_price": round(float(price), 2) if price is not None else None,
            "data_source": cache_status,
        }

        if values:
            holding["estimated_value"] = round(values[ticker], 2)

        holdings.append(holding)

    if len(portfolio) == 1:
        risk = "high"
        recommendation = "This portfolio has no diversification. Consider spreading risk across more assets."
    elif len(portfolio) == 2:
        risk = "medium-high"
        recommendation = "This portfolio has some diversification, but it is still concentrated."
    else:
        risk = "medium"
        recommendation = "This portfolio is more diversified, but allocation and risk should still be reviewed."

    return format_structured_output({
        "agent": "portfolio",
        "risk": risk,
        "allocation": {
            "total_percent": total_allocation,
            "holdings": holdings,
        },
        "total_investment": total_amount,
        "recommendation": recommendation,
        "disclaimer": "Educational only, not financial advice.",
    })


# Entry point called by the LangGraph portfolio node.
# It parses the question once and then delegates to the analysis builder.
def answer_portfolio_question(question):
    portfolio = extract_portfolio(question)
    total_amount = extract_total_amount(question)

    return analyze_portfolio_with_market_data(portfolio, total_amount)


# Create a pie chart showing how the portfolio is split by percentage.
# The Streamlit app displays this figure when portfolio data is available.
def create_portfolio_pie_chart(portfolio):
    if not portfolio:
        return None

    labels = list(portfolio.keys())
    sizes = list(portfolio.values())

    fig, ax = plt.subplots(figsize=(4, 4))

    ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Portfolio Allocation")
    ax.axis("equal")

    return fig


# Create a bar chart showing dollar value per ticker when a total amount exists.
# If the user did not provide a total investment amount, this chart is skipped.
def create_portfolio_bar_chart(portfolio, total_amount):
    if not portfolio or total_amount is None:
        return None

    labels = []
    values = []

    for ticker, percent in portfolio.items():
        value = (percent / 100) * total_amount
        labels.append(ticker)
        values.append(value)

    fig, ax = plt.subplots(figsize=(4, 3))

    ax.bar(labels, values)
    ax.set_title("Portfolio Value Distribution ($)")
    ax.set_xlabel("Stocks")
    ax.set_ylabel("Value ($)")

    return fig
