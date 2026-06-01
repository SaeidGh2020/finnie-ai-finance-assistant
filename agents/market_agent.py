import logging
import os
import re
import yfinance as yf
from openai import OpenAI
from dotenv import load_dotenv
from utils.market_cache import get_cached_price, save_price_to_cache
from utils.structured_output import format_structured_output

# This agent answers market questions by finding a stock ticker and fetching its price.
# It uses AI first, then regex fallback, and finally yfinance with an
# in-memory cache.

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
logger = logging.getLogger(__name__)


# Ask GPT to turn a company name or phrase into a US stock ticker symbol.
# For example, "Apple" should become AAPL, and we return None if GPT is unsure.
def extract_ticker_with_ai(question):
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "Extract the US stock ticker from the user question. Return only the ticker symbol. If you are not sure, return NONE."
                },
                {
                    "role": "user",
                    "content": question
                }
            ]
        )

        ticker = response.choices[0].message.content.strip().upper()

        if ticker == "NONE":
            return None

        return ticker

    except Exception:
        logger.exception("Market agent failed to extract ticker with AI.")
        return None


# Look for ticker-like uppercase words in the question when AI extraction fails.
# We skip common English words so "WHAT IS THE PRICE" does not become a
# fake ticker.
def extract_ticker_from_text(question):
    question = question.upper()

    possible_tickers = re.findall(r"\b[A-Z]{1,5}\b", question)

    stop_words = {
        "WHAT", "IS", "THE", "PRICE", "OF", "STOCK",
        "MARKET", "CHECK", "SHOW", "ME", "TODAY",
        "HOW", "MUCH", "DOES", "COST", "SHARE"
    }

    for word in possible_tickers:
        if word not in stop_words:
            return word

    return None


# Get the latest stock price for one ticker, using cache before calling yfinance.
# If live data is found, we save it in cache so the next request can be faster.
def get_stock_price(ticker):
    ticker = ticker.upper()

    cached_price, cache_status = get_cached_price(ticker)

    if cached_price is not None:
        return cached_price, cache_status

    try:
        stock = yf.Ticker(ticker)
        data = stock.history(period="1d")

        if data.empty:
            return None, "NO DATA"

        latest_price = data["Close"].iloc[-1]
        save_price_to_cache(ticker, latest_price)

        return latest_price, "FETCHED FROM YFINANCE"

    except Exception:
        logger.exception("Market agent failed to fetch price from yfinance.")
        return None, "MARKET DATA UNAVAILABLE"


# Main market agent entry point used by the LangGraph workflow.
# It tries to detect a ticker, fetch a price, and return a simple
# formatted answer.
def answer_market_question(question):
    ticker = extract_ticker_with_ai(question)

    if not ticker:
        ticker = extract_ticker_from_text(question)

    if ticker:
        price, cache_status = get_stock_price(ticker)

        if price is not None:
            return format_structured_output({
                "agent": "market",
                "ticker": ticker,
                "latest_price": round(float(price), 2),
                "data_source": cache_status,
                "provider": "Yahoo Finance/yfinance",
                "disclaimer": "Educational only, not financial advice.",
            })

        return format_structured_output({
            "agent": "market",
            "ticker": ticker,
            "latest_price": None,
            "data_source": cache_status,
            "message": "Market data is temporarily unavailable. Please try again in a moment.",
            "disclaimer": "Educational only, not financial advice.",
        })

    return format_structured_output({
        "agent": "market",
        "status": "needs_input",
        "message": "Please include a company name or ticker, like Apple, Nvidia, TSLA, or MSFT.",
    })
