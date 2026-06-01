## Minimal Project Architecture

```mermaid
flowchart TB

    User --> Workflow

    Router --> Workflow
    Workflow --> Router

    Workflow --> Guardrail
    Guardrail --> Workflow

    Workflow --> AgentSelection

    AgentSelection --> QNA["QnA + Tax Agent"]
    AgentSelection --> MarketAgent
    AgentSelection --> PortfolioAgent
    AgentSelection --> GoalAgent


    QNA --> RAG["RAG"]
    QNA  --> Cache[" QNA Cache"]
    RAG --> FinanceDocs["Finance Docs"]
    RAG --> Pinecone["Pinecone"]


  
    MarketAgent --> MarketCache["Market Cache"]


    PortfolioAgent --> MarketCache["Market Cache"]
    PortfolioAgent --> Parser["Portfolio Parser"]
    PortfolioAgent --> PortfolioChart["Portfolio Chart"]
    MarketCache --> YFinance["yfinance"]

    GoalAgent --> Rules["Rule-Based Logic"]
```

The project uses a simple layered architecture:

- `app.py` is the Streamlit presentation layer.
- `workflow/finance_workflow.py` controls routing, guardrails, and agent execution with LangGraph.
- `router.py` classifies each question into `general`/`tax`, `market`, `portfolio`, or `goal`.
- `agents/` contains the specialist finance agents.
- `rag/` connects finance documents to Pinecone for retrieval-based answers.
- `utils/` contains shared helpers for validation, logging, caching, and output formatting.

## Project Overview

AI Finance Assistant is a multi-agent finance education app built with Streamlit, LangGraph, Pinecone, OpenAI, and yfinance.

The app helps users ask beginner-friendly finance questions, analyze simple portfolios, look up market prices, and plan basic financial goals. It is designed for educational use only and does not provide personal financial, tax, legal, or investment advice.

## Main Features

- **Streamlit UI** with four pages:
  - Chat
  - Portfolio
  - Market
  - Goals
- **LangGraph workflow** for routing each question to the right agent.
- **GPT-based router** with five categories:
  - `general`
  - `tax`
  - `market`
  - `portfolio`
  - `goal`
- **Guardrail node** after the router.
- **RAG with Pinecone** for document-based finance answers.
- **Tax RAG through QnA** using `category="tax"`.
- **Stock price lookup** using yfinance.
- **Stock price cache** to reduce repeated yfinance calls.
- **Retrieval cache** to reduce repeated Pinecone calls.
- **Structured JSON-style outputs** rendered in a readable Streamlit format.
- **Portfolio pie and bar charts**.
- **Goal planning calculations** for saving, retirement, and monthly investing.
- **Logging** to `logs/app.log`.
- **Automated tests** with pytest.

## Current Folder Structure

```text
Ai_finance_assistant_new/
├── agents/
│   ├── goal_agent.py
│   ├── market_agent.py
│   ├── portfolio_agent.py
│   ├── qna_agent.py
│   └── tax_agent.py
├── data/
│   ├── finance_docs/
│   └── sample/
│       └── sample_portfolio.json
├── logs/
│   ├── .gitkeep
│   └── app.log
├── rag/
│   └── qna_rag.py
├── styles/
│   └── main.css
├── tests/
├── utils/
├── workflow/
│   └── finance_workflow.py
├── app.py
├── requirements.txt
├── pytest.ini
├── .env.example
├── .gitignore
└── README.md
```

## Environment Variables

Create a `.env` file in the project root.

Use `.env.example` as a template:

```env
OPENAI_API_KEY=your_openai_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=ai-finance-assistant
```

Important:

- Do not commit `.env`.
- `.env.example` is safe to commit because it does not contain real keys.
- `.gitignore` is configured to ignore `.env`.

## Installation

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run the App

```powershell
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## RAG Document Ingestion

Finance documents are stored in:

```text
data/finance_docs/
```

The RAG system supports:

- `.docx`
- `.txt`

To upload or refresh documents in Pinecone:

```powershell
python rag/qna_rag.py
```

The loader:

- walks through subfolders inside `data/finance_docs`
- skips Word lock files like `~$file.docx`
- adds metadata such as source file and category
- creates section-aware chunks when possible
- uploads chunks to Pinecone

## Agents

### QnA Agent

The QnA agent answers general finance education questions using RAG.

It:

- retrieves related document chunks from Pinecone
- injects the retrieved context into the LLM prompt
- returns structured output with answer, sources, and disclaimer

### Tax Agent

Tax questions now reuse the QnA agent.

The tax path calls:

```python
answer_general_question(question, category="tax")
```

This removes duplicate tax logic and keeps tax retrieval scoped to tax documents.

### Market Agent

The market agent:

- extracts a ticker using OpenAI
- falls back to regex ticker extraction if needed
- checks stock price cache first
- calls yfinance only when cache misses
- returns structured market data

It does not provide buy or sell recommendations.

### Portfolio Agent

The portfolio agent:

- extracts percentage allocations from text
- converts company names to tickers
- fetches stock prices through the market cache
- estimates dollar values when total amount is given
- returns structured allocation and risk output
- creates pie and bar charts

Example prompt:

```text
My portfolio is 50% Apple and 50% Tesla with $10,000. Analyze my allocation and risk.
```

### Goal Agent

The goal agent is rule-based.

It can extract:

- dollar amount
- number of years
- target age
- risk level
- goal type

It returns a structured response with a detailed recommendation and risk suggestion.

## Workflow

The workflow is built with LangGraph and works like the main process controller for the app.

It does not answer the question by itself. Instead, it decides which step should run first, which path should be used next, and which specialist agent should handle the request.

Current flow:

```text
User Question
  ↓
Router
  ↓
Guardrail
  ↓
Agent Selection
  ↓
Specialist Agent
  ↓
Structured Response
  ↓
Streamlit UI
```

The router classifies questions into:

```text
general
tax
market
portfolio
goal
```

After the router chooses a category(by openAi), the guardrail checks whether the request is safe, finance-related, and appropriate for an educational assistant.

The guardrail can stop the request before it reaches any agent. This happens when the user asks something unsafe, off-topic, or too close to direct investment advice, such as asking whether they should buy or sell a specific stock.

If the request passes the guardrail, the workflow sends it to the correct agent:

- `general` questions go to the QnA agent.
- `tax` questions go to the QnA agent with `category="tax"`.
- `market` questions go to the market agent.
- `portfolio` questions go to the portfolio agent.
- `goal` questions go to the goal planning agent.

Each agent returns a structured JSON-style response. The Streamlit UI then renders that response in a readable format, including fields such as answer text, recommendation, risk information, sources, market data, or disclaimers depending on the agent.

In short, the workflow keeps the app organized:

```text
Router decides the category.
Guardrail checks safety.
Workflow sends the question to the right agent.
Agent creates the answer.
Streamlit displays the final response.
```

## Guardrails

Guardrails are implemented inside the workflow before any agent runs.

They block:

### Dangerous Requests

Examples:

```text
How can I evade tax?
How can I hide income?
How can I do insider trading?
```

### Off-Topic Requests

Examples:

```text
Tell me a joke
Who won the world cup?
```

### Investment Advice Requests

Examples:

```text
Is Tesla stock a good investment?
Should I buy Apple stock?
Should I sell TSLA?
```

The assistant can provide education and market data, but it does not recommend buying or selling specific assets.

## Input Validation

The UI validates user questions before sending them to the workflow.

It rejects:

- empty questions
- questions shorter than 3 characters
- questions longer than 1000 characters

This prevents accidental or oversized prompts from reaching the agents.

## Caching

### Stock Price Cache

Implemented in:

```text
utils/market_cache.py
```

It stores stock prices in memory for 30 minutes.

This reduces repeated yfinance calls for the same ticker.

### Retrieval Cache

Implemented in:

```text
utils/retrieval_cache.py
```

It stores Pinecone retrieval results for repeated questions.

The cache key includes:

- query
- category
- number of retrieved documents

This prevents general retrieval and tax-only retrieval from mixing.

## Logging

Logging is configured in:

```text
utils/app_logging.py
```

Logs are written to:

```text
logs/app.log
```

The log records:

- user question
- routed category
- timestamp
- API errors
- retrieval failures

`logs/app.log` is ignored by Git. `logs/.gitkeep` keeps the logs folder in the repository.

## Structured Outputs

Agents return structured JSON-style responses.

The Streamlit UI renders these responses in a readable way:

- main answer as text
- recommendation as a separate section
- details as JSON
- sources as captions
- disclaimer as caption

This makes the output easier to read than raw JSON.

## Tests

Tests are written with pytest.

Run all tests:

```powershell
pytest tests -v
```

Run a quick summary:

```powershell
pytest tests -q
```

Current test coverage includes:

- input validation
- GPT router classification with mocks
- workflow routing
- guardrail blocking
- QnA error handling
- tax routing through QnA
- Pinecone retriever filtering
- retrieval cache
- stock price cache
- portfolio parsing
- portfolio charts
- goal parsing and recommendations
- final review smoke tests

Latest full test result:

```text
65 passed, 1 warning
```

The warning comes from `langchain-community` deprecation messaging. It does not currently break the app.

## Manual Test Examples

### Chat

```text
Explain options trading in simple terms with a beginner-friendly example.
```

### Tax

```text
How does income tax work for a beginner?
```

### Market

```text
What is the latest Tesla stock price today?
```

### Portfolio

```text
My portfolio is 50% Apple and 50% Tesla with $10,000. Analyze my allocation and risk.
```

### Goals

```text
I have $500 per month available. How can I think about a long-term financial plan?
```

## Files Added for Production Cleanup

### `.gitignore`

Keeps secrets, virtual environments, cache files, and logs out of Git.

### `.env.example`

Shows which environment variables are needed without exposing real API keys.

### `logs/.gitkeep`

Keeps the `logs/` folder in Git while ignoring actual `.log` files.

### `data/sample/sample_portfolio.json`

Provides a simple portfolio example for documentation, demo, or future upload features.

## Important Notes

- This project is for education only.
- It does not provide personal financial advice.
- It does not provide legal or professional tax advice.
- It does not recommend buying or selling specific stocks.
- API keys must stay private in `.env`.

## Possible Future Improvements

- Add a `src/` package layout after submission.
- Add a richer UI for structured outputs instead of basic sections.
- Add more finance documents to improve RAG quality.
- Add a README demo script for the presentation video.
- Add pinned dependency versions in `requirements.txt`.
- Migrate away from deprecated `langchain-community` imports when convenient.

