import json
import streamlit as st
from utils.app_logging import setup_logging
from utils.input_validation import validate_question
from workflow.finance_workflow import build_finance_workflow
from agents.portfolio_agent import (
    extract_portfolio,
    extract_total_amount,
    create_portfolio_pie_chart,
    create_portfolio_bar_chart,
)

# This is the main Streamlit UI for the AI Finance Assistant.
# It shows four pages and sends each user question to the LangGraph workflow.

setup_logging()


# Set the browser tab title, icon, and wide layout for the dashboard.
# This runs once when the app starts and affects the whole Streamlit page.
st.set_page_config(
    page_title="AI Finance Assistant",
    page_icon="💰",
    layout="wide"
)


# Each page shares the same input box but has its own title and example questions.
# The answer_key tells us where to store the last answer for non-chat pages.
PAGES = {
    "Chat": {
        "menu": "💬 Chat",
        "title": "Ask anything about finance",
        "placeholder": "Ask a question about finance, investments, or your portfolio...",
        "answer_key": None,
        "examples": [
            "Explain options trading in simple terms with a beginner-friendly example.",
            "What are bonds, and how are government bonds different from corporate bonds?",
            "How does income tax work for a beginner?",
            "What is diversification, and why does it matter in investing?",
        ],
    },
    "Portfolio": {
        "menu": "📊 Portfolio",
        "title": "Portfolio Analysis",
        "placeholder": "Ask a question about your portfolio...",
        "answer_key": "portfolio_answer",
        "examples": [
            "My portfolio is 50% Apple and 50% Tesla with $10,000. Analyze my allocation and risk."
        ],
    },
    "Market": {
        "menu": "📈 Market",
        "title": "Market Lookup",
        "placeholder": "Ask about stocks, market trends, or financial news...",
        "answer_key": "market_answer",
        "examples": [
            "What is the latest Tesla stock price today?",
            "Show me the latest TSLA price from market data.",
            "What is the latest Apple stock price today?",
        ],
    },
    "Goals": {
        "menu": "🎯 Goals",
        "title": "Goal Planning",
        "placeholder": "Ask about saving, budgeting, retirement, or financial goals...",
        "answer_key": "goal_answer",
        "examples": [
            "I want to retire at age 60. How can I estimate a monthly savings target?",
            "I want to buy a house in 5 years. How can I create a savings plan?",
            "I have $500 per month available. How can I think about a long-term financial plan?",
        ],
    },
}

# Read the custom CSS file and inject it into the Streamlit page.
# This keeps styling separate from Python logic in styles/main.css.
def load_css(css_file):
    with open(css_file, "r", encoding="utf-8") as file:
        st.markdown(f"<style>{file.read()}</style>", unsafe_allow_html=True)


# Create default session values the first time the app loads.
# Streamlit reruns the script often, so we only set keys that are still
# missing.
def init_session_state():
    defaults = {
        "chat_messages": [],
        "page": "Chat",
        "input_key": 0,
        "pills_key": 0,
        "selected_question": "",
        "portfolio_answer": "",
        "portfolio_data": {},
        "portfolio_total": None,
        "market_answer": "",
        "goal_answer": "",
    }

    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


# Clear the text box and example pill selection after send or page change.
# We bump key counters so Streamlit creates fresh input widgets on the
# next rerun.
def reset_input():
    st.session_state["selected_question"] = ""
    st.session_state["input_key"] += 1
    st.session_state["pills_key"] += 1


# Send one user question through the compiled LangGraph finance workflow.
# Only the current question is sent so retrieval stays focused and token usage stays low.
def run_workflow(question):
    result = finance_app.invoke({
        "question": question,
        "category": "",
        "answer": "",
        "is_blocked": False,
    })

    return result


# Render one sidebar menu button and highlight the page the user is on.
# Clicking a menu item switches pages and clears the current input state.
def menu_item(label, page_name):
    if st.session_state["page"] == page_name:
        st.markdown(
            f'<div class="active-menu">{label}</div>',
            unsafe_allow_html=True)
    else:
        if st.button(label, key=f"menu_{page_name}"):
            st.session_state["page"] = page_name
            reset_input()
            st.rerun()


# Draw the left sidebar with navigation and a short project feature paragraph.
# This gives users a simple way to move between Chat, Portfolio, Market,
# and Goals.
def render_sidebar():
    with st.sidebar:
        st.markdown("## 💰 AI Finance")
        st.caption("Multi-Agent Finance Assistant")
        st.markdown("<br>", unsafe_allow_html=True)

        for page_name, page_data in PAGES.items():
            menu_item(page_data["menu"], page_name)

        st.divider()

        st.markdown("### Project Features")
        st.write(
            "This project uses a LangGraph workflow to route finance questions "
            "to the right agent. It also uses RAG with Pinecone for document-based "
            "answers, real market data for stock lookups, portfolio charts for "
            "allocation analysis, and goal planning tools for simple saving and "
            "retirement estimates."
        )


# Show the main app title and subtitle at the top of every page.
# These use CSS classes so the landing text matches the custom dashboard theme.
def render_header():
    st.markdown(
        '<div class="main-title">AI Finance Assistant</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">An intelligent multi-agent assistant for finance education, market data, portfolio analysis, and goal planning.</div>',
        unsafe_allow_html=True)


# Render the shared question box, Send button, and Clear Chat button.
# All pages reuse this layout so the user experience stays consistent.
def render_question_box(placeholder):
    input_col, button_col = st.columns([8, 1])

    with input_col:
        question = st.text_area(
            "Question",
            value=st.session_state["selected_question"],
            placeholder=placeholder,
            key=f"chat_input_box_{st.session_state['input_key']}",
            height=112,
            label_visibility="collapsed",
        )

    with button_col:
        send_clicked = st.button(
            "Send",
            use_container_width=True,
            type="primary")
        clear_clicked = st.button("Clear Chat", use_container_width=True)

    return question, send_clicked, clear_clicked


# Render supporting structured fields after the main answer text.
# Long explanations stay readable, while JSON-like details remain available below.
def render_structured_answer(data):
    agent = data.get("agent")
    if agent:
        st.caption(f"Agent: {agent}")

    if "answer" in data:
        st.markdown(data["answer"])

    if "recommendation" in data:
        st.markdown("**Recommendation**")
        st.markdown(data["recommendation"])

    if "risk_suggestion" in data:
        st.markdown("**Risk suggestion**")
        st.markdown(data["risk_suggestion"])

    detail_fields = {
        key: value
        for key, value in data.items()
        if key not in {
            "agent",
            "answer",
            "recommendation",
            "risk_suggestion",
            "disclaimer",
            "sources",
        }
    }

    if detail_fields:
        st.markdown("**Details**")
        st.json(detail_fields)

    sources = data.get("sources")
    if sources:
        st.caption(f"Sources: {', '.join(sources)}")

    disclaimer = data.get("disclaimer")
    if disclaimer:
        st.caption(disclaimer)


# Render agent answers in the best readable format for the UI.
# Structured answers are displayed as readable sections instead of raw JSON.
def render_answer(answer):
    if not answer:
        return

    if answer.startswith("Category:") and "\n\n" in answer:
        category_line, content = answer.split("\n\n", 1)
        st.caption(category_line)

        try:
            render_structured_answer(json.loads(content))
            return

        except json.JSONDecodeError:
            st.write(content)
            return

    try:
        render_structured_answer(json.loads(answer))
        return

    except json.JSONDecodeError:
        st.write(answer)


# Show clickable example questions below the input area.
# When the user picks one, we copy it into the text box and rerun the app.
def render_examples(page_name, examples):
    st.markdown(
        '<div class="example-title">☰ Example Questions</div>',
        unsafe_allow_html=True
    )

    selected_example = st.pills(
        "Example Questions",
        examples,
        selection_mode="single",
        label_visibility="collapsed",
        key=f"{page_name.lower()}_pills_{st.session_state['pills_key']}",
    )

    if selected_example:
        st.session_state["selected_question"] = selected_example
        st.session_state["input_key"] += 1
        st.session_state["pills_key"] += 1
        st.rerun()


# Handle one chat message from send to stored assistant reply.
# The answer includes the routed category so the user can see which agent
# answered.
def process_chat_question(user_question):
    st.session_state["chat_messages"].append({
        "role": "user",
        "content": user_question,
    })

    result = run_workflow(user_question)

    answer = f"Category: {result['category']}\n\n{result['answer']}"

    st.session_state["chat_messages"].append({
        "role": "assistant",
        "content": answer,
    })


# Render the main conversational chat page with message history.
# This page keeps messages in session_state so the conversation survives
# reruns.
def render_chat_page(page_data):
    st.markdown(
        f'<div class="section-title">{page_data["title"]}</div>',
        unsafe_allow_html=True
    )

    for message in st.session_state["chat_messages"]:
        with st.chat_message(message["role"]):
            render_answer(message["content"])

    question, send_clicked, clear_clicked = render_question_box(
        page_data["placeholder"])

    if clear_clicked:
        st.session_state["chat_messages"] = []
        reset_input()
        st.rerun()

    if send_clicked:
        is_valid, error_message = validate_question(question)

        if not is_valid:
            st.warning(error_message)
        else:
            process_chat_question(question.strip())
            reset_input()
            st.rerun()

    render_examples("chat", page_data["examples"])


# Render Portfolio, Market, and Goals pages with the same basic flow.
# Portfolio also stores parsed data so we can draw charts after the text
# answer.
def render_simple_page(page_name, page_data):
    answer_key = page_data["answer_key"]

    st.markdown(
        f'<div class="section-title">{page_data["title"]}</div>',
        unsafe_allow_html=True
    )

    question, send_clicked, clear_clicked = render_question_box(
        page_data["placeholder"])

    if clear_clicked:
        st.session_state[answer_key] = ""

        if page_name == "Portfolio":
            st.session_state["portfolio_data"] = {}
            st.session_state["portfolio_total"] = None

        reset_input()
        st.rerun()

    if send_clicked:
        is_valid, error_message = validate_question(question)

        if not is_valid:
            st.warning(error_message)
        else:
            clean_question = question.strip()

            result = run_workflow(clean_question)
            st.session_state[answer_key] = result["answer"]

            if page_name == "Portfolio":
                st.session_state["portfolio_data"] = extract_portfolio(
                    clean_question)
                st.session_state["portfolio_total"] = extract_total_amount(
                    clean_question)

            reset_input()
            st.rerun()

    if st.session_state[answer_key]:
        render_answer(st.session_state[answer_key])

    if page_name == "Portfolio":
        portfolio = st.session_state["portfolio_data"]
        total_amount = st.session_state["portfolio_total"]

        pie_chart = create_portfolio_pie_chart(portfolio)
        bar_chart = create_portfolio_bar_chart(portfolio, total_amount)

        if pie_chart:
            col1, col2, col3 = st.columns([1, 2, 1])

            with col2:
                st.pyplot(pie_chart, use_container_width=True)

        if bar_chart:
            col1, col2, col3 = st.columns([1, 2, 1])

            with col2:
                st.pyplot(bar_chart, use_container_width=False)

    render_examples(page_name, page_data["examples"])


# Load styling, session state, and the LangGraph app before drawing the UI.
# The workflow object is created once per rerun and reused by every page
# handler.
load_css("styles/main.css")
init_session_state()

finance_app = build_finance_workflow()

render_sidebar()
render_header()


# Choose which page body to render based on the sidebar selection.
# Chat uses message history, while the other pages show one stored answer
# at a time.
current_page = st.session_state["page"]
current_page_data = PAGES[current_page]

if current_page == "Chat":
    render_chat_page(current_page_data)
else:
    render_simple_page(current_page, current_page_data)
