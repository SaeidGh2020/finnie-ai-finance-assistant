import re
from utils.structured_output import format_structured_output

# This agent helps users think about financial goals like saving, retirement, or investing.
# It reads numbers and keywords from the question and builds a simple
# educational response.


# Pull a dollar amount out of the user's text, such as $20,000 or $500.
# If no money value is found, we return None and handle that later in the
# main answer.
def extract_money_amount(question):
    match = re.search(r"\$([\d,]+)", question)

    if match:
        return float(match.group(1).replace(",", ""))

    return None


# Find how many years the user mentioned, like "in 3 years" or "5 years".
# This helps us estimate monthly savings over a time period.
def extract_years(question):
    match = re.search(r"(\d+)\s+year", question.lower())

    if match:
        return int(match.group(1))

    return None


# Look for a target age in the question, such as "retire at age 60".
# Retirement-style goals can use this even when no dollar amount is given.
def extract_age(question):
    match = re.search(r"age\s+(\d+)", question.lower())

    if match:
        return int(match.group(1))

    return None


# Guess the user's risk comfort level from words like low, medium, or high risk.
# If the user does not mention risk, we mark it as not specified.
def extract_risk_level(question):
    question = question.lower()

    if "low risk" in question:
        return "low"

    if "medium risk" in question or "moderate risk" in question:
        return "medium"

    if "high risk" in question:
        return "high"

    return "not specified"


# Figure out what kind of goal the user is talking about using simple keywords.
# Examples include home buying, retirement, education, or monthly investing.
def detect_goal_type(question):
    question = question.lower()

    if "house" in question or "home" in question:
        return "home buying"

    if "retire" in question or "retirement" in question:
        return "retirement"

    if "education" in question or "child" in question:
        return "education"

    if "per month" in question or "monthly" in question:
        return "monthly investment"

    if "save" in question:
        return "saving"

    return "general planning"


# Build the final goal planning answer as a structured JSON-style response.
# The same fields appear each time so the UI and tests can read the output consistently.
def answer_goal_question(question):
    amount = extract_money_amount(question)
    years = extract_years(question)
    age = extract_age(question)
    risk_level = extract_risk_level(question)
    goal_type = detect_goal_type(question)

    inputs = {
        "amount": amount,
        "years": years,
        "target_age": age,
    }

    # Case 1: target amount and years are available
    if amount and years and "per month" not in question.lower():
        monthly_saving = amount / (years * 12)
        recommendation = (
            f"You may need to save about ${monthly_saving:,.2f} per month "
            f"to reach ${amount:,.2f} in {years} years. A practical way to "
            "approach this is to set up an automatic monthly transfer, review "
            "your progress every few months, and keep the money in accounts or "
            "investments that match your time horizon and risk comfort. If this "
            "monthly amount feels too high, you can adjust the goal amount, extend "
            "the timeline, or look for extra savings in your budget."
        )

    # Case 2: monthly investment is available
    elif amount and "per month" in question.lower():
        yearly_amount = amount * 12
        recommendation = (
            f"If you invest ${amount:,.2f} per month, that is "
            f"${yearly_amount:,.2f} per year. Before investing, it is usually "
            "helpful to keep an emergency fund for unexpected expenses. After "
            "that, a long-term plan may include a diversified mix of broad ETFs, "
            "bonds, and cash savings depending on your age, timeline, and risk "
            "level. You can also review the plan once or twice a year and rebalance "
            "if one part of the portfolio grows too large."
        )

    # Case 3: user gives years but no amount
    elif years:
        recommendation = (
            "Since no target amount was given, first estimate the total cost "
            "of this goal. Then divide that amount by the number of months available "
            "to get a rough monthly savings target. After you know the monthly "
            "target, compare it with your current budget and decide whether the "
            "goal is realistic. If the monthly amount is too high, you may need "
            "to lower the target, increase income, reduce expenses, or extend the timeline."
        )

    # Case 4: retirement age only
    elif age:
        recommendation = (
            "For retirement, estimate your current age, monthly expenses, and "
            "desired retirement lifestyle. Then estimate how many years you have "
            "until retirement and how much income you may need after stopping work. "
            "A useful next step is to compare your expected savings, retirement "
            "accounts, and possible income sources. This can help you create a "
            "monthly savings target and adjust it over time as your income or expenses change."
        )

    # Case 5: general goal
    else:
        recommendation = (
            "Start by defining your target amount, time period, and risk level. "
            "Then create a monthly saving or investing plan that fits your budget. "
            "It can help to separate short-term goals, like emergency savings, from "
            "long-term goals, like retirement or education. Review the plan regularly "
            "and make small adjustments when your income, expenses, or timeline changes."
        )

    if risk_level == "low":
        risk_suggestion = "Low risk may focus on savings accounts, CDs, and conservative bond funds."
    elif risk_level == "medium":
        risk_suggestion = "Medium risk may use a mix of ETFs, bonds, and cash savings."
    elif risk_level == "high":
        risk_suggestion = "High risk may include more stock exposure, but it can have larger ups and downs."
    else:
        risk_suggestion = "Since risk level is not specified, a balanced approach may be safer."

    return format_structured_output({
        "agent": "goal",
        "goal_type": goal_type,
        "risk": risk_level,
        "inputs": inputs,
        "recommendation": recommendation,
        "risk_suggestion": risk_suggestion,
        "disclaimer": "This is for educational purposes only, not financial advice.",
    })
