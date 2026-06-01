from agents.goal_agent import (
    detect_goal_type,
    extract_age,
    extract_money_amount,
    extract_risk_level,
    extract_years,
)


# Make sure the goal agent can read dollar amounts like $20,000 from plain
# text.
# It should return None when the user did not mention any money value at all.

def test_extract_money_amount():

    assert extract_money_amount("I want to save $20,000") == 20000.0
    assert extract_money_amount("no money here") is None


# Check that phrases like "in 3 years" are converted into a number of years.
# This value is later used to estimate monthly savings over time.
def test_extract_years():

    assert extract_years("in 3 years") == 3
    assert extract_years("no timeline") is None


# Confirm the agent can read a retirement age from text such as "age 60".
# Age-based goals use this value even when no dollar target is provided.
def test_extract_age():

    assert extract_age("retire at age 60") == 60


# Verify that low, medium, and high risk phrases are detected correctly.
# If the user says nothing about risk, the agent should mark it as not
# specified.
def test_extract_risk_level():

    assert extract_risk_level("medium risk plan") == "medium"
    assert extract_risk_level("safe plan") == "not specified"


# Test that common goal phrases map to the right goal type labels.
# Examples include home buying, retirement, and other planning categories.
def test_detect_goal_type():

    assert detect_goal_type("buy a house in 5 years") == "home buying"
    assert detect_goal_type("retirement planning") == "retirement"


