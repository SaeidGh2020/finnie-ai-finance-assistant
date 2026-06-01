from utils.input_validation import validate_question


# Empty or whitespace-only questions should be rejected before reaching the workflow.
# The app should show a friendly message asking the user to type something
# first.
def test_validate_question_rejects_empty():
    is_valid, message = validate_question("   ")

    assert is_valid is False
    assert message == "Please enter a question before sending."


# Very short questions should be blocked because they are usually accidental input.
# The error message should tell the user the minimum length requirement
# clearly.
def test_validate_question_rejects_too_short():
    is_valid, message = validate_question("hi")

    assert is_valid is False
    assert "too short" in message
    assert "3 characters" in message


# Questions longer than 1000 characters should be rejected to protect APIs and agents.
# This prevents oversized prompts from being sent through the LangGraph
# workflow.
def test_validate_question_rejects_too_long():
    is_valid, message = validate_question("a" * 1001)

    assert is_valid is False
    assert "too long" in message
    assert "1000 characters" in message
