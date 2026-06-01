# Shared input validation rules for user questions in the Streamlit app.
# Keeping this logic outside app.py makes it easy to test without loading
# the UI.

MIN_QUESTION_LENGTH = 3
MAX_QUESTION_LENGTH = 1000


# Check whether the user's question is valid before sending it to the workflow.
# Returns a boolean and a friendly message the UI can show when validation
# fails.
def validate_question(question):
    cleaned = question.strip()

    if not cleaned:
        return False, "Please enter a question before sending."

    if len(cleaned) < MIN_QUESTION_LENGTH:
        return False, (
            f"Your question is too short. Please enter at least "
            f"{MIN_QUESTION_LENGTH} characters."
        )

    if len(cleaned) > MAX_QUESTION_LENGTH:
        return False, (
            f"Your question is too long. Please keep it under "
            f"{MAX_QUESTION_LENGTH} characters."
        )

    return True, ""
