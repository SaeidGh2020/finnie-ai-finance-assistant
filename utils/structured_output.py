import json

# Shared formatter for agent responses that need a consistent shape.
# Returning formatted JSON keeps the Streamlit UI simple while making outputs easier to read and test.


# Convert a Python dictionary into a clean JSON string for the UI.
# Agents can build their own fields, but the final display format stays consistent.
def format_structured_output(data):
    return json.dumps(data, indent=2)
