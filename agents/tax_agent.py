from agents.qna_agent import answer_general_question

# Tax questions now use the shared QnA RAG path with category filtering.
# This wrapper keeps old imports working while removing duplicate tax-only logic.


# Route tax questions through QnA with category="tax".
# The QnA agent handles retrieval, prompt injection, sources, and error handling.
def answer_tax_question(question):
    return answer_general_question(question, category="tax")
