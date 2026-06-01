import logging
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag.qna_rag import get_retriever
from utils.structured_output import format_structured_output

# This agent answers general finance questions using RAG over Pinecone documents.
# It retrieves relevant chunks first, then asks GPT to explain them in
# simple English.

load_dotenv()

logger = logging.getLogger(__name__)


# This function formats retrieved documents into one clean text block.
# The LLM needs plain context text, not raw LangChain document objects.
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# This function extracts source file names from retrieved documents.
# This helps us show where the answer came from.
def format_sources(docs):
    sources = []

    for doc in docs:
        source_path = doc.metadata.get("source", "Unknown source")
        source_name = os.path.basename(source_path)

        if source_name not in sources:
            sources.append(source_name)

    return ", ".join(sources)


# Choose prompt instructions based on the retrieval category.
# Tax questions need stronger wording around legal/professional advice.
def get_prompt_instructions(category=None):
    if category == "tax":
        return """
        You are a simple tax education assistant.

        Use the tax document context below first.
        Keep the answer simple and beginner-friendly.
        Do not give legal or professional tax advice.
        """

    return """
    You are a helpful finance education assistant.

    Use the context below to answer the user's question.
    Keep the answer simple and beginner-friendly.
    Do not give personal financial advice.
    """


# Pick the structured output agent name from the active retrieval category.
# This keeps tax answers labeled as tax even though QnA handles the shared RAG logic.
def get_agent_name(category=None):
    if category == "tax":
        return "tax"

    return "general"


# Pick the disclaimer that matches the answer category.
# General finance and tax education have different professional boundaries.
def get_disclaimer(category=None):
    if category == "tax":
        return "Educational only, not legal or professional tax advice."

    return "Educational only, not personal financial advice."


# This function answers finance questions using LangChain RAG.
# It can optionally scope retrieval to a category such as tax to reuse one RAG path.
def answer_general_question(question, category=None):
    try:
        # Create retriever from Pinecone
        retriever = get_retriever(category=category)

        # Retrieve relevant documents from the vector database
        try:
            docs = retriever.invoke(question)
        except Exception:
            logger.exception(
                "QnA retrieval failed | category=%s | question=%s",
                category or "general",
                question,
            )
            raise

        # Convert retrieved documents into clean context text
        context = format_docs(docs)

        # Extract source names from retrieved documents
        sources = format_sources(docs)

        # Create OpenAI chat model
        llm = ChatOpenAI(
            model="gpt-4o-mini",
            api_key=os.getenv("OPENAI_API_KEY")
        )

        # Create a clear prompt template for the finance assistant
        prompt = ChatPromptTemplate.from_template(
            """
            {instructions}

            Context:
            {context}

            Question:
            {question}
            """
        )

        # Build a simple chain:
        # 1. Put context and question into prompt
        # 2. Send prompt to LLM
        # 3. Convert output to plain text
        chain = prompt | llm | StrOutputParser()

        # Run the chain with retrieved context and user question
        answer = chain.invoke({
            "instructions": get_prompt_instructions(category),
            "context": context,
            "question": question
        })

        # Return a consistent structured response for the UI
        return format_structured_output({
            "agent": get_agent_name(category),
            "answer": answer,
            "sources": sources.split(", ") if sources else [],
            "disclaimer": get_disclaimer(category),
        })

    except Exception:
        logger.exception(
            "QnA agent failed while answering a question | category=%s",
            category or "general",
        )

        if category == "tax":
            return (
                "Tax service is not available right now. "
                "Please try again in a moment."
            )

        return "QnA service is not available right now. Please try again in a moment."
