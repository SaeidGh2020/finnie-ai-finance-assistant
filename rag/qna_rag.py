import os
import re
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import Docx2txtLoader
from langchain_core.documents import Document
from utils.retrieval_cache import get_cached_retrieval, save_retrieval_to_cache

# This module loads finance documents, chunks them, and connects to Pinecone for RAG.
# Agents call get_retriever() at answer time, while ingest_documents() is
# for one-time uploads.

load_dotenv()

DATA_FOLDER = "data/finance_docs"

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "ai-finance-assistant")


# Skip temporary Word lock files and placeholder files that are not real documents.
# This prevents broken uploads when Word creates files like
# ~$retirementinfo.docx.
def _should_skip_file(filename):
    if filename.startswith("~$") or filename == ".gitkeep":
        return True
    return False


# Walk through data/finance_docs and load every supported .txt or .docx file.
# Each document gets metadata for source name, file path, and folder category.
def load_finance_documents():
    documents = []

    for root, dirs, files in os.walk(DATA_FOLDER):
        for filename in files:
            if _should_skip_file(filename):
                continue

            file_path = os.path.join(root, filename)
            lower_name = filename.lower()

            if lower_name.endswith(".txt"):
                loader = TextLoader(file_path, encoding="utf-8")
                loaded_docs = loader.load()

            elif lower_name.endswith(".docx"):
                loader = Docx2txtLoader(file_path)
                loaded_docs = loader.load()

            else:
                continue

            for doc in loaded_docs:
                doc.metadata["source"] = filename
                doc.metadata["file_path"] = file_path
                doc.metadata["category"] = os.path.basename(
                    root).strip().lower()

            documents.extend(loaded_docs)

    return documents


# Split documents into smaller chunks for better retrieval in Pinecone.
# When numbered sections are found, we chunk by section first and then
# apply recursive splitting.
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    final_chunks = []

    section_pattern = re.compile(
        r"(?m)^\s*(?P<section>\d+(?:\.\d+)*\.?)\s+(?P<title>[^\n]{3,120})\s*$"
    )

    for doc in documents:
        text = doc.page_content
        source = doc.metadata.get("source", "unknown")

        matches = list(section_pattern.finditer(text))

        if not matches:
            chunks = splitter.split_documents([doc])
            final_chunks.extend(chunks)
            continue

        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

            section_text = text[start:end].strip()
            section_number = match.group("section").strip()
            section_title = match.group("title").strip()

            section_doc = Document(
                page_content=section_text,
                metadata={
                    **doc.metadata,
                    "source": source,
                    "section_number": section_number,
                    "section_title": section_title,
                    "chunking_strategy": "section_aware_recursive"
                }
            )

            chunks = splitter.split_documents([section_doc])

            for j, chunk in enumerate(chunks):
                chunk.metadata["chunk_id"] = j
                final_chunks.append(chunk)

    return final_chunks


# Create the Pinecone index if this project has not created it yet.
# We use OpenAI embedding size 1536 and cosine similarity for document search.
def create_pinecone_index_if_needed():
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    existing_indexes = [index["name"] for index in pc.list_indexes()]

    if PINECONE_INDEX_NAME not in existing_indexes:
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )


# Load local documents, embed them, and upload all chunks to Pinecone.
# Run this manually when documents change; normal app usage should not
# call it every time.
def ingest_documents():
    create_pinecone_index_if_needed()

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    documents = load_finance_documents()
    chunks = split_documents(documents)

    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME
    )

    print(f"Uploaded {len(chunks)} chunks to Pinecone.")


# Connect to the existing Pinecone index without uploading documents again.
# This is the safe function agents should use during normal question answering.
def get_vector_store():
    create_pinecone_index_if_needed()

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vector_store = PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings
    )

    return vector_store


# Build a Pinecone-compatible metadata filter for optional category scoping.
# Serverless Pinecone indexes expect explicit operators like $eq on
# metadata fields.
def build_metadata_filter(category=None):
    if not category:
        return None

    normalized_category = str(category).strip().lower()
    if not normalized_category:
        return None

    return {"category": {"$eq": normalized_category}}


# Small wrapper that adds in-memory caching around a LangChain retriever.
# It only intercepts invoke(), and any other attribute still comes from the base retriever.
class CachedRetriever:
    def __init__(self, retriever, category=None, k=5):
        self.retriever = retriever
        self.category = category
        self.k = k

    def invoke(self, query):
        cached_docs, cache_status = get_cached_retrieval(
            query,
            category=self.category,
            k=self.k,
        )

        if cached_docs is not None:
            return cached_docs

        docs = self.retriever.invoke(query)
        save_retrieval_to_cache(
            query,
            docs,
            category=self.category,
            k=self.k,
        )

        return docs

    def __getattr__(self, name):
        return getattr(self.retriever, name)


# Return a retriever that can optionally filter by document category like tax or stocks.
# QnA uses all categories, while the tax agent passes category="tax" for
# tighter results.
def get_retriever(category=None, k=5):
    vector_store = get_vector_store()

    search_kwargs = {"k": k}

    metadata_filter = build_metadata_filter(category)
    if metadata_filter:
        search_kwargs["filter"] = metadata_filter

    retriever = vector_store.as_retriever(
        search_kwargs=search_kwargs
    )

    return CachedRetriever(retriever, category=category, k=k)


# Allow running this file directly to upload or refresh documents in Pinecone.
# Example command: python rag/qna_rag.py
if __name__ == "__main__":
    ingest_documents()
