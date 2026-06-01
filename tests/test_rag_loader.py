from rag.qna_rag import _should_skip_file, load_finance_documents

# Ignore Word lock files and placeholder files that should never enter the
# RAG pipeline.
# Real document names like Incometax.docx should still be accepted by the
# loader.

def test_skip_lock_files():

    assert _should_skip_file("~$retirementinfo.docx") is True
    assert _should_skip_file(".gitkeep") is True
    assert _should_skip_file("Incometax.docx") is False


# Load all finance Word docs from the data folder and confirm we have
# enough files.
# The test also checks that important categories like tax, stocks, and
# risk are present.

def test_load_finance_documents():
    docs = load_finance_documents()

    assert len(docs) >= 7

    categories = {doc.metadata["category"] for doc in docs}

    assert "tax" in categories
    assert "stocks" in categories
    assert "risk" in categories


# Confirm the tax document actually contains readable text and not an
# empty upload.
# This protects the tax agent from retrieving blank chunks during RAG
# answering.

def test_tax_document_has_content():
    docs = load_finance_documents()
    tax_docs = [doc for doc in docs if doc.metadata["category"] == "tax"]

    assert len(tax_docs) >= 1
    assert len(tax_docs[0].page_content.strip()) > 100
