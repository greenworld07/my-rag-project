import pytest
from unittest.mock import MagicMock, patch
from src.document_loader import split_documents
from src.rag_pipeline import ask_question

# Test 1: Document splitting works correctly
def test_split_documents():
    mock_doc = MagicMock()
    mock_doc.page_content = "This is a test document. " * 1000
    mock_doc.metadata = {}
    
    chunks = split_documents([mock_doc])
    assert len(chunks) > 0, "Should create at least one chunk"
    print("✅ Document splitting works")

# Test 2: RAG pipeline returns a string answer
@patch("src.rag_pipeline.anthropic.Anthropic")
@patch("src.rag_pipeline.search_documents")
def test_ask_question(mock_search, mock_anthropic):
    # Fake the search results
    mock_search.return_value = ["Paris is the capital of France."]
    
    # Fake Claude's response
    mock_message = MagicMock()
    mock_message.content[0].text = "Paris is the capital of France."
    mock_anthropic.return_value.messages.create.return_value = mock_message
    
    answer = ask_question(MagicMock(), "What is the capital of France?")
    assert isinstance(answer, str), "Answer should be a string"
    assert len(answer) > 0, "Answer should not be empty"
    print("✅ RAG pipeline works")
