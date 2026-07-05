from unittest.mock import MagicMock, patch

import pytest


def test_ingest_returns_chunk_count():
    mock_vectorstore = MagicMock()
    mock_vectorstore.get.return_value = {"ids": []}

    with patch("src.rag.ingest._get_vectorstore", return_value=mock_vectorstore):
        from src.rag.ingest import ingest_document
        count = ingest_document("doc-001", "hello world " * 200)
        assert isinstance(count, int)
        assert count >= 1


def test_answer_question_structure():
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = {
        "result": "The answer is 42.",
        "source_documents": [
            MagicMock(page_content="chunk one"),
            MagicMock(page_content="chunk two"),
        ],
    }

    with patch("src.rag.chain.ChatMistralAI"), \
         patch("src.rag.chain.get_retriever"), \
         patch("src.rag.chain.RetrievalQA.from_chain_type", return_value=mock_chain):
        from src.rag.chain import answer_question
        result = answer_question("What is the answer?", "doc-001")
        assert "answer" in result
        assert "source_chunks" in result
        assert isinstance(result["source_chunks"], list)


def test_get_retriever_applies_doc_filter():
    mock_vectorstore = MagicMock()

    with patch("src.rag.retrieval.PersistentClient"), \
         patch("src.rag.retrieval.MistralAIEmbeddings"), \
         patch("src.rag.retrieval.Chroma", return_value=mock_vectorstore):
        from src.rag.retrieval import get_retriever
        get_retriever("doc-001", k=4)
        mock_vectorstore.as_retriever.assert_called_once_with(
            search_type="similarity",
            search_kwargs={"k": 4, "filter": {"doc_id": "doc-001"}},
        )
