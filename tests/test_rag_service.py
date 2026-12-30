from unittest.mock import MagicMock

from app.integration.rag_service import RAGService


def test_rag_service_ask():
    rag = RAGService.__new__(RAGService)

    rag.retriever = MagicMock()
    rag.reranker = MagicMock()
    rag.context_builder = MagicMock()
    rag.answer_generator = MagicMock()

    rag.retriever.config.top_k = 5

    rag.retriever.retrieve.return_value = ["retrieved"]
    rag.reranker.rerank.return_value = ["reranked"]
    rag.context_builder.build.return_value = "built_context"
    rag.answer_generator.generate.return_value = "final_answer"

    result = rag.ask("What is RAG?")

    assert result == "final_answer"

    rag.retriever.retrieve.assert_called_once_with(
        "What is RAG?"
    )

    rag.reranker.rerank.assert_called_once_with(
        query="What is RAG?",
        results=["retrieved"],
        top_n=5,
    )

    rag.context_builder.build.assert_called_once_with(
        ["reranked"]
    )

    rag.answer_generator.generate.assert_called_once_with(
        query="What is RAG?",
        built_context="built_context",
    )