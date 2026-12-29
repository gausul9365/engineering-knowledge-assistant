
from dataclasses import dataclass
from sentence_transformers import CrossEncoder
from app.rag.vector_store import SearchResult


DEFAULT_RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


@dataclass
class RerankedResult:
    result: SearchResult
    rerank_score: float


class Reranker:

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        model=None,
    ):
        self.model = model or CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_n: int = 5,
    ) -> list[RerankedResult]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_n <= 0:
            raise ValueError("top_n must be greater than zero.")

        if not results:
            return []

        pairs = [
            (query, result.content)
            for result in results
        ]

        scores = self.model.predict(pairs)

        reranked_results = [
            RerankedResult(
                result=result,
                rerank_score=float(score),
            )
            for result, score in zip(results, scores)
        ]

        reranked_results.sort(
            key=lambda item: item.rerank_score,
            reverse=True,
        )

        return reranked_results[:top_n]
