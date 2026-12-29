
from dataclasses import dataclass
from typing import Any

from app.rag.reranker import RerankedResult


@dataclass
class ContextSource:
    source_id: str
    source: str
    page: Any
    chunk_index: Any
    chunk_id: str | None
    content: str
    similarity: float
    rerank_score: float


@dataclass
class BuiltContext:
    context_text: str
    sources: list[ContextSource]
    char_count: int
    skipped_duplicates: int
    skipped_for_budget: int


class ContextBuilder:
    def __init__(self, max_chars: int = 6000):
        if not isinstance(max_chars, int) or isinstance(max_chars, bool):
            raise TypeError("max_chars must be an integer.")

        if max_chars <= 0:
            raise ValueError("max_chars must be greater than zero.")

        self.max_chars = max_chars

    @staticmethod
    def _normalize_for_comparison(content: str) -> str:
        """Normalize whitespace for exact-content deduplication."""
        return " ".join(content.split())

    @staticmethod
    def _format_source(source: ContextSource) -> str:
        return (
            f"[{source.source_id}]\n"
            f"Source: {source.source}\n"
            f"Page: {source.page if source.page is not None else 'N/A'}\n"
            f"Content:\n{source.content}"
        )

    def build(self, results: list[RerankedResult]) -> BuiltContext:
        blocks = []
        sources = []
        seen_content = set()

        skipped_duplicates = 0
        skipped_for_budget = 0

        for item in results:
            result = item.result
            content = result.content.strip()

            if not content:
                continue

            normalized_content = self._normalize_for_comparison(content)

            # Avoid adding identical content more than once.
            if normalized_content in seen_content:
                skipped_duplicates += 1
                continue

            metadata = result.metadata or {}

            source = ContextSource(
                source_id=f"S{len(sources) + 1}",
                source=str(metadata.get("source", "Unknown source")),
                page=metadata.get("page"),
                chunk_index=metadata.get("chunk_index"),
                chunk_id=metadata.get("chunk_id"),
                content=content,
                similarity=float(result.similarity),
                rerank_score=float(item.rerank_score),
            )

            block = self._format_source(source)

            candidate_context = "\n\n".join(blocks + [block])

            # Never silently truncate a chunk.
            if len(candidate_context) > self.max_chars:
                skipped_for_budget += 1
                continue

            blocks.append(block)
            sources.append(source)
            seen_content.add(normalized_content)

        context_text = "\n\n".join(blocks)

        return BuiltContext(
            context_text=context_text,
            sources=sources,
            char_count=len(context_text),
            skipped_duplicates=skipped_duplicates,
            skipped_for_budget=skipped_for_budget,
        )
