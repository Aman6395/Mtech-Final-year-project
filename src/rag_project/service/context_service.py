import logging
from typing import Any

logger = logging.getLogger(__name__)


class ContextService:

    def __init__(self):
        logger.info("ContextService initialized.")

    def build_context(
        self,
        document_chunks: list[dict[str, Any]],
        max_chunks: int = 5
    ) -> dict[str, Any]:

        if not document_chunks:
            raise ValueError("No document chunks provided.")

        if max_chunks <= 0:
            raise ValueError("max_chunks must be greater than zero.")

        selected_chunks = document_chunks[:max_chunks]

        context_parts = []
        sources = []

        for index, chunk in enumerate(selected_chunks, start=1):

            chunk_text = chunk.get("text")

            if not isinstance(chunk_text, str) or not chunk_text.strip():
                logger.warning("Skipping chunk with missing or empty text.")
                continue

            page_numbers = chunk.get("page_numbers", [])

            context_parts.append(
                f"[Source {index}]\n"
                f"Page Numbers: {page_numbers}\n"
                f"Content:\n{chunk_text}"
            )

            sources.append({
                "chunk_id": chunk.get("chunk_id"),
                "document_id": chunk.get("document_id"),
                "chunk_index": chunk.get("chunk_index"),
                "page_numbers": page_numbers,
                "rerank_score": chunk.get("rerank_score")
            })

        if not context_parts:
            raise ValueError("No valid document chunks available for context.")

        context = "\n\n".join(context_parts)

        logger.info(
            "Context assembled successfully using %d chunks.",
            len(context_parts)
        )

        return {
            "context": context,
            "sources": sources
        }