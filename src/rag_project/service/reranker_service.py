
import logging
from typing import Any

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class RerankerService:

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base"
    ):
        logger.info("Loading CrossEncoder model: %s", model_name)

        try:
            self.model_name = model_name
            self.model = CrossEncoder(model_name)

            logger.info(
                "Reranker model loaded successfully: %s",
                model_name
            )

        except Exception:
            logger.exception("Failed to load reranker model.")
            raise

    def rerank_documents(
        self,
        query: str,
        document_chunk: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:

        try:
            if not isinstance(query, str) or not query.strip():
                raise ValueError("Query cannot be empty.")

            if not document_chunk:
                raise ValueError("No document chunks provided for reranking.")

            for index, doc in enumerate(document_chunk):
                if not isinstance(doc, dict):
                    raise ValueError(
                        f"Document at index {index} must be a dictionary."
                    )

                text = doc.get("text")

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"Document at index {index} has missing or empty text."
                    )

            logger.info(
                "Reranking %d document chunks.",
                len(document_chunk)
            )

            query_document_pairs = [
                (query, doc["text"])
                for doc in document_chunk
            ]

            scores = self.model.predict(query_document_pairs)

            if len(scores) != len(document_chunk):
                raise RuntimeError(
                    "Number of reranking scores does not match document count."
                )

            reranked_documents = []

            for doc, score in zip(document_chunk, scores):
                reranked_doc = doc.copy()
                reranked_doc["rerank_score"] = float(score)

                reranked_documents.append(reranked_doc)

            reranked_documents.sort(
                key=lambda doc: doc["rerank_score"],
                reverse=True
            )

            logger.info("Document reranking completed successfully.")

            return reranked_documents

        except Exception:
            logger.exception("Document reranking failed.")
            raise
