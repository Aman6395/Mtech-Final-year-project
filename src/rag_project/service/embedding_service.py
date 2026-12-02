import logging
from typing import Any

from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        batch_size: int = 8
    ):
        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero.")

        self.model_name = model_name
        self.batch_size = batch_size

        logger.info("Loading embedding model: %s", model_name)

        try:
            self.model = SentenceTransformer(model_name)
            logger.info("Embedding model loaded successfully.")

        except Exception:
            logger.exception("Failed to load embedding model.")
            raise

    def embed_documents(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        try:
            if not chunks:
                raise ValueError("No chunks provided for embedding.")
            # print(type(chunks),chunks)
            texts = [text.get("text") for text in chunks]
            # print(texts)
            logger.info("Generating embeddings for %d chunks.", len(texts))

            embeddings = self.model.encode_document(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True
            )

            if len(embeddings) != len(chunks):
                raise RuntimeError(
                    "Number of embeddings does not match number of chunks."
                )

            enriched_chunks = []

            for chunk, embedding in zip(chunks, embeddings):
                enriched_chunk = chunk.copy()
                enriched_chunk["embedding"] = embedding.tolist()
                enriched_chunks.append(enriched_chunk)

            logger.info(
                "Successfully generated embeddings for %d chunks.",
                len(enriched_chunks)
            )

            return enriched_chunks

        except Exception:
            logger.exception("Document embedding failed.")
            raise

    def embed_query(self, query: str) -> list[float]:
        try:
            if not isinstance(query, str) or not query.strip():
                raise ValueError("Query cannot be empty.")

            logger.info("Generating query embedding.")

            embedding = self.model.encode_query(
                query,
                convert_to_numpy=True
            )

            logger.info("Query embedding generated successfully.")

            return embedding.tolist()

        except Exception:
            logger.exception("Query embedding failed.")
            raise
