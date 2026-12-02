import logging

from sqlalchemy.orm import Session

from rag_project.service.database_service import DatabaseService
from rag_project.service.embedding_service import EmbeddingService
from rag_project.models.database_models import DocumentChunk
from rag_project.service.reranker_service import RerankerService
from sqlalchemy import func

logger = logging.getLogger(__name__)


class RetrievalService:

    def __init__(
        self,
        database_service: DatabaseService,
        embedding_service: EmbeddingService,
        reranker_service: RerankerService
    ):
        self.database_service = database_service
        self.embedding_service = embedding_service
        self.reranker_service= reranker_service

        if self.database_service.engine is None:
            raise RuntimeError("Database is not connected.")
        
    
    def semantic_search(
    self,
    query: str,
    top_k: int = 5,
    document_id: str | None = None
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = self.embedding_service.embed_query(query)

        with Session(self.database_service.engine) as session:

            distance = DocumentChunk.embedding.cosine_distance(query_embedding)

            search_query = session.query(
                DocumentChunk,
                distance.label("distance")
            )

            if document_id:
                search_query = search_query.filter(
                    DocumentChunk.document_id == document_id
                )

            results = (
                search_query
                .order_by(distance)
                .limit(top_k)
                .all()
            )

            return [
                {
                    "chunk_id": str(chunk.id),
                    "document_id": str(chunk.document_id),
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "page_numbers": chunk.page_numbers,
                    "distance": float(distance_score),
                    "similarity": 1 - float(distance_score)
                }
                for chunk, distance_score in results
            ]
        
    def keyword_search(
    self,
    query: str,
    top_k: int = 5,
    document_id: str | None = None
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        with Session(self.database_service.engine) as session:

            ts_query = func.plainto_tsquery("english", query)

            rank = func.ts_rank(
                DocumentChunk.search_vector,
                ts_query
            )

            search_query = session.query(
                DocumentChunk,
                rank.label("rank")
            ).filter(
                DocumentChunk.search_vector.op("@@")(ts_query)
            )

            if document_id:
                search_query = search_query.filter(
                    DocumentChunk.document_id == document_id
                )

            results = (
                search_query
                .order_by(rank.desc())
                .limit(top_k)
                .all()
            )

            return [
                {
                    "chunk_id": str(chunk.id),
                    "document_id": str(chunk.document_id),
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "page_numbers": chunk.page_numbers,
                    "rank": float(score)
                }
                for chunk, score in results
            ]
        
    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | None = None,
        rrf_k: int = 60
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0 or rrf_k <= 0:
            raise ValueError("top_k and rrf_k must be greater than zero.")

        semantic_results = self.semantic_search(
            query=query,
            top_k=top_k,
            document_id=document_id
        )

        keyword_results = self.keyword_search(
            query=query,
            top_k=top_k,
            document_id=document_id
        )

        combined_results = {}

        # Process semantic search rankings
        for rank, result in enumerate(semantic_results, start=1):

            chunk_id = result["chunk_id"]

            combined_results[chunk_id] = {
                **result,
                "semantic_rank": rank,
                "keyword_rank": None,
                "rrf_score": 1 / (rrf_k + rank)
            }

        # Process keyword search rankings
        for rank, result in enumerate(keyword_results, start=1):

            chunk_id = result["chunk_id"]

            if chunk_id in combined_results:

                combined_results[chunk_id]["keyword_rank"] = rank

                combined_results[chunk_id]["rrf_score"] += (
                    1 / (rrf_k + rank)
                )

            else:

                combined_results[chunk_id] = {
                    **result,
                    "semantic_rank": None,
                    "keyword_rank": rank,
                    "rrf_score": 1 / (rrf_k + rank)
                }

        ranked_results = sorted(
            combined_results.values(),
            key=lambda result: result["rrf_score"],
            reverse=True
        )

        reranked_results = self.reranker_service.rerank_documents(
            query=query,
            document_chunk=ranked_results
        )

        return reranked_results[:top_k]