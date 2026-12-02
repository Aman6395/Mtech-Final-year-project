
import logging

from rag_project.service.retrieval_service import RetrievalService
from rag_project.service.context_service import ContextService
from rag_project.service.llm_service import LLMService

logger = logging.getLogger(__name__)


class RAGService:

    def __init__(
        self,
        retrieval_service: RetrievalService,
        context_service: ContextService,
        llm_service: LLMService
    ):
        self.retrieval_service = retrieval_service
        self.context_service = context_service
        self.llm_service = llm_service

        logger.info("RAGService initialized successfully.")

    async def ask(
        self,
        query: str,
        top_k: int = 5,
        temperature: float = 0.2,
        max_tokens: int = 1024
    ) -> dict:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        logger.info("Processing RAG query: %s", query)

        # Step 1: Retrieve and rerank relevant document chunks
        retrieved_chunks = self.retrieval_service.hybrid_search(
            query=query,
            top_k=top_k
        )

        if not retrieved_chunks:
            logger.warning("No relevant documents found.")

            return {
                "answer": "I could not find relevant information in the provided documents.",
                "sources": []
            }

        # Step 2: Assemble context and source metadata
        context_result = self.context_service.build_context(
            document_chunks=retrieved_chunks,
            max_chunks=top_k
        )

        context = context_result["context"]
        sources = context_result["sources"]

        if not context or not context.strip():
            logger.warning("Context assembly returned empty context.")

            return {
                "answer": "I could not find relevant information in the provided documents.",
                "sources": []
            }

        # Step 3: Build the RAG prompt
        prompt = f"""
            You are a helpful AI assistant. Answer the user's question using
            only the information provided in the context below.

            Instructions:
            1. Use only the supplied context to answer.
            2. Do not invent facts or information.
            3. If the answer is not available in the context, clearly say so.
            4. Keep the answer clear and relevant.
            5. Refer to the source numbers when appropriate.

            Context:
            {context}

            User Question:
            {query}

            Answer:
            """

        # Step 4: Generate answer using the LLM
        answer = await self.llm_service.generate(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )

        logger.info("RAG query processed successfully.")

        # Step 5: Return answer and source metadata
        return {
            "answer": answer,
            "sources": sources
        }
