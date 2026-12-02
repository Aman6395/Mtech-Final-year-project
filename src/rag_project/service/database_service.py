
import logging
import os

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine
from sqlalchemy.orm import Session

from rag_project.models.database_models import DocumentChunk

logger = logging.getLogger(__name__)


class DatabaseService:

    def __init__(self):
        self.engine: Engine | None = None

    def connect(self) -> None:
        try:
            required_variables = [
                "POSTGRES_HOST",
                "POSTGRES_PORT",
                "POSTGRES_DB",
                "POSTGRES_USER",
                "POSTGRES_PASSWORD",
            ]

            missing = [
                variable
                for variable in required_variables
                if not os.getenv(variable)
            ]

            if missing:
                raise ValueError(
                    f"Missing database environment variables: {missing}"
                )

            database_url = URL.create(
                drivername="postgresql+psycopg",
                username=os.getenv("POSTGRES_USER"),
                password=os.getenv("POSTGRES_PASSWORD"),
                host=os.getenv("POSTGRES_HOST"),
                port=int(os.getenv("POSTGRES_PORT")),
                database=os.getenv("POSTGRES_DB"),
            )

            self.engine = create_engine(
                database_url,
                pool_size=5,
                max_overflow=10,
                pool_timeout=30,
                pool_pre_ping=True,
                echo=False,
            )

            self.test_connection()

            logger.info("PostgreSQL connection established.")

        except Exception:
            logger.exception("Database connection failed.")
            raise

    def test_connection(self) -> None:
        if self.engine is None:
            raise RuntimeError("Database engine is not initialized.")

        with self.engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        logger.info("Database connectivity verified.")

    def close(self) -> None:
        if self.engine is not None:
            self.engine.dispose()
            self.engine = None
            logger.info("Database connections closed.")
    
    def save_chunks(
        self,
        document_id: str,
        chunks: list[dict]
        ) -> int:

        if self.engine is None:
            raise RuntimeError("Database is not connected.")
        
        if not chunks:
            raise ValueError("No chunks provided for database insertion.")

        try:
            with Session(self.engine) as session:
                with session.begin():

                    records = [
                        DocumentChunk(
                            document_id=document_id,
                            chunk_index=chunk["chunk_index"],
                            text=chunk["text"],
                            raw_text=chunk.get("raw_text"),
                            headings=chunk.get("headings", []),
                            page_numbers=chunk.get("page_numbers", []),
                            page_start=chunk.get("page_start"),
                            page_end=chunk.get("page_end"),
                            embedding=chunk["embedding"],
                        )
                        for chunk in chunks
                    ]

                    session.add_all(records)

            logger.info("Successfully saved %d chunks.", len(records))

            return len(records)

        except Exception:
            logger.exception("Failed to save document chunks.")
            raise
