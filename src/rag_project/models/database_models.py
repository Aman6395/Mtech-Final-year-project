import uuid

from sqlalchemy import (
    Integer,
    Text,
    Index,
)
from sqlalchemy.dialects.postgresql import UUID, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from pgvector.sqlalchemy import Vector


class Base(DeclarativeBase):
    pass


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        nullable=False,
        index=True
    )

    chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    text: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    raw_text: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    headings: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list
    )

    page_numbers: Mapped[list[int]] = mapped_column(
        JSONB,
        nullable=False,
        default=list
    )

    page_start: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    page_end: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    embedding: Mapped[list[float]] = mapped_column(
        Vector(1024),
        nullable=False
    )

    search_vector: Mapped[str | None] = mapped_column(
        TSVECTOR,
        nullable=True
    )

    __table_args__ = (
        Index(
            "ix_document_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index(
            "ix_document_chunks_search_vector",
            "search_vector",
            postgresql_using="gin",
        ),
    )