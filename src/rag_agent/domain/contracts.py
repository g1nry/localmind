from typing import Protocol

from rag_agent.domain.schemas import VectorRecord, DocumentState


class EmbeddingProvider(Protocol):
    async def embed(self, text: str) -> list[float]: ...


class VectorStore(Protocol):
    def has_records(self, source_id: str | None = None) -> bool: ...

    def search(self, embedding: list[float], top_k: int, min_score: float,
               source_id: str | None = None) -> list[tuple[float, VectorRecord]]: ...

    def get(self, chunk_id: str, source_id: str | None = None) -> VectorRecord | None: ...

    def source_documents(self, source_id: str) -> dict[str, DocumentState]: ...

    def replace_document(self, filename: str, records: list[VectorRecord]) -> None: ...
