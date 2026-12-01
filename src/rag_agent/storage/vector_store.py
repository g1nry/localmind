import json
import os
from pathlib import Path

from pydantic import ValidationError

from rag_agent.domain.schemas import VectorRecord, DocumentState
from rag_agent.rag.retriever import cosine_similarity
from rag_agent.storage.errors import IndexLoadError, IndexWriteError


class JsonVectorStore:
    def __init__(self, index_path: Path) -> None:
        self._index_path = index_path

    def load(self) -> list[VectorRecord]:
        try:
            if not self._index_path.exists():
                return []

            raw_data = json.loads(self._index_path.read_text(encoding="utf-8"))
            if not isinstance(raw_data, list):
                raise IndexLoadError("Vector index has an unexpected JSON structure.")

            return [VectorRecord.model_validate(item) for item in raw_data]
        except IndexLoadError:
            raise
        except json.JSONDecodeError as exc:
            raise IndexLoadError("Vector index contains invalid JSON.") from exc
        except ValidationError as exc:
            raise IndexLoadError("Vector index contains records in an invalid format.") from exc
        except OSError as exc:
            raise IndexLoadError("Vector index could not be read from disk.") from exc

    def _records(self, source_id: str | None = None) -> list[VectorRecord]:
        return [record for record in self.load()
                if source_id is None or record.metadata.get('source_id') == source_id]

    def has_records(self, source_id: str | None = None) -> bool:
        return bool(self._records(source_id))

    def get(self, chunk_id: str, source_id: str | None = None) -> VectorRecord | None:
        return next((record for record in self._records(source_id) if record.chunk_id == chunk_id), None)

    def search(self, embedding: list[float], top_k: int, min_score: float,
               source_id: str | None = None) -> list[tuple[float, VectorRecord]]:
        scored = [(cosine_similarity(embedding, record.embedding), record)
                  for record in self._records(source_id)]
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [(score, record) for score, record in scored[:top_k] if score >= min_score]

    def source_documents(self, source_id: str) -> dict[str, DocumentState]:
        grouped: dict[str, list[VectorRecord]] = {}
        for record in self._records(source_id):
            grouped.setdefault(record.metadata['document_id'], []).append(record)
        return {key: DocumentState(
            fingerprint=records[0].metadata.get('fingerprint')
            if all(item.metadata.get('fingerprint') == records[0].metadata.get('fingerprint') for item in records)
            else None, chunks=len(records)
        ) for key, records in grouped.items()}

    def add_many(self, records: list[VectorRecord]) -> None:
        existing = self.load()
        existing.extend(records)
        self._write(existing)

    def replace_document(self, filename: str, records: list[VectorRecord]) -> None:
        existing = self.load()
        filtered = [
            record
            for record in existing
            if record.metadata.get("document_id", record.metadata.get("filename")) != filename
        ]
        filtered.extend(records)
        self._write(filtered)

    def _write(self, records: list[VectorRecord]) -> None:
        payload = [record.model_dump(mode="json") for record in records]
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        temp_path = self._index_path.with_suffix(f"{self._index_path.suffix}.tmp")

        try:
            self._index_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path.write_text(serialized, encoding="utf-8")
            os.replace(temp_path, self._index_path)
        except OSError as exc:
            raise IndexWriteError("Vector index could not be written atomically.") from exc
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
