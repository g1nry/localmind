import pytest

pytest.importorskip('psycopg')
pytest.importorskip('psycopg_pool')

from rag_agent.core.config import Settings
from rag_agent.domain.schemas import VectorRecord
from rag_agent.storage.postgres_store import PostgresVectorStore


def test_invalid_vectors_and_model_mismatch_fail_without_connecting():
    settings = Settings(embedding_dimensions=2)
    store = PostgresVectorStore('postgresql://localhost:1/test', settings)
    try:
        for vector in [[], [1.0], [0.0, 0.0], [float('nan'), 1.0], [True, 1.0], [1e-300, 0.0], [1e300, 0.0]]:
            with pytest.raises(ValueError):
                store._vector(vector)
        record = VectorRecord(chunk_id='doc:0', text='a', embedding=[1.0, 0.0],
                              metadata={'document_id': 'doc', 'embedding_model': 'other', 'embedding_revision': 'v1'})
        with pytest.raises(ValueError, match='Модель'):
            store.replace_document('doc', [record])
    finally:
        store.close()
    assert store._pool.closed
