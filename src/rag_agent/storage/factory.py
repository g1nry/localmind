from contextlib import contextmanager
import os

from rag_agent.core.config import Settings
from rag_agent.storage.errors import IndexLoadError
from rag_agent.storage.vector_store import JsonVectorStore


@contextmanager
def open_store(settings: Settings):
    if settings.storage_backend == 'json':
        yield JsonVectorStore(settings.index_path)
        return
    dsn = os.getenv(settings.database_url_env)
    if not dsn:
        raise IndexLoadError(f'Задайте строку подключения в переменной {settings.database_url_env}.')
    try:
        from rag_agent.storage.postgres_store import PostgresVectorStore
    except ImportError as exc:
        raise IndexLoadError('Для PostgreSQL установите пакет: pip install -e ".[postgres]"') from exc
    store = PostgresVectorStore(dsn, settings)
    try:
        yield store
    finally:
        store.close()
