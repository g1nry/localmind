from contextlib import contextmanager
from importlib.resources import files
import json
from struct import pack, unpack
from math import hypot, isfinite

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool, PoolTimeout

from rag_agent.core.config import Settings
from rag_agent.domain.schemas import DocumentState, VectorRecord
from rag_agent.storage.errors import IndexLoadError, IndexWriteError


class PostgresVectorStore:
    """Один совместимый embedding-профиль на имя индекса; точный поиск в SQL."""

    def __init__(self, dsn: str, settings: Settings):
        self.settings = settings
        try:
            # Проверка строки до запуска worker: не выводим DSN в диагностику.
            conninfo = psycopg.conninfo.make_conninfo(dsn, connect_timeout=5)
            self._pool = ConnectionPool(conninfo, min_size=0, max_size=4, timeout=6,
                                        kwargs={'row_factory': dict_row}, open=True)
        except (psycopg.Error, ValueError) as exc:
            raise IndexLoadError('Некорректные параметры подключения PostgreSQL.') from exc

    def close(self):
        self._pool.close()

    @contextmanager
    def _connection(self, *, write=False):
        try:
            with self._pool.connection() as conn:
                # Ограничиваем зависшие запросы и ожидание блокировок.
                conn.execute("SET LOCAL statement_timeout = '30s'")
                conn.execute("SET LOCAL lock_timeout = '5s'")
                yield conn
        except (psycopg.Error, PoolTimeout) as exc:
            error = IndexWriteError if write else IndexLoadError
            raise error('Операция PostgreSQL не выполнена. Проверьте подключение, права и `localmind db migrate`.') from exc

    def _profile(self, conn, *, lock=False):
        query = 'SELECT embedding_model, embedding_revision, dimensions FROM localmind.indexes WHERE name = %s'
        if lock:
            query += ' FOR UPDATE'
        profile = conn.execute(query, (self.settings.index_name,)).fetchone()
        if profile is None:
            raise ValueError('Индекс PostgreSQL не подготовлен; выполните `localmind db migrate`.')
        expected = (self.settings.ollama_embedding_model, self.settings.embedding_revision,
                    self.settings.embedding_dimensions)
        if tuple(profile[key] for key in ('embedding_model', 'embedding_revision', 'dimensions')) != expected:
            raise ValueError('Embedding-профиль не совпадает с БД. Выберите другой storage.index_name для новой модели.')

    def migrate(self):
        with self._connection(write=True) as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext('localmind:migrations'))")
            conn.execute('CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public')
            conn.execute('CREATE SCHEMA IF NOT EXISTS localmind')
            conn.execute('CREATE TABLE IF NOT EXISTS localmind.schema_migrations (version integer PRIMARY KEY)')
            versions = {row['version'] for row in conn.execute('SELECT version FROM localmind.schema_migrations')}
            if versions - {1}:
                raise ValueError('Версия схемы новее приложения; обновите LocalMind.')
            if 1 not in versions:
                sql = files('rag_agent.storage').joinpath('migrations/001_initial.sql').read_text()
                conn.execute(sql)
                conn.execute('INSERT INTO localmind.schema_migrations VALUES (1)')
            conn.execute('''INSERT INTO localmind.indexes(name, embedding_model, embedding_revision, dimensions)
                            VALUES (%s, %s, %s, %s) ON CONFLICT (name) DO NOTHING''',
                         (self.settings.index_name, self.settings.ollama_embedding_model,
                          self.settings.embedding_revision, self.settings.embedding_dimensions))
            self._profile(conn)

    def _vector(self, embedding: list[float]) -> str:
        if len(embedding) != self.settings.embedding_dimensions or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value)
            for value in embedding
        ) or hypot(*embedding) == 0:
            raise ValueError('Embedding должен иметь заданную размерность и конечные значения, ненулевую норму.')
        try:
            # pgvector использует float32. Проверяем переполнение и потерю
            # ненулевой нормы до SQL, чтобы запрос не получил NaN-distance.
            values = [unpack('f', pack('f', value))[0] for value in embedding]
        except (OverflowError, ValueError) as exc:
            raise ValueError('Embedding не представим в float32.') from exc
        if not all(isfinite(value) for value in values) or hypot(*values) == 0:
            raise ValueError('Embedding теряет ненулевую конечную норму в float32.')
        return json.dumps(values, allow_nan=False)

    def _validate_document(self, document_id: str, records: list[VectorRecord]):
        if not records or len({record.chunk_id for record in records}) != len(records):
            raise ValueError('Документ должен содержать фрагменты с уникальными ID.')
        first = records[0].metadata
        for record in records:
            meta = record.metadata
            if meta.get('document_id', meta.get('filename')) != document_id:
                raise ValueError('ID документа не совпадает с метаданными фрагмента.')
            if (meta.get('embedding_model'), meta.get('embedding_revision')) != (
                self.settings.ollama_embedding_model, self.settings.embedding_revision
            ):
                raise ValueError('Модель embeddings фрагмента не совпадает с профилем индекса.')
            if any(meta.get(key) != first.get(key) for key in ('source_id', 'relative_path', 'fingerprint')):
                raise ValueError('Метаданные версии документа должны совпадать у всех его фрагментов.')
            self._vector(record.embedding)

    def _replace(self, conn, document_id, records):
        meta = records[0].metadata
        conn.execute('''INSERT INTO localmind.documents(index_name, document_id, source_id, relative_path, fingerprint)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (index_name, document_id) DO UPDATE SET
                        source_id=EXCLUDED.source_id, relative_path=EXCLUDED.relative_path, fingerprint=EXCLUDED.fingerprint''',
                     (self.settings.index_name, document_id, meta.get('source_id'),
                      meta.get('relative_path'), meta.get('fingerprint')))
        conn.execute('DELETE FROM localmind.chunks WHERE index_name=%s AND document_id=%s',
                     (self.settings.index_name, document_id))
        with conn.cursor() as cursor:
            cursor.executemany('''INSERT INTO localmind.chunks
                (index_name, chunk_id, document_id, text, metadata, dimensions, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s::public.vector)''', [
                    (self.settings.index_name, record.chunk_id, document_id, record.text,
                     Jsonb(record.metadata), self.settings.embedding_dimensions, self._vector(record.embedding))
                    for record in records
                ])

    def replace_document(self, filename: str, records: list[VectorRecord]):
        self._validate_document(filename, records)
        with self._connection(write=True) as conn:
            self._profile(conn, lock=True)
            self._replace(conn, filename, records)

    def import_records(self, records: list[VectorRecord]) -> int:
        grouped = {}
        if len({record.chunk_id for record in records}) != len(records):
            raise ValueError('В JSON есть повторяющиеся chunk_id.')
        for record in records:
            key = record.metadata.get('document_id', record.metadata.get('filename'))
            if not isinstance(key, str) or not key:
                raise ValueError('Нельзя определить документ фрагмента из JSON.')
            grouped.setdefault(key, []).append(record)
        for key, group in grouped.items():
            self._validate_document(key, group)
        with self._connection(write=True) as conn:
            self._profile(conn, lock=True)
            if conn.execute('SELECT 1 FROM localmind.documents WHERE index_name=%s LIMIT 1',
                            (self.settings.index_name,)).fetchone():
                raise ValueError('Импорт разрешён только в пустой индекс PostgreSQL.')
            for key, group in grouped.items():
                self._replace(conn, key, group)
        return len(grouped)

    def has_records(self, source_id: str | None = None) -> bool:
        with self._connection() as conn:
            self._profile(conn)
            return conn.execute('''SELECT 1 FROM localmind.documents d JOIN localmind.chunks c
                ON c.index_name=d.index_name AND c.document_id=d.document_id
                WHERE d.index_name=%s AND (%s::text IS NULL OR d.source_id=%s) LIMIT 1''',
                (self.settings.index_name, source_id, source_id)).fetchone() is not None

    @staticmethod
    def _record(row) -> VectorRecord:
        # Для search/fetch векторы не пересылаются из БД в Python.
        return VectorRecord(chunk_id=row['chunk_id'], text=row['text'], embedding=[], metadata=row['metadata'])

    def get(self, chunk_id: str, source_id: str | None = None) -> VectorRecord | None:
        with self._connection() as conn:
            row = conn.execute('''SELECT c.chunk_id, c.text, c.metadata FROM localmind.chunks c
                JOIN localmind.documents d ON d.index_name=c.index_name AND d.document_id=c.document_id
                WHERE c.index_name=%s AND c.chunk_id=%s AND (%s::text IS NULL OR d.source_id=%s)''',
                (self.settings.index_name, chunk_id, source_id, source_id)).fetchone()
            return self._record(row) if row else None

    def source_documents(self, source_id: str) -> dict[str, DocumentState]:
        with self._connection() as conn:
            self._profile(conn)
            rows = conn.execute('''SELECT d.document_id, d.fingerprint, count(*) AS chunks
                FROM localmind.documents d JOIN localmind.chunks c
                ON c.index_name=d.index_name AND c.document_id=d.document_id
                WHERE d.index_name=%s AND d.source_id=%s
                GROUP BY d.document_id, d.fingerprint''', (self.settings.index_name, source_id))
            return {row['document_id']: DocumentState(fingerprint=row['fingerprint'], chunks=row['chunks']) for row in rows}

    def search(self, embedding: list[float], top_k: int, min_score: float,
               source_id: str | None = None) -> list[tuple[float, VectorRecord]]:
        vector = self._vector(embedding)
        with self._connection() as conn:
            self._profile(conn)
            rows = conn.execute('''SELECT chunk_id, text, metadata, 1 - distance AS score FROM (
                SELECT c.chunk_id, c.text, c.metadata, c.embedding OPERATOR(public.<=>) %s::public.vector AS distance
                FROM localmind.chunks c JOIN localmind.documents d
                ON d.index_name=c.index_name AND d.document_id=c.document_id
                WHERE c.index_name=%s AND (%s::text IS NULL OR d.source_id=%s)
                ORDER BY distance, c.chunk_id LIMIT %s
            ) candidates WHERE 1 - distance >= %s ORDER BY distance, chunk_id''',
                (vector, self.settings.index_name, source_id, source_id, top_k, min_score)).fetchall()
            return [(row['score'], self._record(row)) for row in rows]
