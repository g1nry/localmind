import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import uuid

import pytest

psycopg = pytest.importorskip('psycopg')
pytest.importorskip('psycopg_pool')

from rag_agent.bootstrap import open_services
from rag_agent.core.config import Settings
from rag_agent.domain.schemas import FetchRequest, VectorRecord
from rag_agent.domain.sources import DirectorySource
from rag_agent.services.fetch_service import FetchService
from rag_agent.services.retrieval_service import RetrievalService
from rag_agent.storage.errors import IndexWriteError
from rag_agent.storage.postgres_store import PostgresVectorStore
from rag_agent.storage.vector_store import JsonVectorStore


@pytest.fixture
def pg(tmp_path):
    dsn = os.getenv('LOCALMIND_TEST_DATABASE_URL')
    if not dsn:
        pytest.skip('Задайте LOCALMIND_TEST_DATABASE_URL для отдельной тестовой БД с pgvector.')
    settings = Settings(DATA_DIR=tmp_path / 'data', storage_backend='postgres',
                        index_name='test_' + uuid.uuid4().hex,
                        embedding_dimensions=2, ollama_chat_model='must-not-run',
                        ollama_embedding_model='test-embed')
    store = PostgresVectorStore(dsn, settings)
    store.migrate()
    try:
        yield store, settings, dsn
    finally:
        with store._connection(write=True) as conn:
            for table in ('chunks', 'documents'):
                conn.execute(f'DELETE FROM localmind.{table} WHERE index_name=%s', (settings.index_name,))
            conn.execute('DELETE FROM localmind.indexes WHERE name=%s', (settings.index_name,))
        store.close()


def record(doc='a', source='first', text='alpha', vector=None, chunk_id=None):
    return VectorRecord(chunk_id=chunk_id or f'{doc}:0', text=text, embedding=vector or [1.0, 0.0],
                        metadata={'document_id': doc, 'source_id': source, 'relative_path': f'{doc}.md',
                                  'filename': f'{doc}.md', 'fingerprint': 'v1',
                                  'embedding_model': 'test-embed', 'embedding_revision': 'v1', 'chunk_index': 0})


def test_migration_profile_and_direct_sql_search(pg):
    store, settings, dsn = pg
    store.migrate()
    assert not store.has_records()
    store.replace_document('a', [record()])
    store.replace_document('b', [record('b', 'second', 'beta', [0.0, 1.0])])
    assert store.source_documents('first')['a'].chunks == 1
    assert store.get('a:0', 'second') is None
    assert store.get('a:0').embedding == []  # Вектор не выгружается при чтении текста.
    hits = store.search([1.0, 0.0], 4, .2)
    assert [(score, item.chunk_id) for score, item in hits] == [(1.0, 'a:0')]
    assert store.search([1.0, 0.0], 4, .2, 'second') == []
    other = PostgresVectorStore(dsn, settings.model_copy(update={'ollama_embedding_model': 'other'}))
    try:
        with pytest.raises(ValueError, match='профиль'):
            other.has_records()
        with pytest.raises(ValueError, match='профиль'):
            other.migrate()
        # Снимок текста можно читать независимо от текущей модели.
        assert other.get('a:0').text == 'alpha'
    finally:
        other.close()


def test_failed_replacement_is_rolled_back(pg):
    store, _, _ = pg
    store.replace_document('a', [record()])
    store.replace_document('b', [record('b')])
    with pytest.raises(IndexWriteError):
        store.replace_document('a', [record(text='new', chunk_id='b:0')])
    assert store.get('a:0').text == 'alpha'
    assert store.get('b:0').metadata['document_id'] == 'b'
    with pytest.raises(ValueError, match='размерность'):
        store.replace_document('a', [record(vector=[1.0, 0.0, 0.0])])
    assert store.get('a:0').text == 'alpha'


def test_concurrent_replacements_do_not_mix_document_versions(pg):
    store, _, _ = pg
    def write(label):
        records = [record(text=label, chunk_id=f'a:{i}') for i in range(3)]
        store.replace_document('a', records)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(write, ['first', 'second']))
    texts = {store.get(f'a:{i}').text for i in range(3)}
    assert texts in [{'first'}, {'second'}]


def test_json_import_is_atomic_and_requires_empty_target(pg, tmp_path):
    store, _, _ = pg
    records = [record(), record('b', chunk_id='a:0')]
    with pytest.raises(ValueError, match='повторяющиеся'):
        store.import_records(records)
    assert not store.has_records()
    json_store = JsonVectorStore(tmp_path / 'old.json')
    json_store.add_many([record(), record('b')])
    assert store.import_records(json_store.load()) == 2
    assert store.get('a:0').text == 'alpha'
    with pytest.raises(ValueError, match='пустой'):
        store.import_records(json_store.load())
    assert store.get('b:0').text == 'alpha'


def test_json_and_postgres_search_agree(pg, tmp_path):
    store, settings, _ = pg
    json_store = JsonVectorStore(tmp_path / 'index.json')
    records = [record(), record('b', 'first', vector=[0.6, 0.8]), record('c', 'second', vector=[0.0, 1.0])]
    for item in records:
        store.replace_document(item.metadata['document_id'], [item])
    json_store.add_many(records)
    class Embeddings:
        async def embed(self, text):
            return [1.0, 0.0]
    async def compare():
        first = await RetrievalService(settings, store, Embeddings()).retrieve_context('query', max_chars=8)
        second = await RetrievalService(settings, json_store, Embeddings()).retrieve_context('query', max_chars=8)
        assert [(hit.chunk_id, hit.text) for hit in first.contexts] == [(hit.chunk_id, hit.text) for hit in second.contexts]
        assert [hit.score for hit in first.contexts] == pytest.approx([hit.score for hit in second.contexts], abs=1e-6)
        assert first.truncated == second.truncated
    asyncio.run(compare())


def test_services_index_search_fetch_and_restart(pg, tmp_path, monkeypatch):
    store, settings, dsn = pg
    monkeypatch.setenv(settings.database_url_env, dsn)
    root = tmp_path / 'knowledge'
    root.mkdir()
    (root / 'notes.md').write_text('known fact')
    calls = []
    async def embed(self, model, text):
        calls.append(text)
        return [1.0, 0.0]
    monkeypatch.setattr('rag_agent.integrations.ollama.client.OllamaClient.embed', embed)
    async def run():
        async with open_services(settings) as services:
            assert (await services.indexing.index(DirectorySource(root=root))).counts['added'] == 1
            assert services.agent is None
        async with open_services(settings) as services:
            assert (await services.indexing.index(DirectorySource(root=root))).counts['unchanged'] == 1
            found = await services.retrieval.retrieve_context('fact')
            hit = found.contexts[0]
            assert services.fetch.fetch(FetchRequest(chunk_id=hit.chunk_id, version=hit.version)).text == 'known fact'
            assert services.agent is None
    asyncio.run(run())
    assert calls == ['known fact', 'fact']
    assert not settings.index_path.exists()


def test_import_rolls_back_all_documents_on_database_error(pg):
    store, _, _ = pg
    with pytest.raises(IndexWriteError):
        store.import_records([record(), record('b', text='invalid\x00text')])
    assert not store.has_records()


def test_cli_migrate_import_and_fetch_legacy_json(pg, tmp_path, monkeypatch, capsys):
    import sys
    from rag_agent.__main__ import main
    store, settings, dsn = pg
    monkeypatch.setenv(settings.database_url_env, dsn)
    monkeypatch.setattr('rag_agent.__main__.get_settings', lambda: settings)
    monkeypatch.setattr(sys, 'argv', ['localmind', 'db', 'migrate'])
    main()
    capsys.readouterr()
    old = JsonVectorStore(tmp_path / 'old.json')
    old.add_many([VectorRecord(chunk_id='notes.md:0', text='legacy', embedding=[1.0, 0.0],
                               metadata={'filename': 'notes.md'})])
    original = (tmp_path / 'old.json').read_bytes()
    monkeypatch.setattr(sys, 'argv', ['localmind', 'db', 'import-json', str(tmp_path / 'old.json'),
                                      '--embedding-model', 'test-embed', '--embedding-revision', 'v1'])
    main()
    assert 'документов: 1' in capsys.readouterr().out
    assert (tmp_path / 'old.json').read_bytes() == original
    def no_http(*args, **kwargs):
        pytest.fail('fetch must not instantiate model clients')
    monkeypatch.setattr('httpx.AsyncClient', no_http)
    monkeypatch.setattr(sys, 'argv', ['localmind', 'fetch', 'notes.md:0', '--json'])
    main()
    import json
    assert json.loads(capsys.readouterr().out)['text'] == 'legacy'
