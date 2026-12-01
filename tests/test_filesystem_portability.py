import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from rag_agent.domain.schemas import FetchRequest, VectorRecord
from rag_agent.domain.sources import DirectorySource
from rag_agent.services.fetch_service import FetchService
from rag_agent.storage.document_store import DocumentStore
from rag_agent.storage.vector_store import JsonVectorStore
from test_directory_indexing import make_service


def test_unicode_paths_crlf_and_ctrl_z_keep_bytes(tmp_path):
    root = tmp_path / 'База знаний с пробелами'
    root.mkdir()
    original = 'Первая строка\r\nВторая строка\x1aпосле Ctrl+Z\r\n'.encode('utf-8')
    path = root / 'Заметки.md'
    path.write_bytes(original)
    service, store, embeddings = make_service(tmp_path)
    source = DirectorySource(root=root)
    assert service._read(path, source.root) == original
    report = asyncio.run(service.index(source))
    assert report.counts['added'] == 1
    assert report.files[0].path == 'Заметки.md'
    stored = store.load()[0]
    assert stored.text.encode('utf-8') == original
    assert asyncio.run(service.index(source)).counts['unchanged'] == 1
    assert embeddings.calls == 1
    assert path.read_bytes() == original
    archive = tmp_path / 'Архив'
    DocumentStore(archive).save(path.name, stored.text)
    assert (archive / path.name).read_bytes() == original


def test_json_replacement_keeps_unicode_and_no_temporary_file(tmp_path):
    index = tmp_path / 'Сохранённые данные' / 'индекс.json'
    store = JsonVectorStore(index)
    first = VectorRecord(chunk_id='doc:0', text='Первый текст', embedding=[1.0], metadata={'filename': 'doc'})
    store.replace_document('doc', [first])
    second = first.model_copy(update={'text': 'Обновлённый текст — 🚀'})
    store.replace_document('doc', [second])
    assert FetchService(store).fetch(FetchRequest(chunk_id='doc:0')).text == second.text
    assert json.loads(index.read_text(encoding='utf-8'))[0]['text'] == second.text
    assert not index.with_suffix('.json.tmp').exists()


@pytest.mark.parametrize('structured', [True, False])
def test_redirected_cli_emits_utf8_even_with_legacy_stdio_encoding(tmp_path, structured):
    index = tmp_path / 'индекс.json'
    store = JsonVectorStore(index)
    store.add_many([VectorRecord(chunk_id='doc:0', text='Кириллица — 🚀\r\n', embedding=[1.0])])
    result = subprocess.run(
        [sys.executable, '-m', 'rag_agent', 'fetch', 'doc:0', *(['--json'] if structured else [])], cwd=tmp_path,
        env={**os.environ, 'INDEX_PATH': str(index), 'RAG_AGENT_CONFIG': str(tmp_path / 'missing.toml'),
             'LOCALMIND_STORAGE_BACKEND': 'json', 'PYTHONIOENCODING': 'ascii', 'PYTHONUTF8': '0'},
        capture_output=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    output = result.stdout.decode('utf-8')
    if structured:
        assert json.loads(output)['text'] == 'Кириллица — 🚀\r\n'
    else:
        assert 'Кириллица — 🚀\r\n' in output
        assert '\r\r\n' not in output


@pytest.mark.skipif(sys.platform != 'win32', reason='Проверка настоящих Windows junction.')
def test_windows_junction_to_root_is_not_traversed(tmp_path):
    root = tmp_path / 'knowledge'
    root.mkdir()
    (root / 'notes.md').write_text('fact', encoding='utf-8')
    junction = root / 'loop'
    subprocess.run(['cmd', '/c', 'mklink', '/J', str(junction), str(root)], check=True, capture_output=True)
    try:
        service, store, _ = make_service(tmp_path)
        report = asyncio.run(service.index(DirectorySource(root=root)))
        assert report.counts['added'] == 1
        assert report.counts['skipped'] == 1
        assert len(report.files) == 2
        assert len(store.load()) == 1
    finally:
        os.rmdir(junction)


@pytest.mark.skipif(sys.platform != 'win32', reason='Проверка правил имён Windows.')
def test_windows_exclusions_ignore_case_and_accept_backslashes(tmp_path):
    root = tmp_path / 'knowledge'
    (root / '.GIT').mkdir(parents=True)
    (root / '.GIT' / 'secret.md').write_text('secret', encoding='utf-8')
    (root / 'PRIVATE').mkdir()
    (root / 'PRIVATE' / 'secret.md').write_text('secret', encoding='utf-8')
    (root / 'notes.md').write_text('fact', encoding='utf-8')
    service, store, _ = make_service(tmp_path)
    report = asyncio.run(service.index(DirectorySource(root=root, exclude=['private\\*'])))
    assert report.counts['added'] == 1 and report.counts['skipped'] == 2
    assert store.load()[0].text == 'fact'
    source = DirectorySource(root=root)
    assert source.source_id == DirectorySource(root=str(root).upper()).source_id
