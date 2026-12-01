"""Проверить установленный пакет с HTTP-заглушкой embeddings, без настоящих моделей."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread

import rag_agent
from rag_agent.core.config import ENV_TO_FIELD


assert 'site-packages' in Path(rag_agent.__file__).parts, 'Нужен установленный wheel, а не editable-пакет.'
requests = []


class EmbeddingsStub(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != '/api/embeddings':
            self.send_error(500, 'Only embeddings are allowed')
            return
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        requests.append(payload)
        body = b'{"embedding":[1.0,0.0]}'
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


server = ThreadingHTTPServer(('127.0.0.1', 0), EmbeddingsStub)
thread = Thread(target=server.serve_forever, daemon=True)
thread.start()
try:
    with tempfile.TemporaryDirectory(prefix='LocalMind тест ') as directory:
        root = Path(directory)
        knowledge = root / 'База знаний'
        knowledge.mkdir()
        text = 'Проверяем кириллицу, пробелы и emoji 🚀\r\n'
        original = knowledge / 'Заметки.md'
        original.write_bytes(text.encode('utf-8'))
        config = root / 'localmind.toml'
        config.write_text(
            f'[ollama]\nbase_url="http://127.0.0.1:{server.server_port}"\n'
            '[data]\ndir="./data"\n[sources.docs]\nroot="./База знаний"\n', encoding='utf-8',
        )
        env = {key: value for key, value in os.environ.items()
               if key.upper() not in {*ENV_TO_FIELD, 'RAG_AGENT_CONFIG', 'PYTHONPATH'}}
        env.update(RAG_AGENT_CONFIG=str(config), LOCALMIND_STORAGE_BACKEND='json',
                   PYTHONIOENCODING='ascii', PYTHONUTF8='0')

        def run(args, *, structured=True, expected=0):
            command = [sys.executable, '-m', 'rag_agent', *args]
            if structured:
                command.append('--json')
            result = subprocess.run(command, cwd=root, env=env, capture_output=True, timeout=60)
            assert result.returncode == expected, result.stderr.decode('utf-8', errors='replace')
            if expected:
                assert not result.stdout
                assert 'Фрагмент не найден' in result.stderr.decode('utf-8')
                return
            stdout = result.stdout.decode('utf-8')
            return json.loads(stdout) if structured else stdout

        assert run(['index', '--source', 'docs', '--dry-run'])['counts']['added'] == 1
        assert not requests and not (root / 'data').exists()
        assert run(['index', '--source', 'docs'])['counts']['added'] == 1
        assert run(['index', '--source', 'docs'])['counts']['unchanged'] == 1
        assert len(requests) == 1
        hit = run(['search', 'кириллица', '--source', 'docs', '--max-chars', '5'])['contexts'][0]
        assert hit['text'] == text[:5] and hit['truncated']
        assert len(requests) == 2
        assert original.read_bytes() == text.encode('utf-8')
        original.unlink()
        server.shutdown()
        server.server_close()
        thread.join()
        fetched = run(['fetch', hit['chunk_id'], '--version', hit['version']])
        assert fetched['text'] == text and not fetched['truncated']
        assert text in run(['fetch', hit['chunk_id']], structured=False)
        run(['fetch', 'unknown-id'], expected=1)

        code = '''
from fastapi.testclient import TestClient
from rag_agent.core.config import load_settings
from rag_agent.main import create_app
with TestClient(create_app(load_settings())) as client:
    assert client.get('/health').json() == {'status': 'ok', 'agent_initialized': False}
'''
        result = subprocess.run([sys.executable, '-c', code], cwd=root, env=env,
                                capture_output=True, timeout=60)
        assert result.returncode == 0, result.stderr.decode('utf-8', errors='replace')
    print('Installed wheel: index/search/fetch, UTF-8 output and backend startup passed.')
finally:
    if thread.is_alive():
        server.shutdown()
        server.server_close()
        thread.join()
