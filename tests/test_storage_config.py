import pytest

from rag_agent.core.config import Settings, load_settings
from rag_agent.storage.errors import IndexLoadError
from rag_agent.storage.factory import open_store


def test_postgres_config_uses_env_name_not_password(tmp_path, monkeypatch):
    path = tmp_path / 'config.toml'
    path.write_text('[storage]\nbackend="postgres"\ndsn_env="MY_LOCALMIND_DSN"\n'
                    'index_name="manuals"\nembedding_dimensions=3\nembedding_revision="r2"\n')
    settings = load_settings(path)
    assert settings.storage_backend == 'postgres' and settings.index_name == 'manuals'
    assert settings.embedding_dimensions == 3 and settings.embedding_revision == 'r2'
    monkeypatch.delenv('MY_LOCALMIND_DSN', raising=False)
    with pytest.raises(IndexLoadError, match='MY_LOCALMIND_DSN'):
        with open_store(settings):
            pytest.fail('must require DSN')
    monkeypatch.setenv('LOCALMIND_STORAGE_BACKEND', 'json')
    assert load_settings(path).storage_backend == 'json'


def test_json_factory_needs_no_postgres_and_writes_nothing(tmp_path):
    settings = Settings(DATA_DIR=tmp_path / 'data')
    with open_store(settings) as store:
        assert not store.has_records()
    assert not settings.data_dir.exists()


def test_db_cli_requires_postgres_backend(monkeypatch, capsys):
    import sys
    from rag_agent.__main__ import main
    monkeypatch.setattr('rag_agent.__main__.get_settings', lambda: Settings())
    monkeypatch.setattr(sys, 'argv', ['localmind', 'db', 'migrate'])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert 'storage.backend' in capsys.readouterr().err


@pytest.mark.parametrize('bad_value', ['true', 'NaN', 'Infinity', '"1.0"'])
def test_legacy_json_rejects_non_numeric_or_non_finite_embeddings(tmp_path, bad_value):
    from rag_agent.storage.vector_store import JsonVectorStore
    path = tmp_path / 'old.json'
    path.write_text('[{"chunk_id":"a", "text":"a", "embedding":[' + bad_value + ']}]')
    with pytest.raises(IndexLoadError):
        JsonVectorStore(path).load()
