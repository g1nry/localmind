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


@pytest.mark.parametrize('bad_value', ['true', 'NaN', 'Infinity', '"1.0"', str(10**400)])
def test_legacy_json_rejects_non_numeric_or_non_finite_embeddings(tmp_path, bad_value):
    from rag_agent.storage.vector_store import JsonVectorStore
    path = tmp_path / 'old.json'
    path.write_text('[{"chunk_id":"a", "text":"a", "embedding":[' + bad_value + ']}]')
    with pytest.raises(IndexLoadError):
        JsonVectorStore(path).load()


def test_legacy_integer_embeddings_load_before_strict_float_validation(tmp_path, monkeypatch):
    from pydantic_core import core_schema
    from rag_agent.domain.schemas import VectorRecord
    from rag_agent.storage.vector_store import JsonVectorStore

    # Некоторые строгие float-валидаторы отвергают int вместо преобразования.
    # Воспроизводим именно это поведение независимо от версии pydantic-core.
    def require_float(value):
        if type(value) is not float:
            raise ValueError('Expected an actual float')
        return value

    def strict_floats(schema):
        if isinstance(schema, dict):
            if schema.get('type') == 'float':
                return core_schema.no_info_before_validator_function(require_float, schema)
            return {key: strict_floats(value) for key, value in schema.items()}
        if isinstance(schema, list):
            return [strict_floats(value) for value in schema]
        return schema

    class StrictFloatVectorRecord(VectorRecord):
        @classmethod
        def __get_pydantic_core_schema__(cls, source, handler):
            return strict_floats(handler(source))

    monkeypatch.setattr('rag_agent.storage.vector_store.VectorRecord', StrictFloatVectorRecord)
    path = tmp_path / 'old.json'
    path.write_text('[{"chunk_id":"legacy:0","text":"known fact","embedding":[1,0,-2,0.5]}]')
    records = JsonVectorStore(path).load()
    assert records[0].embedding == [1.0, 0.0, -2.0, 0.5]
    assert all(type(value) is float for value in records[0].embedding)


@pytest.mark.parametrize('embedding', [[1, 0, -2], [1, 0.5, 0]])
def test_legacy_json_normalizes_integer_embeddings(tmp_path, embedding):
    import json
    from rag_agent.storage.vector_store import JsonVectorStore
    path = tmp_path / 'old.json'
    path.write_text(json.dumps([{'chunk_id': 'legacy:0', 'text': 'known fact', 'embedding': embedding}]))
    original = path.read_bytes()
    store = JsonVectorStore(path)
    record = store.load()[0]
    assert record.embedding == [float(value) for value in embedding]
    assert all(type(value) is float for value in record.embedding)
    assert store.get('legacy:0').embedding == record.embedding
    assert path.read_bytes() == original
