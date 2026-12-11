import pytest

from shop_model import retrieval as r
from shop_model.config import load_config
from shop_model.intake import build
from shop_model.graph import save_store


@pytest.fixture
def index(tmp_path, monkeypatch):
    store = tmp_path / 'shop.nt'
    save_store(build(load_config())[0], store)
    monkeypatch.setattr(r, 'STORE_PATH', store)
    # open_store's default argument is bound at definition; pass explicit path in snapshot.
    monkeypatch.setattr(r, 'INDEX', tmp_path / 'index.json')
    r.build_index()
    return r.TextIndex()


def test_text_routes(index):
    for route in r.ROUTES:
        assert index.retrieve('request a return', route, 3)[0]['id'] == 'policy-returns'
        assert not index.retrieve('xyzzyquux', route, 3)
        for suite, count in (('main', 16), ('challenge', 8)):
            results = r.evaluate(index, [route], suite=suite)[route]
            assert len(results['rows']) == count
            assert 0 <= results['recall_at_k'] <= 1


def test_stale_index(index):
    r.STORE_PATH.write_text(r.STORE_PATH.read_text() + '\n')
    with pytest.raises(ValueError, match='Stale index'):
        r.TextIndex()


def test_index_rebuild_is_reproducible(index):
    first = r.INDEX.read_bytes()
    r.build_index()
    assert r.INDEX.read_bytes() == first


def test_invalid_document_link(index, tmp_path, monkeypatch):
    import yaml
    corpus = r.read_yaml(r.DOCS)
    corpus['documents'][0]['entities'] = ['material/nonexistent']
    docs = tmp_path / 'documents.yaml'
    docs.write_text(yaml.safe_dump(corpus))
    monkeypatch.setattr(r, 'DOCS', docs)
    with pytest.raises(ValueError, match='Unknown linked entity'):
        r.build_index()


def test_stale_corpus(index, tmp_path, monkeypatch):
    import yaml
    corpus = r.read_yaml(r.DOCS)
    corpus['documents'][0]['text'] += ' Revised.'
    docs = tmp_path / 'documents.yaml'
    docs.write_text(yaml.safe_dump(corpus))
    monkeypatch.setattr(r, 'DOCS', docs)
    with pytest.raises(ValueError, match='Stale index'):
        r.TextIndex()
    r.build_index()
    updated = r.TextIndex()
    assert updated.data['kg_sha256'] == index.data['kg_sha256']
    assert updated.data['corpus_sha256'] != index.data['corpus_sha256']


def test_invalid_document_metadata(index, tmp_path, monkeypatch):
    import yaml
    corpus = r.read_yaml(r.DOCS)
    corpus['documents'][0]['id'] = ''
    docs = tmp_path / 'documents.yaml'
    docs.write_text(yaml.safe_dump(corpus))
    monkeypatch.setattr(r, 'DOCS', docs)
    with pytest.raises(ValueError, match='Invalid document metadata'):
        r.build_index()
