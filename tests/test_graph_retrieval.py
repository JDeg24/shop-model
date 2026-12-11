import pytest
from fastapi.testclient import TestClient

from shop_model import graph_retrieval as gr
from shop_model import retrieval as r
from shop_model.config import load_config
from shop_model.graph import save_store
from shop_model.intake import build
from shop_model.retrieval_api import app


@pytest.fixture
def idx(tmp_path, monkeypatch):
    store = tmp_path / 'shop.nt'
    save_store(build(load_config())[0], store)
    monkeypatch.setattr(r, 'STORE_PATH', store)
    monkeypatch.setattr(r, 'INDEX', tmp_path / 'index.json')
    r.build_index()
    return gr.GraphIndex()


def test_link_and_hierarchy(idx):
    assert gr.link('HC_0518', idx.mapping)[0]['entity'] == 'product/stainless-saucepan-18'
    got = idx.evidence('How do I clean the walnut serving board?', 'graph')
    assert [x['id'] for x in got['evidence']] == ['care-board', 'care-wood']
    assert len(got['evidence'][1]['path']) == 2
    assert idx.retrieve('How do I wash bamboo serving tray?', 'graph')[0]['id'] == 'care-bamboo'
    assert not idx.retrieve('How do I wash walnut board and water bottle?', 'graph')


def test_complements_and_fallback(idx):
    assert idx.retrieve('What goes with candle holders?', 'graph')[0]['id'] == 'guide-candles'
    assert idx.retrieve('request a return', 'hybrid')[0]['route_used'] == 'vector-fallback'
    assert not idx.retrieve('request a return', 'graph')


def test_claims(idx):
    def verify(s, p, o):
        return gr.verify(idx.g, s, p, o)['status']
    assert verify('product/walnut-serving-board', 'madeOf', 'material/wood') == 'supported'
    assert verify('product/bamboo-serving-tray', 'madeOf', 'material/wood') == 'unknown'
    assert verify('product/walnut-serving-board', 'inRange', 'range/core') == 'contradicted'
    assert verify('product/stainless-saucepan-18', 'suppliedBy', 'supplier/harbour-cookware') == 'supported'
    assert verify('product/gift-set-reading-corner', 'contains', 'product/oak-bookends') == 'supported'
    assert verify('product/cushion-cover', 'madeOf', 'material/linen') == 'unknown'


def test_api(idx):
    client = TestClient(app)
    assert client.get('/ready').json()['kg_release'] == idx.data['kg_release']
    response = client.post('/retrieve', json={'query': 'Who supplied HC_0518?', 'route': 'hybrid', 'k': 3})
    assert response.status_code == 200
    assert response.json()['evidence'][0]['id'] == 'supplier-harbour'
    assert client.post('/retrieve', json={'query': 'hello', 'route': 'bad'}).status_code == 422
    assert client.post('/verify', json={'subject': 'product/walnut-serving-board', 'predicate': 'madeOf',
                                       'object': 'material/wood'}).json()['status'] == 'supported'
    r.INDEX.unlink()
    assert client.get('/ready').status_code == 503


def test_benchmarks(idx):
    for suite in ('main', 'challenge'):
        results = r.evaluate(idx, gr.ROUTES, suite=suite)
        assert len(results['hybrid']['rows']) == (16 if suite == 'main' else 8)


def test_compound_intent_and_unknown_link(idx):
    query = 'Who supplied HC_0518 and how do I clean it?'
    assert gr.intent(query) == 'text'
    assert not idx.retrieve(query, 'graph')
    assert not gr.link('HC_9999', idx.mapping)
    assert not idx.retrieve('How do I clean HC_9999?', 'graph')


def test_invalid_alias_stops_index_build(idx, tmp_path, monkeypatch):
    path = tmp_path / 'aliases.yaml'
    path.write_text('aliases: {bad: material/nonexistent}\n')
    monkeypatch.setattr(gr, 'ALIASES', path)
    first = r.INDEX.read_bytes()
    with pytest.raises(ValueError, match='Unknown entity in alias'):
        gr.main(['index'])
    assert r.INDEX.read_bytes() == first
    assert TestClient(app).get('/ready').status_code == 503


def test_api_stale_corpus_and_invalid_predicate(idx, tmp_path, monkeypatch):
    import yaml
    client = TestClient(app)
    assert client.post('/verify', json={'subject': 'product/walnut-serving-board',
                                       'predicate': 'price', 'object': 'material/wood'}).status_code == 422
    corpus = r.read_yaml(r.DOCS)
    corpus['documents'][0]['text'] += ' Revised.'
    docs = tmp_path / 'documents.yaml'
    docs.write_text(yaml.safe_dump(corpus))
    monkeypatch.setattr(r, 'DOCS', docs)
    assert client.get('/ready').status_code == 503
    assert client.post('/retrieve', json={'query': 'How do I request a return?'}).status_code == 503
    assert gr.main(['index']) == 0
    assert client.get('/ready').status_code == 200
