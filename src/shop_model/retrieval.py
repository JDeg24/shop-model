"""Session 9, Stage 20: versioned document snapshot and text-vector baselines."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import yaml
from rdflib import RDF
from rdflib.namespace import OWL
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from shop_model.graph import RELEASE, SHOP, STORE_PATH, open_store

DOCS = Path('retrieval/documents.yaml')
QUESTIONS = Path('retrieval/questions.yaml')
CHALLENGE = Path('retrieval/challenge.yaml')
INDEX = Path('retrieval/build/index.json')
ROUTES = ('vector', 'dense')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_yaml(path):
    try:
        return yaml.safe_load(path.read_text(encoding='utf-8'))
    except yaml.YAMLError as exc:
        raise ValueError(f'Invalid YAML in {path}: {exc}') from exc


def snapshot():
    if not STORE_PATH.exists():
        raise ValueError('No graph store. Run make kg-check first.')
    g = open_store(STORE_PATH)
    versions = list(g.objects(RELEASE, OWL.versionInfo))
    if len(versions) != 1:
        raise ValueError('Expected exactly one knowledge release.')
    corpus = read_yaml(DOCS)
    if not isinstance(corpus, dict) or not isinstance(corpus.get('version'), str):
        raise ValueError('Document corpus requires a string version.')
    docs = corpus.get('documents')
    if not isinstance(docs, list) or not docs:
        raise ValueError('Document corpus requires a non-empty documents list.')
    for d in docs:
        if (not isinstance(d, dict)
                or any(not isinstance(d.get(field), str) or not d[field].strip()
                       for field in ('id', 'title', 'text', 'kind'))
                or not isinstance(d.get('entities'), list)
                or any(not isinstance(entity, str) or not entity.strip() for entity in d['entities'])):
            raise ValueError(f'Invalid document metadata: {d!r}')
    ids = [d['id'] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate document ID.')
    for d in docs:
        if not d['text'].strip() or d['kind'] not in {'care', 'guide', 'source', 'policy'}:
            raise ValueError(f"Invalid document {d['id']}")
        for entity in d['entities']:
            if not any(g.objects(SHOP[entity], RDF.type)):
                raise ValueError(f"Unknown linked entity {entity} in {d['id']}")
    return {'kg_release': str(versions[0]), 'kg_sha256': sha(STORE_PATH),
            'corpus_version': corpus['version'], 'corpus_sha256': sha(DOCS),
            'index_spec': 'tfidf-word-1-2+lsa-8-v1', 'documents': docs}


def build_index():
    data = snapshot()
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return data


class TextIndex:
    def __init__(self):
        if not INDEX.exists():
            raise ValueError('No index. Run make retrieval-index.')
        self.data = json.loads(INDEX.read_text(encoding='utf-8'))
        if self.data != snapshot():
            raise ValueError('Stale index. Rebuild with make retrieval-index.')
        self.docs = {d['id']: d for d in self.data['documents']}
        self.ids = sorted(self.docs)
        texts = [self.docs[i]['title'] + ' ' + self.docs[i]['text'] for i in self.ids]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words='english', strip_accents='unicode')
        self.matrix = self.vectorizer.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=8, random_state=42)
        self.dense = normalize(self.svd.fit_transform(self.matrix))
        self.neural = None
        self.texts = texts

    def rank(self, query, route='vector', k=3):
        q = self.vectorizer.transform([query])
        if route == 'vector':
            scores = (self.matrix @ q.T).toarray().ravel()
        elif route == 'dense':
            scores = self.dense @ normalize(self.svd.transform(q))[0]
        elif route == 'embedding':
            from shop_model.embedding import embed
            if self.neural is None:
                self.neural = embed(['search_document: ' + t for t in self.texts])
            scores = self.neural @ embed(['search_query: ' + query])[0]
        else:
            raise ValueError(f'Unknown route {route}')
        ranked = sorted(zip(self.ids, scores), key=lambda x: (-x[1], x[0]))
        return [{'id': i, 'score': round(float(s), 8)} for i, s in ranked if s > 1e-8][:k]

    def retrieve(self, query, route='vector', k=3):
        return self.rank(query, route, k)


def evaluate(index, routes, k=3, suite='main'):
    if suite not in {'main', 'challenge'}:
        raise ValueError(f'Unknown evaluation suite: {suite}')
    questions = read_yaml(QUESTIONS if suite == 'main' else CHALLENGE)['questions']
    if not any(q['relevant'] for q in questions):
        raise ValueError('Evaluation requires at least one answerable question.')
    qids = [q['id'] for q in questions]
    if len(qids) != len(set(qids)) or any(not set(q['relevant']) <= index.docs.keys() for q in questions):
        raise ValueError('Invalid benchmark IDs or relevance labels.')
    results = {}
    for route in routes:
        rows = []
        for q in questions:
            start = perf_counter()
            got = [r['id'] for r in index.retrieve(q['query'], route, k)]
            elapsed = (perf_counter() - start) * 1000
            gold = set(q['relevant'])
            hits = len(set(got) & gold)
            rr = next((1 / i for i, d in enumerate(got, 1) if d in gold), 0)
            rows.append({'id': q['id'], 'returned': got, 'gold': sorted(gold),
                         'precision': hits / k, 'recall': hits / len(gold) if gold else None,
                         'rr': rr, 'ms': round(elapsed, 3)})
        answerable = [r for r in rows if r['gold']]
        results[route] = {'precision_at_k': sum(r['precision'] for r in answerable) / len(answerable),
                          'recall_at_k': sum(r['recall'] for r in answerable) / len(answerable),
                          'mrr_at_k': sum(r['rr'] for r in answerable) / len(answerable),
                          'empty_on_unanswerable': sum(not r['returned'] for r in rows if not r['gold']),
                          'unanswerable_count': sum(not r['gold'] for r in rows),
                          'mean_ms': sum(r['ms'] for r in rows) / len(rows), 'rows': rows}
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['index', 'search', 'eval'])
    p.add_argument('--query', default='')
    p.add_argument('--route', choices=ROUTES + ('embedding',), default='vector')
    p.add_argument('--k', type=int, choices=range(1, 25), default=3)
    p.add_argument('--suite', choices=['main', 'challenge'], default='main')
    p.add_argument('--neural', action='store_true', help='Include optional Ollama embeddings in evaluation')
    a = p.parse_args(argv)
    if a.command == 'index':
        data = build_index()
        print({k: v for k, v in data.items() if k != 'documents'}, 'documents:', len(data['documents']))
    else:
        idx = TextIndex()
        if a.command == 'search':
            print(json.dumps([dict(r, **idx.docs[r['id']]) for r in idx.retrieve(a.query, a.route, a.k)], indent=2))
        else:
            print(json.dumps(evaluate(idx, ROUTES + (('embedding',) if a.neural else ()), a.k, a.suite), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
