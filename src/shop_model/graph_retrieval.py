"""Stage 21: query linking, bounded graph expansion, hybrid retrieval and claim checks."""
import argparse
import json
import re
import unicodedata
from collections import defaultdict, deque
from pathlib import Path

from rdflib import RDF, RDFS
from rdflib.namespace import SKOS

from shop_model import retrieval as r
from shop_model.graph import SHOP, open_store

ALIASES = Path('retrieval/aliases.yaml')
ROUTES = r.ROUTES + ('typed', 'direct', 'graph', 'hybrid')


def words(value):
    value = unicodedata.normalize('NFKD', str(value).casefold())
    return tuple(re.findall(r'[a-z0-9]+', value.encode('ascii', 'ignore').decode()))


def rel(node):
    return str(node).removeprefix(str(SHOP))


def edge(s, p, o):
    return [str(s), str(p), str(o)]


def parents(g, start, max_depth=4):
    """Shortest deterministic paths following broader only, including the zero-hop path."""
    paths = {start: []}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if len(paths[node]) >= max_depth:
            continue
        for parent in sorted(g.objects(node, SKOS.broader), key=str):
            if parent not in paths:
                paths[parent] = paths[node] + [edge(node, SKOS.broader, parent)]
                queue.append(parent)
    return paths


def aliases(g):
    result = defaultdict(set)
    types = {SHOP.Product, SHOP.Category, SHOP.Department, SHOP.Material, SHOP.Range, SHOP.Supplier}
    for node, _, typ in g.triples((None, RDF.type, None)):
        if typ not in types:
            continue
        for p in (RDFS.label, SKOS.prefLabel, SKOS.altLabel, SHOP.supplierKey, SHOP.productId):
            for label in g.objects(node, p):
                if words(label):
                    result[words(label)].add(node)
    reviewed = r.read_yaml(ALIASES)
    if not isinstance(reviewed, dict) or not isinstance(reviewed.get('aliases'), dict):
        raise ValueError('Expected an aliases mapping in retrieval/aliases.yaml.')
    for name, identifier in reviewed['aliases'].items():
        if not isinstance(name, str) or not words(name) or not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(f'Invalid alias: {name!r}')
        node = SHOP[identifier]
        if not any(g.objects(node, RDF.type)):
            raise ValueError(f'Unknown entity in alias {name}: {identifier}')
        result[words(name)].add(node)
    return result


def link(query, mapping):
    tokens = words(query)
    matches = []
    i = 0
    while i < len(tokens):
        spans = [key for key in mapping if tokens[i:i + len(key)] == key]
        if not spans:
            i += 1
            continue
        key = max(spans, key=len)
        nodes = sorted(mapping[key], key=str)
        matches.append({'mention': ' '.join(key), 'candidates': [rel(n) for n in nodes],
                        'entity': rel(nodes[0]) if len(nodes) == 1 else None})
        i += len(key)
    return matches


def intent(query):
    q = ' '.join(words(query))
    patterns = {
        'complement': r'\b(goes with|go with|complement|pair with)\b',
        'care': r'\b(clean|wash|care|dry)\b',
        'source': r'\b(supplied|supplier|source)\b',
        'contents': r'\b(contains|contain|what is in|what s in)\b',
    }
    matches = [mode for mode, pattern in patterns.items() if re.search(pattern, q)]
    # A compound request is outside the graph templates. Do not select one intent silently.
    return matches[0] if len(matches) == 1 else 'text'


def expand(g, node, mode):
    """Map anchors to eligible document entities with explicit supporting paths."""
    targets = {}

    def add(n, path):
        if n not in targets or len(path) < len(targets[n]):
            targets[n] = path

    if mode == 'care':
        add(node, [])
        for material in sorted(g.objects(node, SHOP.madeOf), key=str):
            for parent, path in parents(g, material).items():
                add(parent, [edge(node, SHOP.madeOf, material)] + path)
        if (node, RDF.type, SHOP.Material) in g:
            for parent, path in parents(g, node).items():
                add(parent, path)
    elif mode == 'complement':
        categories = sorted(g.objects(node, SHOP.inCategory), key=str)
        if not categories and any((node, RDF.type, t) in g for t in (SHOP.Category, SHOP.Department)):
            categories = [node]
        for cat in categories:
            for broad, path in parents(g, cat).items():
                prefix = ([] if cat == node else [edge(node, SHOP.inCategory, cat)]) + path
                for other in sorted(g.objects(broad, SHOP.goesWith), key=str):
                    add(other, prefix + [edge(broad, SHOP.goesWith, other)])
                for other in sorted(g.subjects(SHOP.goesWith, broad), key=str):
                    add(other, prefix + [edge(other, SHOP.goesWith, broad)])
    elif mode == 'contents':
        if (node, RDF.type, SHOP.GiftSet) in g:
            add(node, [])
            for member in sorted(g.objects(node, SHOP.contains), key=str):
                add(member, [edge(node, SHOP.contains, member)])
    elif mode == 'source':
        for supplier in sorted(g.objects(node, SHOP.suppliedBy), key=str):
            add(supplier, [edge(node, SHOP.suppliedBy, supplier)])
    return targets


class GraphIndex(r.TextIndex):
    def __init__(self):
        super().__init__()
        self.g = open_store(r.STORE_PATH)
        self.mapping = aliases(self.g)
        self.alias_sha = r.sha(ALIASES)

    def graph_rank(self, query, k, direct=False):
        mentions = link(query, self.mapping)
        mode = intent(query)
        if mode == 'text' or any(m['entity'] is None for m in mentions):
            return []
        nodes = {SHOP[m['entity']] for m in mentions if m['entity']}
        products = {n for n in nodes if (n, RDF.type, SHOP.Product) in self.g}
        if len(products) > 1:
            return []  # this simple parser does not handle joins or comparisons between products
        anchors = products or nodes
        if len(anchors) != 1:
            return []  # avoid turning multiple constraints into an implicit OR
        node = next(iter(anchors))
        targets = {node: []} if direct else expand(self.g, node, mode)
        kind = {'care': 'care', 'complement': 'guide', 'contents': 'guide', 'source': 'source'}[mode]
        scores = {x['id']: x['score'] for x in self.rank(query, 'vector', len(self.ids))}
        results = []
        for doc in self.docs.values():
            if doc['kind'] != kind:
                continue
            paths = [(entity, targets[SHOP[entity]]) for entity in doc['entities'] if SHOP[entity] in targets]
            if paths:
                entity, path = min(paths, key=lambda x: (len(x[1]), x[0]))
                results.append({'id': doc['id'], 'score': 1 / (1 + len(path)), 'anchor': rel(node),
                                'linked_entity': entity, 'path': path, 'intent': mode})
        return sorted(results, key=lambda x: (-x['score'], -scores.get(x['id'], 0), x['id']))[:k]

    def retrieve(self, query, route='hybrid', k=3):
        if route in r.ROUTES or route == 'embedding':
            return self.rank(query, route, k)
        if route == 'typed':
            kind = {'care': 'care', 'complement': 'guide', 'contents': 'guide', 'source': 'source'}.get(intent(query))
            return [x for x in self.rank(query, 'vector', len(self.ids))
                    if kind is None or self.docs[x['id']]['kind'] == kind][:k]
        if route == 'direct':
            return self.graph_rank(query, k, direct=True)
        graph = self.graph_rank(query, k)
        if route == 'graph':
            return graph
        if route != 'hybrid':
            raise ValueError(f'Unknown route {route}')
        # Graph-first retrieval; use text only for unsupported intents or when no graph candidate exists.
        # This avoids treating scores with different semantics as directly comparable.
        if graph:
            return [dict(x, route_used='graph') for x in graph]
        return [dict(x, route_used='vector-fallback') for x in self.rank(query, 'vector', k)]

    def evidence(self, query, route='hybrid', k=3):
        return {'kg_release': self.data['kg_release'], 'kg_sha256': self.data['kg_sha256'],
                'corpus_version': self.data['corpus_version'], 'corpus_sha256': self.data['corpus_sha256'],
                'aliases_sha256': self.alias_sha, 'index_spec': self.data['index_spec'],
                'query': query, 'intent': intent(query), 'mentions': link(query, self.mapping), 'route': route,
                'evidence': [dict(x, **self.docs[x['id']]) for x in self.retrieve(query, route, k)]}


def verify(g, subject, predicate, obj):
    """Only structured positive IRI claims; unknown is not false."""
    allowed = {p: SHOP[p] for p in ('madeOf', 'inRange', 'inCategory', 'contains', 'suppliedBy')}
    if predicate not in allowed:
        raise ValueError('Unsupported predicate; use madeOf, inRange, inCategory, contains, suppliedBy')
    s, p, o = SHOP[subject], allowed[predicate], SHOP[obj]
    if (s, RDF.type, SHOP.Product) not in g or not any(g.objects(o, RDF.type)):
        return {'status': 'unknown', 'evidence': [], 'reason': 'Unrecognised entity'}
    if (s, p, o) in g:
        return {'status': 'supported', 'evidence': [edge(s, p, o)]}
    if predicate in {'madeOf', 'inCategory'}:
        for direct in sorted(g.objects(s, p), key=str):
            path = parents(g, direct).get(o)
            if path is not None:
                return {'status': 'supported', 'evidence': [edge(s, p, direct)] + path,
                        'reason': 'Broader concept under the shop retrieval semantics'}
    values = list(g.objects(s, p))
    if predicate == 'inRange' and len(values) == 1 and (o, RDF.type, SHOP.Range) in g:
        return {'status': 'contradicted', 'evidence': [edge(s, p, values[0])],
                'reason': 'Shop policy: exactly one range; distinct canonical range IDs'}
    return {'status': 'unknown', 'evidence': [], 'reason': 'No supporting path; open-world reading'}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['index', 'search', 'eval', 'verify'])
    p.add_argument('--query', default='')
    p.add_argument('--route', choices=ROUTES + ('embedding',), default='hybrid')
    p.add_argument('--k', type=int, choices=range(1, 25), default=3)
    p.add_argument('--suite', choices=['main', 'challenge'], default='main')
    p.add_argument('--neural', action='store_true')
    p.add_argument('--subject', default='')
    p.add_argument('--predicate', default='')
    p.add_argument('--object', default='')
    a = p.parse_args(argv)
    if a.command == 'index':
        # The Makefile has checked the graph. Validate reviewed aliases before writing the snapshot.
        aliases(open_store(r.STORE_PATH))
        return r.main(['index'])
    idx = GraphIndex()
    if a.command == 'eval':
        out = r.evaluate(idx, ROUTES + (('embedding',) if a.neural else ()), a.k, a.suite)
    elif a.command == 'verify':
        out = dict(verify(idx.g, a.subject, a.predicate, a.object), kg_release=idx.data['kg_release'],
                   kg_sha256=idx.data['kg_sha256'])
    else:
        out = idx.evidence(a.query, a.route, a.k)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
