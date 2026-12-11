"""Optional local neural embeddings; not a dependency of the teaching baseline or CI."""
import json
import urllib.request

import numpy as np
from sklearn.preprocessing import normalize

from shop_model.config import load_config


def embed(texts):
    llm = load_config()['llm']
    model = 'nomic-embed-text'
    request = urllib.request.Request(llm['base_url'].rstrip('/') + '/embeddings',
                                    data=json.dumps({'model': model, 'input': texts}).encode(),
                                    headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=llm['timeout_seconds']) as response:
        data = sorted(json.load(response)['data'], key=lambda row: row['index'])
    if [row['index'] for row in data] != list(range(len(texts))):
        raise ValueError('Embedding endpoint returned missing or duplicate rows.')
    values = np.asarray([row['embedding'] for row in data], dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all() or (np.linalg.norm(values, axis=1) == 0).any():
        raise ValueError('Invalid embedding matrix.')
    return normalize(values)
