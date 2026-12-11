"""Local evidence API for Session 10 to consume; no generator and no external writes."""
import logging
from time import perf_counter

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from shop_model import graph_retrieval as gr

app = FastAPI(title='Shop evidence retrieval', version='0.12.0')
logger = logging.getLogger('uvicorn.error')


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    route: str = 'hybrid'
    k: int = Field(default=3, ge=1, le=10)


class Claim(BaseModel):
    subject: str = Field(max_length=200)
    predicate: str = Field(max_length=30)
    object: str = Field(max_length=200)


def index():
    # For this small lab, reload and check freshness for every request. Not a production index server.
    try:
        return gr.GraphIndex()
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get('/ready')
def ready():
    idx = index()
    return {'ready': True, 'kg_release': idx.data['kg_release'], 'kg_sha256': idx.data['kg_sha256'],
            'corpus_sha256': idx.data['corpus_sha256'], 'aliases_sha256': idx.alias_sha}


@app.post('/retrieve')
def retrieve(q: Query):
    if q.route not in gr.ROUTES:
        raise HTTPException(status_code=422, detail='Unsupported retrieval route')
    start = perf_counter()
    result = index().evidence(q.query, q.route, q.k)
    logger.info('retrieval route=%s release=%s count=%d ms=%.1f', q.route, result['kg_release'],
                len(result['evidence']), (perf_counter() - start) * 1000)
    return result


@app.post('/verify')
def verify(claim: Claim):
    idx = index()
    try:
        result = gr.verify(idx.g, claim.subject, claim.predicate, claim.object)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return dict(result, kg_release=idx.data['kg_release'], kg_sha256=idx.data['kg_sha256'])
