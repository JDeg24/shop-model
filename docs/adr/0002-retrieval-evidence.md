# ADR 0002 — Evidence retrieval for the online shop

Status: proposed for classroom discussion.

Context: Release 1.1 describes 85 products, including accepted supplier identities. Product advice lives in text; policy documents need no product entity. A purely symbolic answer cannot supply instructions absent from the graph. Text search can miss an alias or a material hierarchy.

Options: sparse TF-IDF, dense LSA (and optional pretrained text embeddings), graph-only candidate selection, or graph-first retrieval with text fallback. A vector database and general LLM-to-SPARQL translation are unnecessary at this corpus size.

Decision: compare all routes on the same frozen document chunks and relevance judgments. For the prototype, use reviewed aliases and bounded, intent-specific paths to retrieve evidence, and a text fallback when no graph candidate is produced. Return graph and corpus fingerprints and actual source text. Do not generate an answer or silently convert absent facts to false. Keep knowledge release 1.1 unchanged; version the document corpus separately. Rebuild the derived index on change.

Consequences: the graph route is explainable but limited by the schema, linking, hand-written intents and document coverage. The fallback can return irrelevant text; a result is not a verified answer. Graph expansion is only valid for the domain rule it implements. An independent evaluation, unknown-query and multi-entity failure rates, latency at realistic scale, and authoring/maintenance cost could reopen this decision. Session 10 will decide how to use evidence in a generation pipeline and govern that pipeline.
