# PostgreSQL Local RAG Architecture Notes

## Why PostgreSQL for RAG?

PostgreSQL is well suited for Retrieval-Augmented Generation (RAG) because it lets you keep
structured metadata, raw document chunks, full-text search indexes, and vector embeddings
inside a single ACID-compliant database.

### Hybrid Search with Reciprocal Rank Fusion (RRF)

Dense vector search using `pgvector` excels at semantic similarity (paraphrases, concepts,
synonyms), while PostgreSQL's built-in `tsvector` full-text search excels at exact terms,
acronyms, error codes, and proper nouns.

Combining both ranked lists with Reciprocal Rank Fusion (RRF):

    RRF_score(d) = w_vec / (k + rank_vec(d)) + w_kw / (k + rank_kw(d))

produces higher retrieval accuracy than either method alone without requiring careful score
normalization between cosine similarity and BM25/ts_rank scores.

## Indexing Strategy

- **HNSW Index (`vector_cosine_ops`)**: Provides fast approximate nearest-neighbor search with
  strong recall and does not require a training step before inserting rows.
- **GIN Index (`tsvector`)**: Accelerates `websearch_to_tsquery` full-text lookups.
- **Content Hashing**: Storing a SHA-256 hash per document allows idempotent re-ingestion so
  unchanged files are skipped automatically.
