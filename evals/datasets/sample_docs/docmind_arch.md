# DocMind AI Architecture Notes

## Vector & Metadata Storage
DocMind AI uses FAISS `IndexIDMap2(IndexFlatIP)` with L2-normalized vectors for exact cosine similarity. Chunk text and metadata live in PostgreSQL (`chunks.id` BIGSERIAL), avoiding unsafe pickle-based document stores.

## Hybrid Retrieval & Reranking
Queries execute dense FAISS search and sparse BM25 search in parallel, fuse results with Reciprocal Rank Fusion (`k0 = 60`), and rerank the top candidates locally using FlashRank (`ms-marco-MiniLM-L-12-v2`).
