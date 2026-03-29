# Exploring Semantic Search, Hybrid Search, and Reranking

This repository contains sample code for demonstrating modern retrieval techniques used in RAG (Retrieval-Augmented Generation) systems. It explores the transition from simple semantic search to more advanced hybrid search and reranking strategies.

## Core Concepts & Techniques

### 1. Semantic Search (Dense Retrieval)
Traditional keyword search (lexical search) often fails to capture the intent or context of a query. Semantic search uses **Dense Retrieval** to overcome this.
- **Bi-Encoders**: Models like `sentence-transformers/all-MiniLM-L6-v2` are used to encode both documents and queries into fixed-size dense vectors.
- **Vector Space**: Retrieval is performed by finding the most similar vectors in a high-dimensional space (e.g., using Cosine Similarity).

### 2. Sparse Retrieval
While dense retrieval captures semantics, it can struggle with specific keywords or rare terms. **Sparse Retrieval** excels at exact keyword matching.
- **SPLADE (`Splade_PP_en_v1`)**: A learned sparse embedding technique that expands the document's vocabulary to include related terms, improving keyword-based retrieval.
- **BM25**: A traditional probabilistic ranking function used as a baseline for keyword search.

### 3. Hybrid Search
Hybrid search combines the strengths of both dense and sparse retrieval to provide more robust results.
- **Reciprocal Rank Fusion (RRF)**: A technique used to merge ranked lists from different search methods (dense and sparse) into a single, optimized result set. RRF doesn't require score normalization, making it highly effective for combining disparate search scores.

### 4. Reranking (Late Interaction)
Initial retrieval (even hybrid) can sometimes be imprecise. Reranking adds a second stage to the pipeline to refine the top results.
- **ColBERT (`colbertv2.0`)**: A **Late Interaction** model that keeps token-level embeddings for both queries and documents. Unlike Bi-Encoders which compress the whole text into one vector, ColBERT computes the similarity between *every* query token and *every* document token, leading to much higher precision.
- **Two-Stage Pipeline**:
    1. **Retrieval**: Use hybrid search to find the top $K$ candidates (e.g., top 100).
    2. **Reranking**: Use a more expensive but accurate model (like ColBERT) to re-order those $K$ candidates.

## Project Structure

- `hybrid-search/`: Implements dense + sparse search using `all-MiniLM-L6-v2` and `Splade_PP_en_v1` with RRF.
- `rerank/`: Implements a two-stage pipeline using hybrid search followed by ColBERT reranking.


## How to Run

### Setup
1. Ensure you have Qdrant running locally (e.g., via Docker: `docker run -p 6333:6333 qdrant/qdrant`).
2. Install dependencies: `pip install -r requirements.txt` (in respective directories).

### Ingestion
Navigate to either `hybrid-search` or `rerank` and run the ingestion script:
```bash
python ingest.py
```

### Retrieval
Run the retriever to see the results:
```bash
python retriever.py
```

---
*Based on tutorials from [Qdrant](https://qdrant.tech/documentation/beginner-tutorials/)*

By ~ Carlvinchi