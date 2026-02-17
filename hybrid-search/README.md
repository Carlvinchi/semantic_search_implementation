# Hybrid Search

Combines semantic and key-word based search techniques for information retrieval.

### During ingetion:
1. Computes dense embeddings for capturing the meaning of words/sentences in a document.
2. Computes sparse embeddings for the ability to query exact words and phrases in a document.
3. Save them to vector db


### During retrieval:
1. Computes dense embeddings of the query
2. Computes sparse embeddings of the query
3. Make a query using both embeddings
4. The results from querying dense and sparse embeddings are fused together using known fusion functions such as
reciprocal rank fusion and distribution based score fusion.


### Setup Instructions

Install and run Qdrant via docker with the following commands docker 

docker pull qdrant/qdrant
docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant -d

To run the sample code
1. pip install -r requirements.txt
2. run python3 ingest.py to index the dataset
3. run python3 server.py start webserver
4. navigate to http://localhost:2026/docs to test it

### Source [Qdrant](https://qdrant.tech/documentation/beginner-tutorials/hybrid-search-fastembed/)

By ~ Carlvinchi