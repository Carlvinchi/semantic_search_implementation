# Hybrid Search with Reranking

Combines semantic and key-word based search techniques and reranking to further refine search outputs for maximum relevance in information retrieval.

This implementation uses late interaction embeddings for reranking, there are other approaches you can explore on the internet.

### During ingetion:
1. Computes dense embeddings for capturing the meaning of words/sentences in a document.
2. Computes sparse embeddings for the ability to query exact words and phrases in a document.
3. Compute late interaction embeddings for context.
4. Save them to vector db


### During retrieval:
1. Computes dense embeddings of the query
2. Computes sparse embeddings of the query
3. Compute late interaction embeddings for query
4. Make a query using both dense and sparse embeddings
5. The results from querying dense and sparse embeddings are reranked based on thier relevance to the late interaction embeddings of the query. This step allows for deeper, contextual understanding, making sure you get the most precise results.


### Setup Instructions

Install and run Qdrant via docker with the following commands docker 

docker pull qdrant/qdrant
docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant -d

To run the sample code
1. pip install -r requirements.txt
2. run python3 ingest.py to index the dataset
3. run python3 server.py start webserver
4. navigate to http://localhost:2027/docs to test it

### Source [Qdrant](https://qdrant.tech/documentation/advanced-tutorials/reranking-hybrid-search/)

By ~ Carlvinchi