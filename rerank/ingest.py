
from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding, SparseTextEmbedding, LateInteractionTextEmbedding
import json
from tqdm import tqdm
from dotenv import load_dotenv
import os

load_dotenv()

def ingest_data():
    #Format our data into documents
    dataset_path = "../startups_demo.json"
    documents = []
    full_data = []
    with open(dataset_path) as docs:
        for line in docs:
            info = json.loads(line)
            
            doc = info["description"]
            documents.append(doc)
            full_data.append(info)


    client = QdrantClient(url="http://localhost:6333")
    collection_name = "reranker"

    #Setup embedding models
    dense_embedding_model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
    bm25_embedding_model = SparseTextEmbedding("Qdrant/bm25")
    late_interaction_embedding_model = LateInteractionTextEmbedding("colbert-ir/colbertv2.0")

    print("Creating embeddings...")
    #Create the embeddings 1
    # dense_embeddings = list(dense_embedding_model.embed(doc for doc in documents))
    # bm25_embeddings = list(bm25_embedding_model.embed(doc for doc in documents))
    # late_interaction_embeddings = list(late_interaction_embedding_model.embed(doc for doc in documents))

    # Create the embeddings 2
    dense_embeddings = list(dense_embedding_model.embed(tqdm(documents[:1000])))
    bm25_embeddings = list(bm25_embedding_model.embed(tqdm(documents[:1000])))
    late_interaction_embeddings = list(late_interaction_embedding_model.embed(tqdm(documents[:1000])))


    #Creating and configuring the vector database
    if not client.collection_exists(collection_name=collection_name):
        
        client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    "all-MiniLM-L6-v2": models.VectorParams(
                        size=len(dense_embeddings[0]),
                        distance=models.Distance.COSINE
                    ),
                    "colbertv2.0": models.VectorParams(
                        size=len(late_interaction_embeddings[0][0]),
                        distance=models.Distance.COSINE,
                        multivector_config=models.MultiVectorConfig(
                            comparator=models.MultiVectorComparator.MAX_SIM
                        ),
                        hnsw_config=models.HnswConfigDiff(m=0) #  Disable HNSW for reranking
                    )
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
                }
            )

    #vector point objects
    points = []
    batch_size = 100
    for idx, (dense_embedding, bm25_embedding, late_interaction_embedding, doc) in enumerate(zip(dense_embeddings, bm25_embeddings, late_interaction_embeddings, full_data[:1000])):
        point = models.PointStruct(
            id=idx,
            vector={
                "all-MiniLM-L6-v2": dense_embedding,
                "bm25": bm25_embedding.as_object(),
                "colbertv2.0": late_interaction_embedding

            },
            payload=doc
        )

        points.append(point)
        
        # Upload in batches to avoid payload size limit
        if len(points) >= batch_size:
            client.upsert(collection_name=collection_name, points=points)
            points = []

    # Upload remaining points
    if points:
        client.upsert(collection_name=collection_name, points=points)
    
    print("Upsert complete")

if __name__ == "__main__":

    ingest_data()
    print("Ingestion Completed")


