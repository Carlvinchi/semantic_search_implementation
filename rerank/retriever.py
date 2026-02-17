from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding, SparseTextEmbedding, LateInteractionTextEmbedding

class Retriver():
    dense_embedding_model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
    bm25_embedding_model = SparseTextEmbedding("Qdrant/bm25")
    late_interaction_embedding_model = LateInteractionTextEmbedding("colbert-ir/colbertv2.0")

    def __init__(self, collection_name):
        self.collection_name = collection_name
        self.client = QdrantClient(url="http://localhost:6333")

    def search(self, query: str):
        #embed the query
        dense_vector = next(self.dense_embedding_model.query_embed(query))
        bm25_vector = next(self.bm25_embedding_model.query_embed(query))
        late_interaction_vector = next(self.late_interaction_embedding_model.query_embed(query))

        #Do ahybrid search
        prefetch = [
            models.Prefetch(
                query=dense_vector,
                using="all-MiniLM-L6-v2",
                limit=20
            ),
            models.Prefetch(
                query=models.SparseVector(**bm25_vector.as_object()),
                using="bm25",
                limit=20
            )
        ]

        #rerank the results using late interaction embeddings
        results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=late_interaction_vector,
            using="colbertv2.0",
            with_payload=True,
            limit=10
        )

        return results
