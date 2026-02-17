from qdrant_client import QdrantClient, models

class Retriever():

    DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    SPARSE_MODEL = "prithivida/Splade_PP_en_v1"
    dense_vector_name = "dense"
    sparse_vector_name = "sparse"

    def __init__(self, collection_name):
        
        self.collection_name = collection_name
        self.client = QdrantClient(url="http://localhost:6333")
    

    def search(self, query_text: str):
        search_results = self.client.query_points(
            collection_name= self.collection_name,
            query= models.FusionQuery(
                fusion=models.Fusion.RRF # we are using reciprocal rank fusion
            ),
            prefetch=[
                models.Prefetch(
                    query=models.Document(text=query_text, model=self.DENSE_MODEL),
                    using=self.dense_vector_name
                ),
                models.Prefetch(
                    query=models.Document(text=query_text, model=self.SPARSE_MODEL),
                    using=self.sparse_vector_name
                )
            ],
            query_filter=None,
            limit=5
        ).points

        #retrive the text data
        metadata = [point.payload for point in search_results]

        return metadata