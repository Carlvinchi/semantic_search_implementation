from fastapi import FastAPI

from retriever import Retriever

app = FastAPI(title="Hybrid Search in RAG")

hybrid_search = Retriever(collection_name="startups")

@app.get("/api/search")
async def get_results(q:str):
    data = hybrid_search.search(query_text= q)

    return {"result": data}

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app=app, host="0.0.0.0", port=2026)