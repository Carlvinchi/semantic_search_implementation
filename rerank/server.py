from fastapi import FastAPI
from retriever import Retriver

app = FastAPI(title="Hybrid Search with Reranking")

smart_retirever = Retriver("rerank")


@app.get("/api/search")
async def rerank_retriver(user_query: str):
    result = smart_retirever.search(user_query)

    return {"result": result}

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app=app, host="0.0.0.0", port=2027)

