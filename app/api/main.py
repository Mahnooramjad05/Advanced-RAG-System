from fastapi import FastAPI, HTTPException, Body
from src.generator.orchestrator import RAGOrchestrator
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uvicorn
import os

app = FastAPI()

# 1. SAMPLE DATA (Mocked Knowledge Base for Demo)
# In production, this would load from a Vector DB (FAISS/Pinecone)
sample_docs = [
    "Retrieval-Augmented Generation (RAG) is a technique that provides LLMs with specific external information.",
    "The core components of RAG are a retriever and a generator.",
    "Hybrid retrieval combines keyword-based search (BM25) with semantic search (Embeddings).",
    "Cross-encoders are used to rerank retrieved documents to improve precision.",
    "RAG systems help minimize hallucinations by grounding LLM responses in real data.",
    "Evaluation metrics for RAG include Faithfulness, Answer Relevance, and Context Recall."
]

# 2. GLOBAL ORCHESTRATOR INSTANCE (Shared between endpoints)
orchestrator = RAGOrchestrator(documents=sample_docs)

# 3. REQUEST & RESPONSE MODELS
class QueryRequest(BaseModel):
    query: str
    user_id: Optional[str] = "anon-user"

class QueryResponse(BaseModel):
    answer: str
    faithfulness_score: float
    relevance_score: float
    cost_usd: float
    latency_sec: float

# 4. API ENDPOINTS
@app.get("/")
def health_check():
    return {"status": "ok", "system": "Advanced RAG Framework"}

@app.post("/query", response_model=QueryResponse)
def get_answer(req: QueryRequest):
    try:
        # Run full RAG pipeline
        result = orchestrator.process_query(req.query)
        
        return QueryResponse(
            answer=result["answer"],
            faithfulness_score=result["metrics"]["faithfulness"],
            relevance_score=result["metrics"]["relevance"],
            cost_usd=result["metrics"]["cost_usd"],
            latency_sec=result["metrics"]["latency_sec"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 5. SERVER RUNNER
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
