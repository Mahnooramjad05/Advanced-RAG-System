from rank_bm25 import BM25Okapi
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from typing import List, Dict, Any

class HybridRetriever:
    def __init__(self, documents: List[str], embeddings=None):
        self.documents = documents
        self.embeddings = embeddings or OpenAIEmbeddings()
        
        # Initialize Sparse (BM25)
        tokenized_docs = [doc.split(" ") for doc in documents]
        self.sparse_retriever = BM25Okapi(tokenized_docs)
        
        # Initialize Dense (FAISS)
        self.dense_retriever = FAISS.from_texts(documents, self.embeddings)

    def retrieve(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        # 1. Sparse Scores
        tokenized_query = query.split(" ")
        sparse_scores = self.sparse_retriever.get_scores(tokenized_query)
        
        # 2. Dense Scores
        dense_results = self.dense_retriever.similarity_search_with_relevance_scores(query, k=k*2)
        
        # 3. Hybrid Fusion (Reciprocal Rank Fusion - RRF)
        # RRF = sum(1 / (k + rank))
        rrf_scores = {}
        constant = 60 # Standard constant for RRF
        
        # Sparse Ranking
        sparse_ranked = sorted(range(len(sparse_scores)), key=lambda i: sparse_scores[i], reverse=True)
        for rank, idx in enumerate(sparse_ranked[:k*2]):
            doc = self.documents[idx]
            rrf_scores[doc] = rrf_scores.get(doc, 0) + (1.0 / (constant + rank + 1))
            
        # Dense Ranking
        for rank, (doc_obj, score) in enumerate(dense_results):
            doc = doc_obj.page_content
            rrf_scores[doc] = rrf_scores.get(doc, 0) + (1.0 / (constant + rank + 1))
            
        # Final Sort
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [{"content": doc, "score": score} for doc, score in sorted_docs[:k]]
