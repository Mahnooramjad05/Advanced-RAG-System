from sentence_transformers import CrossEncoder
from typing import List, Dict, Any

class CrossEncoderReranker:
    def __init__(self, model_name: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, results: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        if not results:
            return []
            
        # Pair query with each document content
        pairs = [[query, res['content']] for res in results]
        
        # Cross-encoder scoring (higher is better)
        scores = self.model.predict(pairs)
        
        # Combine and sort results
        for res, score in zip(results, scores):
            res['rerank_score'] = score
            
        # Sort and take top_k
        reranked = sorted(results, key=lambda x: x['rerank_score'], reverse=True)
        return reranked[:top_k]
