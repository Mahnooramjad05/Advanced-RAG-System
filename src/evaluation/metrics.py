from sklearn.metrics.pairwise import cosine_similarity
from langchain_openai import OpenAIEmbeddings
from typing import List, Dict, Any

class RAGEvaluator:
    def __init__(self, embeddings=None):
        self.embeddings = embeddings or OpenAIEmbeddings()

    def evaluate_faithfulness(self, answer: str, context: str) -> float:
        # 1. Faithfulness Score: Is it grounded in the context?
        # A simple embedding similarity is a placeholder (In production, use LLM-as-a-judge)
        answer_vec = self.embeddings.embed_query(answer)
        context_vec = self.embeddings.embed_query(context)
        
        from numpy import dot
        from numpy.linalg import norm
        
        similarity = dot(answer_vec, context_vec)/(norm(answer_vec)*norm(context_vec))
        return float(similarity)

    def evaluate_relevance(self, query: str, answer: str) -> float:
        # 2. Answer Relevance Score: Does it actually answer the query?
        q_vec = self.embeddings.embed_query(query)
        a_vec = self.embeddings.embed_query(answer)
        
        from numpy import dot
        from numpy.linalg import norm
        
        similarity = dot(q_vec, a_vec)/(norm(q_vec)*norm(a_vec))
        return float(similarity)

    def calculate_cost(self, prompt_tokens: int, completion_tokens: int, model_name: str) -> float:
        # 3. Simple Token Cost Tracking (e.g., GPT-4 prices)
        rates = {
            "gpt-4": {"input": 0.03/1000, "output": 0.06/1000},
            "gpt-3.5-turbo": {"input": 0.0005/1000, "output": 0.0015/1000}
        }
        
        m_rate = rates.get(model_name, rates["gpt-3.5-turbo"])
        cost = (prompt_tokens * m_rate["input"]) + (completion_tokens * m_rate["output"])
        return float(cost)
