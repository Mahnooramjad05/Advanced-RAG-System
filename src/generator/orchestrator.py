from src.retriever.hybrid_search import HybridRetriever
from src.reranker.cross_encoder import CrossEncoderReranker
from src.evaluation.metrics import RAGEvaluator
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from typing import List, Dict, Any, Optional
import time
import os

class RAGOrchestrator:
    def __init__(self, documents: List[str], use_groq: bool = True):
        # 1. Initialize Components
        self.retriever = HybridRetriever(documents=documents)
        self.reranker = CrossEncoderReranker()
        self.evaluator = RAGEvaluator()
        
        # 2. Configure LLM (Groq for speed, OpenAI as fallback)
        if use_groq:
            self.llm = ChatGroq(model_name="Llama3-70b-8192", temperature=0.1)
        else:
            self.llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.1)
            
        self.system_prompt = """
        You are a professional AI Assistant. Answer strictly using the context provided below.
        If you don't know the answer, say "The provided context does not contain this information." 
        Do not make up facts.

        Context: 
        {context}

        Question:
        {question}
        """

    def process_query(self, query: str) -> Dict[str, Any]:
        start_time = time.time()
        
        # STEP 1: Hybrid Retrieval
        initial_results = self.retriever.retrieve(query, k=10)
        
        # STEP 2: Cross-Encoder Reranking
        reranked_results = self.reranker.rerank(query, initial_results, top_k=3)
        
        # STEP 3: Context Preparation
        context_text = "\n---\n".join([res['content'] for res in reranked_results])
        
        # STEP 4: LLM Generation
        prompt = self.system_prompt.format(context=context_text, question=query)
        response = self.llm.invoke(prompt)
        answer = response.content
        
        # STEP 5: Evaluation & Hallucination Detection
        faithfulness = self.evaluator.evaluate_faithfulness(answer, context_text)
        relevance = self.evaluator.evaluate_relevance(query, answer)
        
        # STEP 6: Cost Tracking (Approximate tokens)
        latency = time.time() - start_time
        cost = self.evaluator.calculate_cost(len(prompt)//4, len(answer)//4, "gpt-3.5-turbo")
        
        return {
            "answer": answer,
            "context": context_text,
            "metrics": {
                "faithfulness": round(faithfulness, 3),
                "relevance": round(relevance, 3),
                "latency_sec": round(latency, 2),
                "cost_usd": round(cost, 6)
            },
            "source_count": len(reranked_results)
        }
