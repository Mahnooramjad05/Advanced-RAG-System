# 📘 Advanced RAG System: Evaluation & Monitoring Framework

*A Production-Grade LLM Application Blueprint for High-Precision Information Retrieval*

---

## 🎯 Project Overview

This is an end-to-end, production-ready **Retrieval-Augmented Generation (RAG)** system designed to solve the challenges of grounding, hallucination, and system observability. Unlike basic RAG tutorials, this framework implements **Hybrid Search (BM25 + Semantic)**, **Cross-Encoder Reranking**, and an automated **Evaluation & Monitoring** pipeline to ensure enterprise-grade reliability.

### 🌟 Key Proof-Points
- **Hybrid Retrieval**: Combines sparse (BM25) and dense (FAISS) search using **Reciprocal Rank Fusion (RRF)**.
- **Reranking Intelligence**: Employs **Cross-Encoders** to refine the top-k results, drastically improving answer precision.
- **Hallucination Detection**: Built-in modules to measure **Faithfulness** and **Groundedness**.
- **Admin Dashboard**: Real-time monitoring of costs, latency, and evaluation scores using Streamlit.
- **Production MLOps**: Experiment tracking and performance benchmarking ready.

---

## 🔷 System Architecture

```text
User Query
    ↓
API Layer (FastAPI)
    ↓
Retriever Engine
    ├── BM25 Index (Sparse Precision)
    ├── FAISS Vector Store (Dense Semantics)
    └── RRF Fusion Layer (Optimal Combination)
    ↓
Cross-Encoder Reranker
    ↓
LLM Generator (Groq Llama 3 / GPT-4)
    ↓
Evaluation Framework (Faithfulness, Relevance checks)
    ↓
Response + Monitoring Logs
    ↓
Admin Dashboard (Real-time tracking)
```

---

## 🛠️ Tech Stack & Architecture

- **Retrieval Engine**: `rank_bm25`, `FAISS`, `OpenAI Embeddings`.
- **Reranker Model**: `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **LLM Layer**: `Groq (Llama 3-70b)` for high-speed inference, `OpenAI (GPT-4)` fallback.
- **Monitoring & API**: `FastAPI`, `Streamlit`, `Plotly`, `Pydantic`.
- **DevOps**: `Docker`, `Docker Compose`.

---

## 📁 Repository Structure

```text
advanced-rag-system/
├── src/
│   ├── ingestion/      # Complex chunking & normalization logic
│   ├── retriever/      # Hybrid Search (BM25 + Dense)
│   ├── reranker/       # Cross-Encoder refining
│   ├── generator/      # LLM orchestration & structured prompting
│   └── evaluation/     # Metrics (Faithfulness, Relevance, Hallucination)
├── app/
│   ├── api/            # FastAPI Endpoint service
│   └── dashboard/      # Streamlit Admin & Monitoring UI
├── configs/            # Pipeline configurations
├── docker-compose.yml  # Multi-service deployment orchestration
├── requirements.txt
└── README.md
```

---

## ⚙️ Quick Start

### 1. Installation
```bash
git clone https://github.com/Mahnooramjad05/Advanced-RAG-System.git
cd Advanced-RAG-System
pip install -r requirements.txt
```

### 2. Configure Environment
Create a `.env` file from the example:
```bash
cp .env.example .env
# Fill in your OPENAI_API_KEY and GROQ_API_KEY
```

### 3. Start the Pipeline
Launch both the API and the Monitoring Dashboard via Docker:
```bash
docker-compose up --build
```

### 4. Access Points
- **REST API**: `http://localhost:8000/docs`
- **Monitoring Dashboard**: `http://localhost:8501`

---

## 📊 Evaluation Metrics
This project implements the **RAG Triad** of metrics to measure system success:
1.  **Faithfulness**: Is the answer completely grounded in the retrieved context? (Hallucination check)
2.  **Answer Relevance**: Does the generated answer directly address the user's query?
3.  **Context Precision**: Were the retrieved documents useful for generating the answer?

---

## 📄 License
This blueprint is open-source under the **MIT License**.

---
Developed for the AI Engineering community with ❤️ by [Mahnoor Amjad](https://github.com/Mahnooramjad05).
