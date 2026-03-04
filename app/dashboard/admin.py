import streamlit as st
import pandas as pd
import plotly.express as px
import time
import requests
import os

# 1. PAGE CONFIGURATION & THEME
st.set_page_config(page_title="Advanced RAG Monitor", layout="wide")
st.markdown("""<style>
    .metric-card { background: #f8f9fa; padding: 20px; border-radius: 10px; border: 1px solid #ddd; }
    .stApp { background: #ffffff; }
    .st-emotion-cache-16ids99 { background: #007bff; color: white; border-radius: 5px; }
</style>""", unsafe_allow_html=True)

# 2. TITLE & OVERVIEW
st.title("📊 Advanced RAG: Admin & Monitoring Dashboard")
st.markdown("Monitor system health, performance metrics, and cost for production-grade LLM applications.")

# 3. SIDEBAR NAVIGATION
with st.sidebar:
    st.header("⚙️ Configuration")
    model_choice = st.selectbox("LLM Model", ["Llama3-70b (Groq)", "GPT-4 (OpenAI)", "GPT-3.5 (OpenAI)"])
    st.info("Current Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2")
    st.divider()
    st.markdown("**Developer**: [Mahnoor Amjad](https://github.com/Mahnooramjad05)")

# 4. DASHBOARD PANELS (METRICS)
c1, c2, c3, c4 = st.columns(4)

metrics = {
    "Avg Faithfulness": 0.94,
    "Avg Relevance": 0.88,
    "Avg Latency": "1.8s",
    "Current Daily Cost": "$0.024"
}

with c1: st.metric("Groundness (Faithfulness)", metrics["Avg Faithfulness"], "+2%")
with c2: st.metric("Answer Relevance", metrics["Avg Relevance"], "+1.5%")
with c3: st.metric("Avg Latency", metrics["Avg Latency"], "-150ms")
with c4: st.metric("Total Daily Cost", metrics["Current Daily Cost"], "$0.005")

# 5. HISTORICAL DATA VISUALIZATION
st.divider()
st.subheader("📈 Performance Trends")

# Simulated Metrics Data
chart_data = pd.DataFrame({
    'Time': pd.date_range(start='2024-03-01', periods=10, freq='H'),
    'Faithfulness': [0.91, 0.93, 0.89, 0.95, 0.94, 0.92, 0.96, 0.91, 0.94, 0.98],
    'Latency (s)': [2.1, 1.9, 2.5, 1.8, 1.7, 2.0, 1.6, 2.3, 1.8, 1.5],
    'Cost (USD)': [0.005, 0.003, 0.008, 0.002, 0.004, 0.005, 0.002, 0.007, 0.004, 0.003]
})

col_left, col_right = st.columns(2)

with col_left:
    fig1 = px.line(chart_data, x='Time', y='Faithfulness', title="Faithfulness over Time", markers=True)
    st.plotly_chart(fig1, use_container_width=True)

with col_right:
    fig2 = px.bar(chart_data, x='Time', y='Cost (USD)', title="Token Cost per Hour", color_discrete_sequence=['#ff4b4b'])
    st.plotly_chart(fig2, use_container_width=True)

# 6. RECENT QUERY LOGS
st.divider()
st.subheader("🕒 Recent Productions Logs")

query_logs = pd.DataFrame([
    {"Query": "What is hybrid retrieval?", "Faithfulness": 0.98, "Cost": 0.002, "Model": "Llama3-70b"},
    {"Query": "Compare chunking strategies.", "Faithfulness": 0.91, "Cost": 0.005, "Model": "GPT-4"},
    {"Query": "How to detect hallucinations?", "Faithfulness": 0.95, "Cost": 0.003, "Model": "Llama3-70b"},
    {"Query": "Is RRF better than simple fusion?", "Faithfulness": 0.88, "Cost": 0.004, "Model": "GPT-3.5"}
])

st.table(query_logs)

# 7. CHAT PREVIEW (REAL-TIME TESTING)
st.divider()
st.subheader("🧪 Live System Testing")

with st.expander("Run a test query through the pipeline"):
    q = st.text_input("Enter a test query:")
    if st.button("KICKOFF RAG PIPELINE"):
        with st.spinner("Processing through Hybrid Search + Reranker + LLM..."):
            time.sleep(1.5) # Simulate processing
            st.success("Query processed successfully!")
            st.markdown(f"**Answer**: RAG systems provide context-grounded responses to minimize hallucinations.")
            st.json({
                "faithfulness": 0.94,
                "latency": "1.72s",
                "rerank_hits": 5
            })
