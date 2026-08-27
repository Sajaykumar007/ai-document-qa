# AI Document Q&A Chatbot

A beginner-friendly RAG (Retrieval-Augmented Generation) application that allows users to upload a PDF and ask questions about its content using an LLM.

## Features
- Upload and parse PDF documents.
- Semantic search using FAISS and OpenAI Embeddings.
- Chat interface with source tracking.
- Strict context-based answering to prevent hallucinations.

## Setup
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Add your OpenAI API key to `.env`.
4. Run the app: `streamlit run app.py`