# AI Legal Chatbot

This repository contains a minimal scaffold for an AI-powered legal chatbot using NLP techniques (embeddings + retrieval-augmented generation).

Features
- FastAPI server with a small web UI
- Document ingestion pipeline that builds a FAISS vector store from plain text/markdown files
- Embeddings via sentence-transformers (default: all-MiniLM-L6-v2)
- Optional generation via OpenAI (if OPENAI_API_KEY is set) or a local Hugging Face text2text model

Quick start
1. Clone the repo
2. Create a virtual environment and install dependencies:

   python -m venv .venv
   source .venv/bin/activate  # or .venv\Scripts\activate on Windows
   pip install -r requirements.txt

3. Ingest documents (example):

   python scripts/ingest.py --source data/

4. Run the server:

   uvicorn app:app --reload

5. Open http://localhost:8000

Environment variables
- OPENAI_API_KEY: (optional) set to use OpenAI's chat completion for generation
- GEN_MODEL: (optional) local model id for Hugging Face pipeline (default: google/flan-t5-small)

Notes
- This is a starting scaffold. For production use consider authentication, better data handling, chunking, rate limiting, and evaluation.
