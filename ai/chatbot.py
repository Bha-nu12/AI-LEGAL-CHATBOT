import os
import pickle
from typing import List, Tuple

from sentence_transformers import SentenceTransformer
import numpy as np

try:
    import faiss
except Exception:
    faiss = None

from models.vector_store import VectorStore
from utils.text_processing import chunk_text

# Optional OpenAI
import openai
from transformers import pipeline


class Chatbot:
    def __init__(self, embed_model: str = "all-MiniLM-L6-v2", index_path: str = "data/vector_store"):
        self.embed_model_name = embed_model
        self.embedder = SentenceTransformer(self.embed_model_name)
        self.index_path = index_path
        self.vs = VectorStore(index_path)

        # Load OpenAI key if available
        self.openai_key = os.getenv("OPENAI_API_KEY")
        if self.openai_key:
            openai.api_key = self.openai_key

        # Local generator pipeline (lazy)
        self.generator = None

    def ingest_documents(self, source_dir: str) -> int:
        """
        Walk a directory and ingest all .md/.txt files into the vector store.
        Returns number of files processed.
        """
        files = []
        for root, _, filenames in os.walk(source_dir):
            for fn in filenames:
                if fn.lower().endswith((".md", ".txt")):
                    files.append(os.path.join(root, fn))

        for path in files:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            chunks = chunk_text(text)
            embeddings = self.embedder.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
            self.vs.add_documents(chunks, embeddings, [path] * len(chunks))

        self.vs.save()
        return len(files)

    def _ensure_generator(self):
        if self.openai_key:
            return
        if self.generator is None:
            model_name = os.getenv("GEN_MODEL", "google/flan-t5-small")
            self.generator = pipeline("text2text-generation", model=model_name, device=-1)

    def _generate(self, prompt: str) -> str:
        if self.openai_key:
            # Use ChatCompletion with a simple system prompt
            messages = [
                {"role": "system", "content": "You are a helpful legal assistant. Answer concisely and cite sources when available."},
                {"role": "user", "content": prompt},
            ]
            resp = openai.ChatCompletion.create(model="gpt-3.5-turbo", messages=messages, max_tokens=512)
            return resp["choices"][0]["message"]["content"].strip()
        else:
            self._ensure_generator()
            out = self.generator(prompt, max_length=512, do_sample=False)
            return out[0]["generated_text"].strip()

    def query(self, question: str, top_k: int = 4) -> Tuple[str, List[dict]]:
        """
        Query the vector store, build a prompt with retrieved contexts, and generate an answer.
        Returns (answer, sources_list).
        """
        if not self.vs.exists():
            raise RuntimeError("Vector store not found. Run ingestion first.")

        q_vec = self.embedder.encode([question], convert_to_numpy=True)
        results = self.vs.search(q_vec[0], top_k=top_k)

        contexts = []
        sources = []
        for score, doc, meta in results:
            contexts.append(f"[Source: {meta.get('source')}]\n{doc}")
            sources.append({"source": meta.get("source"), "score": float(score)})

        prompt = "You are a helpful legal assistant. Use the provided context to answer the question. If the context isn't sufficient, say you don't know and suggest next steps. Cite sources inline.\n\n"
        prompt += "Context:\n" + "\n---\n".join(contexts)
        prompt += "\n\nQuestion:\n" + question + "\n\nAnswer:"

        answer = self._generate(prompt)
        return answer, sources
