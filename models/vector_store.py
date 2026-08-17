import os
import pickle
from typing import List, Tuple

try:
    import faiss
except Exception:
    faiss = None

import numpy as np


class VectorStore:
    """Simple FAISS-backed vector store that also persists metadata.
    Stores:
      - faiss index at {path}.index
      - metadata list at {path}_meta.pkl
    Each metadata entry is a dict with at least 'source'.
    """

    def __init__(self, path_base: str = "data/vector_store"):
        self.path_base = path_base
        self.index = None
        self.metadatas = []
        self._dim = None
        self._loaded = False
        os.makedirs(os.path.dirname(self.path_base), exist_ok=True)
        self._load_if_exists()

    def _load_if_exists(self):
        idx_path = self.path_base + ".index"
        meta_path = self.path_base + "_meta.pkl"
        if os.path.exists(idx_path) and os.path.exists(meta_path):
            if faiss is None:
                raise RuntimeError("faiss is required to load the index")
            self.index = faiss.read_index(idx_path)
            with open(meta_path, "rb") as f:
                self.metadatas = pickle.load(f)
            self._dim = self.index.d
            self._loaded = True

    def exists(self) -> bool:
        return self._loaded

    def add_documents(self, texts: List[str], embeddings: np.ndarray, sources: List[str]):
        if faiss is None:
            raise RuntimeError("faiss is required for vector store")
        n, dim = embeddings.shape
        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)
            self._dim = dim
        # normalize to cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        for i in range(n):
            self.metadatas.append({"source": sources[i]})
        self._loaded = True

    def search(self, query_vec: np.ndarray, top_k: int = 4) -> List[Tuple[float, str, dict]]:
        if self.index is None:
            return []
        q = query_vec.astype('float32')
        faiss.normalize_L2(q)
        D, I = self.index.search(q.reshape(1, -1), top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(self.metadatas):
                continue
            # FAISS stores vectors only; we don't store full text in the index -- in this simple scaffold
            # we assume texts are short/chunks and stored externally. For demo, we will store the text in metadata if needed.
            meta = self.metadatas[idx]
            # If text was stored in metadata (not by default), return it; otherwise return placeholder
            doc_text = meta.get("text", "[document text not stored in metadata]")
            results.append((float(score), doc_text, meta))
        return results

    def save(self):
        if self.index is None:
            return
        idx_path = self.path_base + ".index"
        meta_path = self.path_base + "_meta.pkl"
        faiss.write_index(self.index, idx_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadatas, f)
