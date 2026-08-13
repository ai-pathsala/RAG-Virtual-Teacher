"""
engine.py — RAG engine for the Virtual Teacher app.

Responsibilities:
- Load a document (PDF or TXT) uploaded by the user
- Split it into overlapping chunks
- Embed chunks with a local, free HuggingFace sentence-transformer model
- Store embeddings in a FAISS index (in-memory, per-session)
- Retrieve the most relevant chunks for a given query
"""

import io
import re
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


class RAGEngine:
    def __init__(self, embed_model_name: str = "all-MiniLM-L6-v2"):
        # Loaded once, reused for every embedding call (fast, free, runs locally/offline)
        self.embedder = SentenceTransformer(embed_model_name)
        self.index = None
        self.chunks = []  # parallel list: chunks[i] <-> vector at index i

    # ---------- Document loading ----------

    def load_document(self, file_bytes: bytes, filename: str) -> str:
        """Extract raw text from an uploaded PDF or TXT file."""
        if filename.lower().endswith(".pdf"):
            reader = PdfReader(io.BytesIO(file_bytes))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            text = file_bytes.decode("utf-8", errors="ignore")
        return self._clean_text(text)

    @staticmethod
    def _clean_text(text: str) -> str:
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    # ---------- Chunking ----------

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150):
        """Simple sliding-window chunker (character-based, good enough for study material)."""
        chunks = []
        start = 0
        n = len(text)
        while start < n:
            end = min(start + chunk_size, n)
            chunks.append(text[start:end])
            start += chunk_size - overlap
        return [c.strip() for c in chunks if c.strip()]

    # ---------- Indexing ----------

    def build_index(self, text: str):
        """Chunk the document and build a fresh FAISS index from it."""
        self.chunks = self.chunk_text(text)
        vectors = self.embedder.encode(self.chunks, normalize_embeddings=True)
        vectors = np.array(vectors, dtype="float32")

        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # cosine similarity via normalized inner product
        self.index.add(vectors)
        return len(self.chunks)

    # ---------- Retrieval ----------

    def retrieve(self, query: str, k: int = 4):
        """Return the top-k most relevant chunks for a query."""
        if self.index is None or not self.chunks:
            return []
        q_vec = self.embedder.encode([query], normalize_embeddings=True)
        q_vec = np.array(q_vec, dtype="float32")
        k = min(k, len(self.chunks))
        scores, idxs = self.index.search(q_vec, k)
        return [self.chunks[i] for i in idxs[0] if i != -1]

    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0
