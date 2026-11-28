"""Dense (embedding) retrieval with sentence-embedding models and a dependency-free fallback."""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import snowballstemmer

from ..config import Settings
from ..types import Chunk, Passage
from .base import ranked, tokenize


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def e5_prefixes(model_name: str) -> tuple[str, str]:
    """e5 models were trained with "query: " and "passage: " prefixes and expect them at search time."""
    return ("query: ", "passage: ") if "e5" in model_name.lower() else ("", "")


class Embedder:
    """Wraps a sentence-transformers model; the model is loaded on first use, not on import."""

    def __init__(self, model_name: str | None = None, *, device: str | None = None):
        self.model_name = model_name or Settings().embed_model
        self.query_prefix, self.passage_prefix = e5_prefixes(self.model_name)
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def _encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return l2_normalize(vecs)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts], batch_size=32)

    def encode_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self._encode([self.passage_prefix + t for t in texts], batch_size=batch_size)


class HashingEmbedder(Embedder):
    """Hashed bag of stemmed words: no downloads, deterministic, good enough for tests."""

    def __init__(self, dim: int = 512, lang: str = "en"):
        self.model_name = f"hashing-{dim}"
        self.query_prefix = self.passage_prefix = ""
        self.lang = lang
        self._dim = dim
        self._stemmer = snowballstemmer.stemmer("english" if lang == "en" else "russian")
        self._model = None

    @property
    def dim(self) -> int:
        return self._dim

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self._dim, dtype=np.float32)
        for tok in self._stemmer.stemWords(tokenize(text, self.lang)):
            h = zlib.crc32(tok.encode("utf-8"))
            v[h % self._dim] += 1.0 if (h >> 31) & 1 == 0 else -1.0
        return v

    def _encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return l2_normalize(np.stack([self._vector(t) for t in texts]))


class DenseRetriever:
    """Cosine-similarity search over L2-normalised passage embeddings held in one numpy matrix."""

    name = "dense"

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, embeddings: np.ndarray | None = None):
        self.chunks = chunks
        self.embedder = embedder or Embedder()
        if embeddings is None:
            embeddings = self.embedder.encode_passages([c.text for c in chunks])
        if len(embeddings) != len(chunks):
            raise ValueError(f"{len(embeddings)} embeddings for {len(chunks)} chunks")
        self.embeddings = l2_normalize(embeddings)

    def search(self, query: str, k: int = 10) -> list[Passage]:
        q = self.embedder.encode_queries([query])[0]
        return ranked(self.chunks, self.embeddings @ q, k, self.name)

    def save(self, path: str | Path) -> None:
        """Write ``<path>.npy`` (float32 matrix) and ``<path>.ids.json`` (chunk ids and model name)."""
        stem = Path(path).with_suffix("")
        stem.parent.mkdir(parents=True, exist_ok=True)
        np.save(stem.with_suffix(".npy"), self.embeddings.astype(np.float32))
        meta = {"model": self.embedder.model_name, "dim": int(self.embeddings.shape[1]),
                "ids": [c.id for c in self.chunks]}
        stem.with_suffix(".ids.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, chunks: list[Chunk], embedder: Embedder | None = None) -> "DenseRetriever":
        stem = Path(path).with_suffix("")
        meta = json.loads(stem.with_suffix(".ids.json").read_text(encoding="utf-8"))
        if embedder is None:
            embedder = HashingEmbedder(meta["dim"]) if meta["model"].startswith("hashing-") else Embedder(meta["model"])
        if embedder.model_name != meta["model"]:
            raise ValueError(f"index was built with {meta['model']}, not {embedder.model_name}")
        by_id = {c.id: c for c in chunks}
        missing = [i for i in meta["ids"] if i not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} indexed chunk ids are not in the chunk list, e.g. {missing[0]}")
        embeddings = np.load(stem.with_suffix(".npy"), mmap_mode="r")
        return cls([by_id[i] for i in meta["ids"]], embedder=embedder, embeddings=np.asarray(embeddings))
