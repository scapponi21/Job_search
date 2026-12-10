"""Embedding abstraction and local CPU BGE implementation via fastembed."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Protocol for text embedding backends returning L2-normalized vectors."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of texts into an L2-normalized (N, D) float32 array."""
        ...


class FastEmbedBGE:
    """Lazy-loaded local CPU BGE embedder backed by fastembed (ONNX Runtime)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model: object | None = None

    def _get_model(self) -> object:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts and return L2-normalized float32 vectors."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._get_model()
        vectors = np.asarray(list(model.embed(texts)), dtype=np.float32)  # type: ignore[attr-defined]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return vectors / norms
