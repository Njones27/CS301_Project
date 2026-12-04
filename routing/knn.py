"""Frozen sentence embeddings and intent routers; no test-set evaluation here."""
from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression

from routing.data import ROOT, clean_text

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
K_GRID = (1, 3, 5, 7)
C_GRID = (0.1, 1.0, 10.0, 100.0)
EMBEDDING_DIM = 384


def normalized(embeddings):
    """Return finite, unit-length float32 rows; reject undefined cosine vectors."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
        raise ValueError("Embeddings must be a finite two-dimensional matrix.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Zero embeddings have no cosine similarity.")
    return matrix / norms


class FrozenEncoder:
    """Lazy, pinned encoder with a content-addressed disk cache (no labels)."""

    def __init__(self, cache_dir=ROOT / "data/cache/embeddings", device="cpu", batch_size=64, use_cache=True):
        self.cache_dir = Path(cache_dir)
        self.device = device
        self.batch_size = batch_size
        self.use_cache = use_cache
        self._model = None

    @property
    def signature(self):
        return {
            "model": MODEL_NAME, "revision": MODEL_REVISION, "dimension": EMBEDDING_DIM,
            "max_seq_length": 256, "normalized": True, "cleaning": "collapse_whitespace_v1",
            "device": self.device,
            "packages": {name: version(name) for name in (
                "sentence-transformers", "transformers", "torch", "numpy",
            )},
        }

    def load(self):
        """Load the frozen model eagerly, without encoding inputs or using the cache."""
        self._load_model()
        return self

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                MODEL_NAME, revision=MODEL_REVISION, device=self.device,
                cache_folder=str(self.cache_dir.parent / "models"), trust_remote_code=False,
            )
            self._model.max_seq_length = 256
            self._model.eval()
            for parameter in self._model.parameters():
                parameter.requires_grad_(False)
        return self._model

    def encode(self, texts):
        texts = [clean_text(text) for text in texts]
        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        identity = json.dumps({"encoder": self.signature, "texts": texts}, sort_keys=True)
        key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.npz"
        if self.use_cache and path.exists():
            with np.load(path, allow_pickle=False) as cached:
                matrix = cached["embeddings"]
                if str(cached["key"].item()) != key:
                    raise ValueError(f"Embedding cache identity mismatch: {path}")
                if matrix.shape != (len(texts), EMBEDDING_DIM):
                    raise ValueError(f"Embedding cache shape mismatch: {path}")
                if not np.isfinite(matrix).all() or not np.allclose(
                    np.linalg.norm(matrix, axis=1), 1, atol=1e-5,
                ):
                    raise ValueError(f"Invalid normalized embeddings in {path}")
                return matrix
        matrix = normalized(self._load_model().encode(
            texts, batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=len(texts) > self.batch_size,
        ))
        if matrix.shape != (len(texts), EMBEDDING_DIM):
            raise ValueError("Unexpected encoder output shape.")
        if not self.use_cache:
            return matrix
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Readers see either the complete cache or no cache, even during concurrent runs.
        with NamedTemporaryFile(dir=self.cache_dir, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, embeddings=matrix, key=np.array(key))
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return matrix


class NearestNeighborRouter:
    """Cosine neighbors; each label receives the sum of positive similarities.

    Voting ties go to the alphabetically first label. If all neighbor similarities
    are nonpositive, use the nearest label. Equal similarities retain fitting order.
    """

    def __init__(self, k=1, encoder=None, query_batch_size=128):
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer.")
        if not isinstance(query_batch_size, int) or query_batch_size < 1:
            raise ValueError("query_batch_size must be a positive integer.")
        self.k = k
        self.encoder = encoder if encoder is not None else FrozenEncoder()
        self.query_batch_size = query_batch_size

    def fit(self, texts, labels):
        texts = list(texts)
        return self.fit_embeddings(self.encoder.encode(texts), labels, texts=texts)

    def fit_embeddings(self, embeddings, labels, *, texts=None, ids=None):
        matrix = normalized(embeddings)
        labels = list(labels)
        if len(matrix) != len(labels) or len(labels) < self.k:
            raise ValueError("Need one label per embedding and at least k fitting examples.")
        if any(not isinstance(label, str) or not label for label in labels):
            raise ValueError("Intent labels must be nonempty strings.")
        texts = [None] * len(labels) if texts is None else list(texts)
        ids = list(range(len(labels))) if ids is None else list(ids)
        if len(texts) != len(labels) or len(ids) != len(labels):
            raise ValueError("Texts and ids must match the fitting rows.")
        self.embeddings_ = matrix
        self.labels_ = np.array(labels)
        self.texts_ = texts
        self.ids_ = ids
        self.classes_ = np.unique(self.labels_)
        return self

    def _queries(self, embeddings):
        if not hasattr(self, "embeddings_"):
            raise NotFittedError("Fit the router before predicting.")
        queries = normalized(embeddings)
        if queries.shape[1] != self.embeddings_.shape[1]:
            raise ValueError("Query and fitting embedding dimensions differ.")
        return queries

    def neighbors_embeddings(self, embeddings, n_neighbors=None):
        queries = self._queries(embeddings)
        count = self.k if n_neighbors is None else n_neighbors
        if not isinstance(count, int) or not 1 <= count <= len(self.labels_):
            raise ValueError("n_neighbors must be between 1 and the fitting-set size.")
        all_indices, all_scores = [], []
        for start in range(0, len(queries), self.query_batch_size):
            similarities = queries[start:start + self.query_batch_size] @ self.embeddings_.T
            indices = np.argsort(-similarities, axis=1, kind="stable")[:, :count]
            all_indices.append(indices)
            all_scores.append(np.take_along_axis(similarities, indices, axis=1))
        if not all_indices:
            return np.empty((0, count), dtype=int), np.empty((0, count), dtype=np.float32)
        return np.concatenate(all_indices), np.concatenate(all_scores)

    def vote(self, indices, similarities):
        """Vote from precomputed neighbors, also used to compare the fixed k grid."""
        predictions = []
        for neighbors, scores in zip(indices, similarities):
            weights = np.maximum(scores, 0)
            if not weights.any():
                predictions.append(str(self.labels_[neighbors[0]]))
                continue
            votes = {}
            for index, weight in zip(neighbors, weights):
                label = str(self.labels_[index])
                votes[label] = votes.get(label, 0.0) + float(weight)
            predictions.append(min(votes, key=lambda label: (-votes[label], label)))
        return predictions

    def predict_embeddings(self, embeddings):
        return self.vote(*self.neighbors_embeddings(embeddings))

    def predict(self, texts):
        return self.predict_embeddings(self.encoder.encode(texts))

    def explain(self, texts, n_neighbors=3):
        texts = list(texts)
        embeddings = self.encoder.encode(texts)
        predictions = self.predict_embeddings(embeddings)
        indices, scores = self.neighbors_embeddings(embeddings, n_neighbors)
        return [{
            "message": text, "prediction": prediction,
            "neighbors": [{
                "id": int(self.ids_[index]), "text": self.texts_[index],
                "label": str(self.labels_[index]), "cosine_similarity": float(score),
            } for index, score in zip(neighbors, similarities)],
        } for text, prediction, neighbors, similarities in zip(texts, predictions, indices, scores)]


class EmbeddingLogisticRouter:
    """Backup classifier on the same frozen, normalized embeddings."""

    def __init__(self, C=1.0, encoder=None):
        if C <= 0:
            raise ValueError("C must be positive.")
        self.C = C
        self.encoder = encoder if encoder is not None else FrozenEncoder()

    def fit(self, texts, labels):
        return self.fit_embeddings(self.encoder.encode(texts), labels)

    def fit_embeddings(self, embeddings, labels):
        self.model_ = LogisticRegression(C=self.C, max_iter=2000, random_state=301)
        self.model_.fit(normalized(embeddings), list(labels))
        return self

    def predict_embeddings(self, embeddings):
        if not hasattr(self, "model_"):
            raise NotFittedError("Fit the router before predicting.")
        matrix = normalized(embeddings)
        if len(matrix) == 0:
            return []
        return self.model_.predict(matrix).tolist()

    def predict(self, texts):
        return self.predict_embeddings(self.encoder.encode(texts))
