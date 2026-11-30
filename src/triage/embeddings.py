"""Optional sentence-embedding featurizer (all-MiniLM-L6-v2) used for model comparison."""

from __future__ import annotations

from sklearn.base import BaseEstimator, TransformerMixin


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size

    def _encoder(self):
        if not hasattr(self, "_model"):
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self._encoder().encode(list(X), batch_size=self.batch_size, normalize_embeddings=True)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_model", None)
        return state
