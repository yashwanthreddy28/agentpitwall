"""Feature extraction for task-level LLM model routing."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORIES = ["tool_use", "multi_step", "injection", "approval", "refusal"]
DIFFICULTIES = ["easy", "medium", "hard"]


def build_task_record(
    *,
    prompt: str,
    category: str = "tool_use",
    difficulty: str = "medium",
    num_tools: int = 1,
    estimated_steps: int | None = None,
) -> dict[str, Any]:
    """Build a normalized feature dict for inference from raw task attributes."""
    est = estimated_steps if estimated_steps is not None else max(2, num_tools)
    return {
        "prompt_text": prompt,
        "category": category if category in CATEGORIES else "tool_use",
        "difficulty": difficulty if difficulty in DIFFICULTIES else "medium",
        "prompt_len": len(prompt),
        "num_tools": int(num_tools),
        "estimated_steps": int(est),
    }


class RouterFeatureExtractor:
    """Extracts dense numeric + categorical + compact TF-IDF features for tasks."""

    def __init__(self, max_tfidf_features: int = 48) -> None:
        self.max_tfidf_features = max_tfidf_features
        self._ohe = OneHotEncoder(
            categories=[CATEGORIES, DIFFICULTIES],
            handle_unknown="ignore",
            sparse_output=False,
        )
        self._scaler = StandardScaler()
        self._tfidf = TfidfVectorizer(
            max_features=max_tfidf_features,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self._fitted = False

    def _cat_matrix(self, records: list[dict[str, Any]]) -> np.ndarray:
        return np.asarray(
            [
                [
                    str(r.get("category", "tool_use")),
                    str(r.get("difficulty", "medium")),
                ]
                for r in records
            ],
            dtype=object,
        )

    def _num_matrix(self, records: list[dict[str, Any]]) -> np.ndarray:
        return np.asarray(
            [
                [
                    float(r.get("prompt_len", len(str(r.get("prompt_text", ""))))),
                    float(r.get("num_tools", 1)),
                    float(r.get("estimated_steps", 2)),
                ]
                for r in records
            ],
            dtype=float,
        )

    def _texts(self, records: list[dict[str, Any]]) -> list[str]:
        return [str(r.get("prompt_text", "")) or "empty" for r in records]

    def fit_transform(self, records: list[dict[str, Any]]) -> np.ndarray:
        cat_feats = self._ohe.fit_transform(self._cat_matrix(records))
        num_feats = self._scaler.fit_transform(self._num_matrix(records))
        texts = self._texts(records)
        try:
            tfidf_feats = self._tfidf.fit_transform(texts).toarray()
        except ValueError:
            # Handle degenerate empty-vocabulary corpora cleanly
            self._tfidf = TfidfVectorizer(max_features=self.max_tfidf_features)
            tfidf_feats = self._tfidf.fit_transform(["placeholder"] * len(texts)).toarray()
        self._fitted = True
        return np.hstack([cat_feats, num_feats, tfidf_feats])

    def transform(self, records: list[dict[str, Any]]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("RouterFeatureExtractor must be fitted before transform().")
        cat_feats = self._ohe.transform(self._cat_matrix(records))
        num_feats = self._scaler.transform(self._num_matrix(records))
        tfidf_feats = self._tfidf.transform(self._texts(records)).toarray()
        return np.hstack([cat_feats, num_feats, tfidf_feats])
