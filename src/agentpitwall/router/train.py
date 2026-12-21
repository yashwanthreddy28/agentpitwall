"""Train and persist per-model calibrated pass-probability predictors."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from agentpitwall.router.features import RouterFeatureExtractor


@dataclass
class ModelPassPredictor:
    """Predicts P(pass | task) for one candidate LLM model."""

    model_name: str
    estimator: Any
    constant_prob: float | None = None
    calibrated: bool = False
    mean_cost_usd: float = 0.0
    mean_latency_ms: float = 0.0
    n_samples: int = 0
    base_pass_rate: float = 0.0

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.constant_prob is not None:
            return np.full(x.shape[0], self.constant_prob, dtype=float)
        probs = self.estimator.predict_proba(x)
        return np.asarray(probs[:, 1], dtype=float)


@dataclass
class RouterBundle:
    """Trained router artifact containing feature extractor and per-model predictors."""

    extractor: RouterFeatureExtractor
    predictors: dict[str, ModelPassPredictor]
    model_costs: dict[str, float]
    model_latencies: dict[str, float]
    simulated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def models(self) -> list[str]:
        return sorted(self.predictors.keys(), key=lambda m: (self.model_costs.get(m, 0.0), m))

    def predict_all(self, records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        x = self.extractor.transform(records)
        return {name: pred.predict_proba(x) for name, pred in self.predictors.items()}


def _fit_single_model(
    model_name: str,
    x: np.ndarray,
    y: np.ndarray,
    *,
    mean_cost: float,
    mean_latency: float,
    seed: int,
) -> ModelPassPredictor:
    n = int(len(y))
    base_rate = float(y.mean()) if n else 0.0
    unique, counts = np.unique(y, return_counts=True)
    if len(unique) < 2:
        return ModelPassPredictor(
            model_name=model_name,
            estimator=None,
            constant_prob=round(base_rate, 4),
            calibrated=False,
            mean_cost_usd=mean_cost,
            mean_latency_ms=mean_latency,
            n_samples=n,
            base_pass_rate=round(base_rate, 4),
        )

    try:
        base_clf = LogisticRegression(alpha=1.0, max_iter=500, random_state=seed)
    except TypeError:  # scikit-learn < 1.10 has no `alpha`
        base_clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    min_class_count = int(counts.min())
    if min_class_count >= 3 and n >= 12:
        cv_folds = min(3, min_class_count)
        clf = CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=cv_folds)
        clf.fit(x, y)
        return ModelPassPredictor(
            model_name=model_name,
            estimator=clf,
            calibrated=True,
            mean_cost_usd=mean_cost,
            mean_latency_ms=mean_latency,
            n_samples=n,
            base_pass_rate=round(base_rate, 4),
        )

    base_clf.fit(x, y)
    return ModelPassPredictor(
        model_name=model_name,
        estimator=base_clf,
        calibrated=False,
        mean_cost_usd=mean_cost,
        mean_latency_ms=mean_latency,
        n_samples=n,
        base_pass_rate=round(base_rate, 4),
    )


def train_router(
    trials: list[dict[str, Any]],
    *,
    max_tfidf_features: int = 48,
    seed: int = 42,
) -> RouterBundle:
    """Train one calibrated logistic regression predictor per candidate model."""
    if not trials:
        raise ValueError("Cannot train router on empty trials.")

    extractor = RouterFeatureExtractor(max_tfidf_features=max_tfidf_features)
    extractor.fit_transform(trials)

    models = sorted({str(t["model"]) for t in trials})
    predictors: dict[str, ModelPassPredictor] = {}
    model_costs: dict[str, float] = {}
    model_latencies: dict[str, float] = {}

    for model_name in models:
        subset = [t for t in trials if str(t["model"]) == model_name]
        x = extractor.transform(subset)
        y = np.asarray([1 if bool(t["passed"]) else 0 for t in subset], dtype=int)
        mean_cost = float(np.mean([float(t["shadow_cost"]) for t in subset]))
        mean_latency = float(np.mean([float(t["latency_ms"]) for t in subset]))
        pred = _fit_single_model(
            model_name,
            x,
            y,
            mean_cost=mean_cost,
            mean_latency=mean_latency,
            seed=seed,
        )
        predictors[model_name] = pred
        model_costs[model_name] = mean_cost
        model_latencies[model_name] = mean_latency

    simulated = any(bool(t.get("simulated", False)) for t in trials)
    unique_templates = len({str(t.get("template_id", t["task_id"])) for t in trials})
    return RouterBundle(
        extractor=extractor,
        predictors=predictors,
        model_costs=model_costs,
        model_latencies=model_latencies,
        simulated=simulated,
        metadata={
            "n_trials": len(trials),
            "n_models": len(models),
            "n_templates": unique_templates,
            "max_tfidf_features": max_tfidf_features,
        },
    )


def save_router(bundle: RouterBundle, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as handle:
        pickle.dump(bundle, handle)
    return dest


def load_router(path: str | Path) -> RouterBundle:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Router artifact not found: {target}")
    with target.open("rb") as handle:
        obj = pickle.load(handle)
    if not isinstance(obj, RouterBundle):
        raise ValueError(f"Invalid router artifact in {target}")
    return obj
