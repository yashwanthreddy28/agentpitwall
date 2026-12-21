"""Auto-routing module: feature extraction, calibrated classifiers, policy, and honest eval."""

from agentpitwall.router.evaluate import evaluate_router
from agentpitwall.router.features import RouterFeatureExtractor, build_task_record
from agentpitwall.router.policy import RoutingDecision, choose_model, select_with_cascade
from agentpitwall.router.train import (
    ModelPassPredictor,
    RouterBundle,
    load_router,
    save_router,
    train_router,
)

__all__ = [
    "ModelPassPredictor",
    "RouterBundle",
    "RouterFeatureExtractor",
    "RoutingDecision",
    "build_task_record",
    "choose_model",
    "evaluate_router",
    "load_router",
    "save_router",
    "select_with_cascade",
    "train_router",
]
