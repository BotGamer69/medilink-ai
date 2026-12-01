"""Forward pass of the exported network (artifacts/model.json) with numpy only."""
import json
from pathlib import Path

import numpy as np

from ai.calibrate import softmax


def load_model(path) -> dict:
    """model.json with every layer as (weights, bias) arrays."""
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    model["layers"] = [(np.array(layer["w"]), np.array(layer["b"])) for layer in model["layers"]]
    return model


def forward(model: dict, X: np.ndarray):
    """Logits for rows of X, plus which hidden units fired (for gradients)."""
    h, active = np.asarray(X, dtype=np.float64), []
    for w, b in model["layers"][:-1]:
        h = np.maximum(h @ w.T + b, 0)
        active.append(h > 0)
    w, b = model["layers"][-1]
    return h @ w.T + b, active


def predict_proba(model: dict, X: np.ndarray) -> np.ndarray:
    """Temperature scaled class probabilities."""
    return softmax(forward(model, X)[0], model["temperature"])
