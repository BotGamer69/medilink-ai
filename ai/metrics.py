"""Classification metrics written with numpy: top-k accuracy, expected calibration error, summary."""
import numpy as np
from sklearn.metrics import f1_score


def top_k(proba: np.ndarray, y: np.ndarray, k: int) -> float:
    """Share of rows whose true class is among the k most probable."""
    return float((np.argsort(-proba, axis=1)[:, :k] == y[:, None]).any(axis=1).mean())


def ece(proba: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: equal-width bins on max probability, weighted |accuracy - confidence|."""
    conf, hit = proba.max(axis=1), proba.argmax(axis=1) == y
    b = np.minimum((conf * bins).astype(int), bins - 1)
    gap = np.abs(np.bincount(b, hit, bins) - np.bincount(b, conf, bins))  # n * |acc - conf| per bin
    return float(gap.sum() / len(y))


def reliability(proba: np.ndarray, y: np.ndarray, bins: int = 10):
    """Points of a reliability diagram: per equal-width confidence bin, mean confidence, accuracy and row count."""
    conf, hit = proba.max(axis=1), proba.argmax(axis=1) == y
    b = np.minimum((conf * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    return np.bincount(b, conf, bins) / np.maximum(n, 1), np.bincount(b, hit, bins) / np.maximum(n, 1), n


def evaluate(proba: np.ndarray, y: np.ndarray) -> dict:
    """top1, top3, macro F1 (over classes present in y) and ECE."""
    pred = proba.argmax(axis=1)
    return {"top1": top_k(proba, y, 1), "top3": top_k(proba, y, 3),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=np.unique(y))),
            "ece": ece(proba, y)}
