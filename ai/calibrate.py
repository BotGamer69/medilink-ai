"""Softmax, negative log likelihood and temperature scaling fit by a 1-D search over the temperature."""
import numpy as np


def softmax(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Row-wise softmax of logits divided by temperature T."""
    z = np.asarray(z, dtype=np.float64) / T
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def nll(z: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    """Mean negative log likelihood of the true classes under softmax(z / T)."""
    z = np.asarray(z, dtype=np.float64) / T
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def fit_temperature(z: np.ndarray, y: np.ndarray, lo: float = 0.05, hi: float = 20.0, n: int = 600) -> float:
    """Temperature with the lowest NLL on a log grid; the grid includes T = 1, so NLL never goes up."""
    grid = np.append(np.geomspace(lo, hi, n), 1.0)
    return float(grid[np.argmin([nll(z, y, t) for t in grid])])
