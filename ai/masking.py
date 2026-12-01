"""Three-state masking of 0/1 symptom rows: present +1, said no -1, unknown 0."""
import numpy as np

from ai.config import CFG

M = CFG["masking"]


def _mask(X: np.ndarray, rng: np.random.Generator, k_hide: np.ndarray, k_no: np.ndarray) -> np.ndarray:
    """Per row, hide k_hide random present symptoms (to 0) and mark k_no random absent ones as -1."""
    present = X == 1
    keys = rng.random(X.shape)
    # Rank random keys within each group; the k lowest ranks are a uniform random choice of k items.
    rank_p = np.argsort(np.argsort(np.where(present, keys, np.inf), axis=1), axis=1)
    rank_a = np.argsort(np.argsort(np.where(present, np.inf, keys), axis=1), axis=1)
    out = present.astype(np.float32)
    out[present & (rank_p < k_hide[:, None])] = 0
    out[~present & (rank_a < k_no[:, None])] = -1
    return out


def train_mask(X: np.ndarray, rng: np.random.Generator, hide=M["train_hide"], say_no=M["train_say_no"]) -> np.ndarray:
    """Fresh masking for one training epoch; at least one present symptom always stays visible."""
    n = X.sum(axis=1)
    hi = np.minimum(np.floor(hide[1] * n), n - 1).astype(int)
    lo = np.minimum(np.ceil(hide[0] * n), hi).astype(int)
    k_hide = rng.integers(lo, hi + 1)
    k_no = rng.integers(say_no[0], say_no[1] + 1, size=len(X))
    return _mask(X, rng, k_hide, k_no)


def eval_mask(X: np.ndarray, level: float, seed: int, copies=M["eval_copies"], say_no=M["eval_say_no"]) -> np.ndarray:
    """Seeded masking for evaluation: `copies` masked rows per patient, grouped by patient (labels: np.repeat(y, copies)).
    say_no is a fixed count, or a [low, high] range to draw each copy's count from."""
    rng = np.random.default_rng(seed)
    Xr = np.repeat(X, copies, axis=0)
    n = Xr.sum(axis=1)
    k_hide = np.minimum(np.floor(level * n + 0.5), n - 1)
    k_no = np.full(len(Xr), say_no) if np.isscalar(say_no) else rng.integers(say_no[0], say_no[1] + 1, size=len(Xr))
    return _mask(Xr, rng, k_hide, k_no)
