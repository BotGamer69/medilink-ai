"""CDC EARS aberration scores C1, C2 and C3 for daily counts. Each score is in baseline standard deviations;
a day signals when its score reaches the threshold. Arrays are (..., days); days without a full baseline are NaN."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ai.config import CFG

E = CFG["ears"]


def _pad(values: np.ndarray, total: int) -> np.ndarray:
    return np.concatenate([np.full(values.shape[:-1] + (total - values.shape[-1],), np.nan), values], axis=-1)


def c1(x, lag: int = 0, window: int = E["window"], floor: float = E["sd_floor"]) -> np.ndarray:
    """(count - baseline mean) / max(baseline sd, floor). The baseline is the `window` days that end `lag` days
    before the day tested: C1 uses lag 0, C2 uses lag 2."""
    x = np.asarray(x, dtype=float)
    base = sliding_window_view(x, window, axis=-1)  # base[..., i, :] covers days i .. i + window - 1
    first = window + lag
    mean, sd = base.mean(-1)[..., :x.shape[-1] - first], base.std(-1, ddof=1)[..., :x.shape[-1] - first]
    return _pad((x[..., first:] - mean) / np.maximum(sd, floor), x.shape[-1])


def c2(x) -> np.ndarray:
    """C1 with the baseline moved back by the lag, so a growing outbreak does not raise its own baseline."""
    return c1(x, lag=E["lag"])


def c3(x) -> np.ndarray:
    """Sum over the last c3_days days of max(0, C2 - c3_excess); NaN until C2 exists for all of them."""
    excess = np.maximum(c2(x) - E["c3_excess"], 0)
    n = E["c3_days"]
    return _pad(sliding_window_view(excess, n, axis=-1).sum(-1), excess.shape[-1])


METHODS = {"C1": c1, "C2": c2, "C3": c3}


def signals(score: np.ndarray, threshold: float) -> np.ndarray:
    """True where the score reaches the threshold (NaN never signals)."""
    return score >= threshold
