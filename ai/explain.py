"""Why a disease was suggested: occlusion, gradient x input as a cross check, and a shallow tree rule."""
import numpy as np

from ai.config import CFG
from ai.infer_numpy import forward


def occlusion(proba_fn, x: np.ndarray, target: int):
    """For every answered symptom (present or said no), the drop in the target's probability when that answer
    is removed (set to unknown). Positive means the answer supports the target. Returns (indices, drops)."""
    idx = np.flatnonzero(x)
    X = np.tile(x, (len(idx) + 1, 1))
    X[np.arange(1, len(idx) + 1), idx] = 0
    p = proba_fn(X)[:, target]
    return idx, p[0] - p[1:]


def gradient_x_input(model: dict, x: np.ndarray, target: int) -> np.ndarray:
    """Gradient of the target logit with respect to each input, times the input (0 for unknown symptoms)."""
    _, active = forward(model, x[None])
    grad = model["layers"][-1][0][target]
    for (w, _), on in zip(reversed(model["layers"][:-1]), reversed(active)):
        grad = (grad * on[0]) @ w
    return grad * x


def tree_rule(X, y, x, target: int, names: list, depth: int = CFG["explain"]["tree_depth"]):
    """Fit a shallow "target or not" tree on 0/1 training rows and follow the case down it. Returns the
    conditions on the path [(symptom, is_present)] and the share of training patients there with the target."""
    from sklearn.tree import DecisionTreeClassifier  # local so occlusion needs numpy only

    tree = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=0).fit(X, y == target)
    case = (x == 1).astype(X.dtype)[None]
    nodes = tree.decision_path(case).indices[:-1]  # the last node is the leaf
    path = [(names[f], bool(case[0, f])) for f in tree.tree_.feature[nodes]]
    return path, float((y[tree.apply(X) == tree.apply(case)[0]] == target).mean())
