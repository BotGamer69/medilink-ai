import numpy as np
import pytest

from ai.baselines import make_models, masked_train, proba_all
from ai.data_prep import load_splits
from ai.masking import eval_mask


@pytest.fixture(scope="module")
def data():
    parts, classes = load_splits(42)
    return parts, classes, masked_train(*parts["train"], 42, copies=3)


@pytest.mark.parametrize("name", ["Naive Bayes", "Decision Tree", "Random Forest", "Logistic Regression"])
def test_baseline_proba_and_accuracy(name, data):
    parts, classes, (Xt, yt) = data
    model = make_models(42, trees=30)[name].fit(Xt, yt)
    Xv, yv = parts["val"]
    p = proba_all(model, eval_mask(Xv, 0.0, 7))
    assert p.shape[1] == len(classes) == 41
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert (p.argmax(axis=1) == np.repeat(yv, 10)).mean() > 0.5


def test_load_splits_classes_and_disjoint():
    a, ca = load_splits(42)
    b, cb = load_splits(43)
    assert ca == cb
    train = {r.tobytes() for r in a["train"][0]}
    assert not train & {r.tobytes() for r in a["val"][0]}
