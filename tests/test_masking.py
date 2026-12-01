import numpy as np
import pytest

from ai.masking import M, eval_mask, train_mask

RNG = np.random.default_rng(0)
X = (RNG.random((500, 131)) < 0.04).astype(np.int8)
X[np.arange(500), RNG.integers(0, 131, 500)] = 1  # every row has at least one symptom
N = X.sum(axis=1)


def check_transitions(X0, out):
    """Each output row stays with its patient: present may become 0, absent may become -1, never absent to +1."""
    assert out.shape == X0.shape
    assert np.isin(out, (-1, 0, 1)).all()
    assert not ((X0 == 0) & (out == 1)).any()
    assert not ((X0 == 1) & (out == -1)).any()
    assert ((out == 1).sum(axis=1) >= 1).all(), "every row keeps at least one present symptom"


def test_train_mask_never_changes_label():
    X0 = X.copy()
    out = train_mask(X, np.random.default_rng(1))
    assert np.array_equal(X, X0), "input untouched"
    check_transitions(X, out)


def test_train_hidden_share_in_range():
    out = train_mask(X, np.random.default_rng(2))
    share = ((X == 1) & (out == 0)).sum(axis=1) / N
    lo, hi = M["train_hide"]
    assert ((share >= lo) & (share <= hi)).all()
    said_no = (out == -1).sum(axis=1)
    assert said_no.min() >= M["train_say_no"][0] and said_no.max() <= M["train_say_no"][1]


def test_train_mask_is_fresh_each_call():
    rng = np.random.default_rng(3)
    assert not np.array_equal(train_mask(X, rng), train_mask(X, rng))


@pytest.mark.parametrize("level", M["eval_levels"])
def test_eval_mask(level):
    k = M["eval_copies"]
    out = eval_mask(X, level, seed=7)
    Xr = np.repeat(X, k, axis=0)
    check_transitions(Xr, out)
    n = np.repeat(N, k)
    hidden = ((Xr == 1) & (out == 0)).sum(axis=1)
    assert (hidden == np.minimum(np.floor(level * n + 0.5), n - 1)).all()
    assert ((out == -1).sum(axis=1) == M["eval_say_no"]).all()


def test_eval_mask_draws_said_no_from_a_range():
    out = eval_mask(X, 0.5, seed=7, say_no=[0, 10])
    assert set((out == -1).sum(axis=1)) == set(range(11))
    assert np.array_equal(out, eval_mask(X, 0.5, seed=7, say_no=[0, 10]))


@pytest.mark.parametrize("say_no", [10, 131, [0, 10]])  # 131 asks for more "no" answers than there are absent symptoms
def test_said_no_never_on_a_present_symptom(say_no):
    """Holds for hidden present symptoms too: they become 0, never -1."""
    train = train_mask(X, np.random.default_rng(4), say_no=np.ravel(say_no)[[0, -1]])  # train takes a [low, high] range
    assert not ((X == 1) & (train == -1)).any()
    for level in M["eval_levels"]:
        out = eval_mask(X, level, seed=7, say_no=say_no)
        assert not ((np.repeat(X, M["eval_copies"], axis=0) == 1) & (out == -1)).any()


@pytest.mark.parametrize("level", M["eval_levels"][1:])
def test_eval_mask_seeded(level):
    assert np.array_equal(eval_mask(X, level, seed=7), eval_mask(X, level, seed=7))
    assert not np.array_equal(eval_mask(X, level, seed=7), eval_mask(X, level, seed=8))
