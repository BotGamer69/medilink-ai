import numpy as np
import torch

from ai.calibrate import softmax
from ai.explain import gradient_x_input, occlusion, tree_rule
from ai.tristate_net import make_net

# Toy model: class 0 likes symptom 0 and dislikes symptom 1; symptom 2 does nothing.
W = np.array([[2.0, -1.0, 0.0], [0.0, 0.0, 0.0]])


def toy(X):
    return softmax(X @ W.T)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def test_occlusion_on_toy_model():
    idx, drop = occlusion(toy, np.array([1.0, -1.0, 0.0]), target=0)  # present, said no, unknown
    assert idx.tolist() == [0, 1]
    # class 0 logit is 3; without symptom 0 it is 1, without the "no" it is 2
    np.testing.assert_allclose(drop, [sigmoid(3) - sigmoid(1), sigmoid(3) - sigmoid(2)])


def test_occlusion_with_nothing_answered():
    idx, drop = occlusion(toy, np.zeros(3), target=0)
    assert len(idx) == 0 and len(drop) == 0


def test_gradient_x_input_matches_autograd():
    net = make_net(0, 6, 4, [5, 3], 0.0)
    model = {"layers": [(m.weight.detach().numpy().astype(float), m.bias.detach().numpy().astype(float))
                        for m in net if hasattr(m, "weight")]}
    x = torch.tensor([1.0, -1.0, 0.0, 1.0, 0.0, -1.0], requires_grad=True)
    net(x)[2].backward()
    np.testing.assert_allclose(gradient_x_input(model, x.detach().numpy(), 2), (x.grad * x).detach().numpy(), atol=1e-6)


def test_tree_rule_follows_the_case():
    X = np.repeat(np.array([[1, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int8), 5, axis=0)  # class 0: a and b
    y = np.repeat([0, 1, 2, 3], 5)
    path, share = tree_rule(X, y, np.array([1.0, 1.0, -1.0]), 0, ["a", "b", "c"])
    assert sorted(path) == [("a", True), ("b", True)] and share == 1.0
