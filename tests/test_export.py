import json

import numpy as np
import pytest

from ai.calibrate import softmax
from ai.config import CFG
from ai.data_prep import load_splits
from ai.export import ART, export
from ai.infer_numpy import forward, load_model, predict_proba
from ai.masking import eval_mask
from ai.tristate_net import load_net, predict_logits

FILES = ("model.json", "conformal.json", "vocab.json", "registry.json")


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    folder = tmp_path_factory.mktemp("artifacts")
    export(folder)
    return folder


def test_numpy_matches_pytorch_to_6_decimals():
    net, meta = load_net(ART / "tristate.pt")
    model = load_model(ART / "model.json")
    Xv = load_splits(CFG["split"]["seed"])[0]["val"][0]
    X = np.vstack([np.zeros((1, 131))] + [eval_mask(Xv, level, 7) for level in CFG["masking"]["eval_levels"]])
    z = predict_logits(net, X)
    np.testing.assert_allclose(forward(model, X)[0], z, rtol=1e-6, atol=1e-5)
    np.testing.assert_array_almost_equal(predict_proba(model, X), softmax(z, meta["temperature"]), decimal=6)


def test_exported_files_agree(out):
    model, conf, vocab, registry = (read(out, f) for f in FILES)
    _, meta = load_net(ART / "tristate.pt")
    assert {model["version"], conf["version"], vocab["version"], registry["current"]} == {CFG["model_version"]}
    assert model["symptoms"] == meta["symptoms"] and model["classes"] == meta["classes"]
    assert {s["id"] for s in vocab["symptoms"]} <= set(model["symptoms"])
    assert [m["version"] for m in registry["models"]] == [CFG["model_version"]]


@pytest.mark.parametrize("name", FILES)
def test_committed_artifacts_are_current(out, name):
    assert read(ART, name) == read(out, name)
