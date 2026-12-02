import json

import numpy as np
import pytest

from ai.calibrate import softmax
from ai.config import CFG
from ai.data_prep import load_splits
from ai.export import ART, export
from ai.infer_numpy import forward, load_model, predict_proba
from ai.masking import eval_mask
from ai.reasoning.csp import solve
from ai.reasoning.news2 import news2
from ai.reasoning.triage import triage
from ai.tristate_net import load_net, predict_logits

FILES = ("model.json", "conformal.json", "vocab.json", "registry.json")
EXTRA = ("likelihoods.json", "news2.json", "red_flags.json", "chronic.json", "treatments.json", "medications.json")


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


def test_likelihoods_use_training_patients_only(out):
    exported = read(out, "likelihoods.json")
    parts, classes = load_splits(CFG["split"]["seed"])
    X, y = parts["train"]
    a = CFG["infogain"]["smoothing"]
    assert exported["classes"] == classes
    np.testing.assert_allclose(np.array(exported["p"])[:, 0], (X[y == 0].sum(axis=0) + a) / ((y == 0).sum() + 2 * a))


@pytest.mark.parametrize("name", [f for f in FILES + EXTRA if f != "registry.json"])
def test_committed_artifacts_are_current(out, name):
    assert read(ART, name) == read(out, name)


def test_committed_registry_live_entry_is_current(out):
    """The committed registry may also hold candidates and test metrics; its live entry must otherwise equal a fresh export."""
    committed, fresh = read(ART, "registry.json"), read(out, "registry.json")
    assert committed["current"] == fresh["current"]
    live = [{k: v for k, v in m.items() if k != "test"} for m in committed["models"] if m["version"] == committed["current"]]
    assert live == fresh["models"]  # the final test metrics are added to the live entry after export
    assert fresh["models"][0]["status"] == "approved" and set(fresh["models"][0]["val"]) == {"top3", "coverage"}


def test_news2_triage_and_csp_work_together():
    vitals = {"respiration_rate": 26, "spo2": 90, "on_oxygen": False, "systolic_bp": 85, "pulse": 135,
              "consciousness": "A", "temperature": 39.5}
    score = news2(vitals)
    level = triage({"high_fever", *score["facts"]})["level"]
    assert (score["risk"], level) == ("high", "EMERGENCY")
    assert solve(["Pneumonia"], {"age": 40, "sex": "male"}, level, score["risk"])["refer"]
