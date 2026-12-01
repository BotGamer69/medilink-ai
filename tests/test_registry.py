import json
import shutil

import numpy as np
import pytest

from ai.config import CFG
from ai.export import ART
from ai.registry import add_candidate, data_hash, promote, read

LIVE = {"top3": 0.95, "coverage": 0.90}


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "model.json").write_text('{"version": "1.0.0"}\n', encoding="utf-8")
    (tmp_path / "registry.json").write_text(json.dumps({"current": "1.0.0", "models": [
        {"version": "1.0.0", "parent": None, "status": "approved", "val": LIVE}]}), encoding="utf-8")
    return tmp_path


def candidate(folder, top3, coverage, version="1.1.0"):
    return add_candidate(folder / "registry.json", {"version": version, "parent": "1.0.0", "status": "approved",
                                                   "val": {"top3": top3, "coverage": coverage}})


def test_candidate_creation_never_changes_the_live_model(folder):
    before = (folder / "model.json").read_bytes()
    entry = candidate(folder, 0.99, 0.95)
    registry = read(folder / "registry.json")
    assert entry["status"] == "candidate"  # a caller cannot slip in "approved"
    assert registry["current"] == "1.0.0" and (folder / "model.json").read_bytes() == before
    assert [m["status"] for m in registry["models"]] == ["approved", "candidate"]


@pytest.mark.parametrize("approver", [None, ""])
def test_promotion_requires_human_approval(folder, approver):
    candidate(folder, 0.99, 0.95)
    with pytest.raises(PermissionError):
        promote(folder / "registry.json", "1.1.0", approver)
    assert read(folder / "registry.json")["current"] == "1.0.0"


@pytest.mark.parametrize("top3, coverage", [(0.94, 0.95), (0.99, 0.89), (0.90, 0.80)])
def test_promotion_refuses_worse_candidates(folder, top3, coverage):
    candidate(folder, top3, coverage)
    with pytest.raises(ValueError, match="worse"):
        promote(folder / "registry.json", "1.1.0", "Dr. Reviewer")
    assert read(folder / "registry.json")["current"] == "1.0.0"


def test_promotion_of_an_equal_or_better_candidate(folder):
    before = (folder / "model.json").read_bytes()
    candidate(folder, 0.95, 0.91)
    entry = promote(folder / "registry.json", "1.1.0", "Dr. Reviewer")
    assert entry["status"] == "approved" and entry["approved_by"] == "Dr. Reviewer"
    assert read(folder / "registry.json")["current"] == "1.1.0" and (folder / "model.json").read_bytes() == before
    with pytest.raises(ValueError, match="not a candidate"):
        promote(folder / "registry.json", "1.1.0", "Dr. Reviewer")


def test_data_hash_tracks_the_data():
    X, y = np.eye(3, dtype=np.int8), np.arange(3)
    assert data_hash(X, y) == data_hash(X.copy(), y.copy()) != data_hash(X, y[::-1])


def test_committed_federated_model_is_only_a_candidate(tmp_path):
    registry = read(ART / "registry.json")
    fed = next(m for m in registry["models"] if m["version"] == CFG["federated"]["candidate"])
    assert registry["current"] == CFG["model_version"] == fed["parent"] and fed["status"] == "candidate"
    assert json.loads((ART / "model.json").read_text(encoding="utf-8"))["version"] == CFG["model_version"]
    shutil.copy(ART / "registry.json", tmp_path / "registry.json")
    with pytest.raises(ValueError, match="worse than 1.0.0 on val top3"):  # federated top-3 is far lower
        promote(tmp_path / "registry.json", fed["version"], "Dr. Reviewer")
