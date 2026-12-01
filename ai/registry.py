"""Model registry: data hash, val metrics, candidate entries and promotion that needs a human approval."""
import hashlib
import json

import numpy as np

from ai.config import CFG
from ai.conformal import predict_sets
from ai.coverage import masked_copies
from ai.masking import M
from ai.metrics import top_k

GATES = ("top3", "coverage")  # a candidate may not be worse than the live model on either


def data_hash(X, y) -> str:
    """Short SHA-256 of the training rows and labels."""
    return hashlib.sha256(np.ascontiguousarray(X).tobytes() + np.asarray(y, np.int64).tobytes()).hexdigest()[:16]


def val_metrics(proba_fn, conf: dict, X, y, alpha=CFG["conformal"]["alpha"]) -> dict:
    """Top-3 accuracy and conformal coverage at alpha on the masked val copies used for coverage."""
    Xm, ym, _, _ = masked_copies(X, y, M["eval_seed"])
    p = proba_fn(Xm)
    sets = predict_sets(p, (Xm != 0).sum(axis=1), conf, alpha)
    return {"top3": round(top_k(p, ym, 3), 4), "coverage": round(float(sets[np.arange(len(ym)), ym].mean()), 4)}


def read(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, registry: dict):
    path.write_text(json.dumps(registry, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def add_candidate(path, entry: dict) -> dict:
    """Record a retrained model as a candidate. The live model ("current") and its files are never touched."""
    registry = read(path)
    entry = {**entry, "status": "candidate"}
    registry["models"] = [m for m in registry["models"] if m["version"] != entry["version"]] + [entry]
    write(path, registry)
    return entry


def promote(path, version: str, approved_by: str) -> dict:
    """Make a candidate the current model. Needs a named human approver and refuses a candidate that is worse
    than the live model on val top-3 accuracy or conformal coverage. Shipping its files is a separate release."""
    if not approved_by:
        raise PermissionError("promotion needs an explicit human approval")
    registry = read(path)
    models = {m["version"]: m for m in registry["models"]}
    cand, live = models[version], models[registry["current"]]
    if cand["status"] != "candidate":
        raise ValueError(f"{version} is not a candidate")
    worse = [g for g in GATES if cand["val"][g] < live["val"][g]]
    if worse:
        raise ValueError(f"{version} is worse than {live['version']} on val {', '.join(worse)}")
    cand.update(status="approved", approved_by=approved_by)
    registry["current"] = version
    write(path, registry)
    return cand
