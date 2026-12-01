"""Write the runtime artifacts: model, conformal thresholds, question likelihoods, vocabulary, knowledge
tables and registry."""
import json
from pathlib import Path

import numpy as np
import yaml

from ai.config import CFG, ROOT
from ai.coverage import calibrate_split
from ai.data_prep import load_splits
from ai.infer_numpy import load_model, predict_proba
from ai.registry import data_hash, val_metrics
from ai.tristate_net import load_net

ART = ROOT / "artifacts"
TABLES = ("news2.yaml", "red_flags.yaml", "chronic.yaml", "treatments.yaml", "medications.json")


def write_json(path, data, indent=None):
    path.write_text(json.dumps(data, indent=indent, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def export_model(net, meta, path):
    """Weights, biases, temperature, symptom order, classes and version as JSON."""
    layers = [{"w": m.weight.tolist(), "b": m.bias.tolist()} for m in net if hasattr(m, "weight")]
    write_json(path, {**{k: meta[k] for k in ("version", "temperature", "symptoms", "classes")}, "layers": layers})


def likelihoods(X, y, n_classes: int, a: float = CFG["infogain"]["smoothing"]) -> np.ndarray:
    """(symptoms, classes) smoothed share of each disease's patients who have the symptom."""
    onehot = np.eye(n_classes)[y]
    return ((X == 1).T @ onehot + a) / (onehot.sum(axis=0) + 2 * a)


def export(out=ART, source=ART / "tristate.pt"):
    """Export the saved net, then calibrate it on calib through the same numpy path used at runtime."""
    net, meta = load_net(source)
    export_model(net, meta, out / "model.json")
    model = load_model(out / "model.json")
    seed, version = CFG["split"]["seed"], meta["version"]
    parts = load_splits(seed)[0]
    conf = calibrate_split(lambda X: predict_proba(model, X), *parts["calib"])
    write_json(out / "conformal.json", {"version": version, "alpha": CFG["conformal"]["alpha"],
                                         "min_present": CFG["conformal"]["min_present"], **conf}, indent=1)
    vocab = json.loads((ROOT / CFG["paths"]["vocab"]).read_text(encoding="utf-8"))
    write_json(out / "vocab.json", {"version": version, **vocab}, indent=1)
    lik = likelihoods(*parts["train"], len(meta["classes"]))
    write_json(out / "likelihoods.json", {"version": version, **{k: meta[k] for k in ("symptoms", "classes")},
                                          "p": lik.tolist()})
    for name in TABLES:  # yaml also reads JSON
        table = yaml.safe_load((ROOT / "kb" / name).read_text(encoding="utf-8"))
        write_json(out / Path(name).with_suffix(".json").name, table, indent=1)
    registry = out / "registry.json"
    old = json.loads(registry.read_text(encoding="utf-8"))["models"] if registry.exists() else []
    entry = {"version": version, "parent": None, "status": "approved", "type": "three-state MLP, temperature scaled",
             "split_seed": seed, "data_hash": data_hash(*parts["train"]),
             "val": val_metrics(lambda X: predict_proba(model, X), conf, *parts["val"]),
             "temperature": meta["temperature"], "symptoms": len(meta["symptoms"]), "classes": len(meta["classes"]),
             "files": ["model.json", "conformal.json", "likelihoods.json", "vocab.json"], "alternative": "naive_bayes.npz"}
    write_json(registry, {"current": version, "models": [m for m in old if m["version"] != version] + [entry]},
               indent=1)
    return conf


if __name__ == "__main__":
    c = export()
    print(f"calib patients per group {c['group_patients']}\npooled q {c['pooled_q']}\ngroup q {c['group_q']}")
