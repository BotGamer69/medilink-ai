"""Write the runtime artifacts (model, conformal thresholds, vocabulary, registry) from the trained network."""
import json

from ai.config import CFG, ROOT
from ai.coverage import calibrate_split
from ai.data_prep import load_splits
from ai.infer_numpy import load_model, predict_proba
from ai.tristate_net import load_net

ART = ROOT / "artifacts"


def write_json(path, data, indent=None):
    path.write_text(json.dumps(data, indent=indent, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def export_model(net, meta, path):
    """Weights, biases, temperature, symptom order, classes and version as JSON."""
    layers = [{"w": m.weight.tolist(), "b": m.bias.tolist()} for m in net if hasattr(m, "weight")]
    write_json(path, {**{k: meta[k] for k in ("version", "temperature", "symptoms", "classes")}, "layers": layers})


def export(out=ART, source=ART / "tristate.pt"):
    """Export the saved net, then calibrate it on calib through the same numpy path used at runtime."""
    net, meta = load_net(source)
    export_model(net, meta, out / "model.json")
    model = load_model(out / "model.json")
    seed, version = CFG["split"]["seed"], meta["version"]
    conf = calibrate_split(lambda X: predict_proba(model, X), *load_splits(seed)[0]["calib"])
    write_json(out / "conformal.json", {"version": version, "alpha": CFG["conformal"]["alpha"], **conf}, indent=1)
    vocab = json.loads((ROOT / CFG["paths"]["vocab"]).read_text(encoding="utf-8"))
    write_json(out / "vocab.json", {"version": version, **vocab}, indent=1)
    registry = out / "registry.json"
    old = json.loads(registry.read_text(encoding="utf-8"))["models"] if registry.exists() else []
    entry = {"version": version, "type": "three-state MLP, temperature scaled", "split_seed": seed,
             "temperature": meta["temperature"], "symptoms": len(meta["symptoms"]), "classes": len(meta["classes"]),
             "files": ["model.json", "conformal.json", "vocab.json"], "alternative": "naive_bayes.npz"}
    write_json(registry, {"current": version, "models": [m for m in old if m["version"] != version] + [entry]},
               indent=1)
    return conf


if __name__ == "__main__":
    c = export()
    print(f"calib patients per group {c['group_patients']}\npooled q {c['pooled_q']}\ngroup q {c['group_q']}")
