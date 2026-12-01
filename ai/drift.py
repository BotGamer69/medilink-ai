"""Drift monitor on SIMULATED case streams: rolling agreement with the doctor (diagnosis in the top 3), conformal
set size, refer rate and symptom mix, each against a reference window; "retraining recommended" past a threshold.
An alert only recommends: a retrained model enters the registry as a candidate and never replaces the live one."""
import json

import numpy as np
import pandas as pd

from ai.calibrate import fit_temperature, softmax
from ai.config import CFG, ROOT
from ai.conformal import predict_sets
from ai.coverage import calibrate_split
from ai.data_prep import load_splits
from ai.export import ART
from ai.infer_numpy import load_model, predict_proba
from ai.masking import train_mask
from ai.tristate_net import es_val, predict_logits, train_net

D = CFG["drift"]
SIGNALS = ("agreement", "set_size", "refer", "symptoms")
ALERT = "retraining recommended"
LABEL = "SIMULATED case streams (not real patients)"


def rolling(a, w=D["window"]):
    """Mean over each run of w consecutive rows, one value per window end (rows w-1 onwards)."""
    c = np.concatenate([np.zeros_like(a[:1], dtype=float), a]).cumsum(axis=0)
    return (c[w:] - c[:-w]) / w


def signals(agree, size, refer, present, ref=D["reference"]) -> dict:
    """Per window after the reference: drop in agreement, rise in set size and refer rate, and the total variation
    distance between the window's and the reference's mix of present symptoms. Window i ends at case ref + w - 1 + i."""
    def rise(x):
        return rolling(x[ref:]) - x[:ref].mean(axis=0)

    def mix(counts):
        return counts / counts.sum(axis=-1, keepdims=True)

    return {"agreement": -rise(agree), "set_size": rise(size), "refer": rise(refer),
            "symptoms": 0.5 * np.abs(mix(rolling(present[ref:])) - mix(present[:ref].mean(axis=0))).sum(axis=1)}


def first_alert(sig: dict, thresholds=D["thresholds"]):
    """Case index of the first window past any threshold and the signal that crossed, or (None, None)."""
    over = np.column_stack([sig[s] >= thresholds[s] for s in SIGNALS])
    hits = np.flatnonzero(over.any(axis=1))
    if not len(hits):
        return None, None
    return D["reference"] + D["window"] - 1 + int(hits[0]), SIGNALS[int(over[hits[0]].argmax())]


def simulate(X, y, seed, kind="stable", new=-1, noise=0.0, n=D["cases"], change=D["change"], n_classes=41):
    """A SIMULATED stream: patients drawn at random (never disease `new` before the change), masked as in training,
    with the doctor's label (the true disease; a random other one for a `noise` share). From case `change`,
    "mix" makes mix_symptoms random symptoms present in mix_rate of cases and "new" gives new_share of cases `new`."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(np.flatnonzero(y != new), n)
    later = np.arange(n) >= change
    if kind == "new":
        swap = later & (rng.random(n) < D["new_share"])
        idx[swap] = rng.choice(np.flatnonzero(y == new), swap.sum())
    rows = train_mask(X[idx], rng)
    if kind == "mix":
        cols = rng.choice(X.shape[1], D["mix_symptoms"], replace=False)
        rows[:, cols] = np.where(later[:, None] & (rng.random((n, len(cols))) < D["mix_rate"]), 1, rows[:, cols])
    labels, wrong = y[idx].copy(), rng.random(n) < noise
    labels[wrong] = (labels[wrong] + rng.integers(1, n_classes, wrong.sum())) % n_classes
    return rows, labels


def outcomes(proba_fn, conf, rows, labels, alpha=CFG["conformal"]["alpha"]):
    """Per case: doctor's label in the top 3, conformal set size, refer (empty set) and the present symptoms."""
    p = proba_fn(rows)
    size = predict_sets(p, (rows != 0).sum(axis=1), conf, alpha).sum(axis=1).astype(float)
    agree = (np.argsort(-p, axis=1)[:, :3] == labels[:, None]).any(axis=1).astype(float)
    return agree, size, (size == 0).astype(float), (rows == 1).astype(float)


def tune(stable: list, margin=D["margin"]) -> dict:
    """Per signal: margin x the largest value on the stable tuning streams, rounded up to 3 decimals."""
    return {s: float(np.ceil(margin * max(sig[s].max() for sig in stable) * 1000) / 1000) for s in SIGNALS}


def live_setup(seed=CFG["split"]["seed"]):
    """The live model with its conformal thresholds and the non-test patients it was not trained on (val, calib)."""
    model, parts = load_model(ART / "model.json"), load_splits(seed)[0]
    conf = json.loads((ART / "conformal.json").read_text(encoding="utf-8"))
    X, y = (np.vstack([parts["val"][0], parts["calib"][0]]), np.concatenate([parts["val"][1], parts["calib"][1]]))
    return (lambda Z: predict_proba(model, Z)), conf, X, y


def held_out_setup(new, seed=CFG["split"]["seed"]):
    """A separate net trained, temperature scaled and calibrated without disease `new` (this experiment only).
    Its stream adds the training patients of `new`, which this net never saw."""
    parts = load_splits(seed)[0]
    keep = {k: (X[y != new], y[y != new]) for k, (X, y) in parts.items()}
    es = es_val(*keep["val"])
    net = train_net(*keep["train"], *es, seed)[0]
    T = fit_temperature(predict_logits(net, es[0]), es[1])

    def proba(Z):
        return softmax(predict_logits(net, Z), T)

    X = np.vstack([parts["val"][0], parts["calib"][0], parts["train"][0][parts["train"][1] == new]])
    y = np.concatenate([parts["val"][1], parts["calib"][1], parts["train"][1][parts["train"][1] == new]])
    return proba, calibrate_split(proba, *keep["calib"]), X, y


def run_stream(setup, seed, kind, new=-1, noise=0.0, thresholds=D["thresholds"]) -> dict:
    """One stream: when the alert fires, whether it is false (stable stream or before the change), cases until it."""
    proba, conf, X, y = setup
    t, signal = first_alert(signals(*outcomes(proba, conf, *simulate(X, y, seed, kind, new, noise))), thresholds)
    change = None if kind == "stable" else D["change"]
    false = t is not None and (change is None or t < change)
    return {"alert_case": t, "signal": signal, "false_alert": false, "detected": t is not None and not false,
            "cases_to_alert": t - change + 1 if t is not None and not false else np.nan}


def main():
    _, classes = load_splits(CFG["split"]["seed"])
    new = classes.index(D["new_disease"])
    live, held = live_setup(), held_out_setup(new)
    stable = [signals(*outcomes(live[0], live[1], *simulate(*live[2:], s))) for s in D["tune_seeds"]]
    tuned = tune(stable)
    print(f"{LABEL}\ntuned on seeds {D['tune_seeds']}: {tuned}  (config: {D['thresholds']})")
    scenarios = {"stable (live model)": (live, "stable", -1), "symptom mix (live model)": (live, "mix", -1),
                 "stable (model without new disease)": (held, "stable", new),
                 f"new disease {D['new_disease']} (model without it)": (held, "new", new)}
    rows = [{"scenario": name, "label_noise": noise, "seeds": part, "seed": s,
             **run_stream(setup, s, kind, new_, noise, tuned)}
            for part in ("tune", "test") for noise in (0.0, D["label_noise"])
            for name, (setup, kind, new_) in scenarios.items() for s in D[f"{part}_seeds"]]
    runs = pd.DataFrame(rows)
    (ROOT / "logs").mkdir(exist_ok=True)
    runs.to_csv(ROOT / "logs" / "drift_streams.csv", index=False)
    table = runs.groupby(["seeds", "scenario", "label_noise"], sort=False).agg(
        streams=("seed", "size"), detected=("detected", "sum"), false_alerts=("false_alert", "sum"),
        cases_to_alert_mean=("cases_to_alert", "mean"), cases_to_alert_std=("cases_to_alert", "std"),
        signals=("signal", lambda s: " ".join(sorted(s.dropna().unique())))).reset_index()
    table.insert(0, "data", "simulated")
    table.to_csv(ROOT / "eval" / "drift.csv", index=False)
    print(table.drop(columns="data").round(1).to_string(index=False))


if __name__ == "__main__":
    main()
