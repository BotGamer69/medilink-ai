"""Federated averaging over simulated clinics, compared with central and local only training on val."""
import numpy as np
import pandas as pd
import torch

from ai.baselines import METRICS, aggregate, show
from ai.calibrate import fit_temperature, softmax
from ai.config import CFG, ROOT
from ai.coverage import calibrate_split
from ai.data_prep import load_splits, symptom_names
from ai.export import ART, export_model, write_json
from ai.masking import M, eval_mask
from ai.metrics import evaluate, top_k
from ai.registry import add_candidate, data_hash, read, val_metrics
from ai.tristate_net import N, es_val, make_net, predict_logits, run_epoch, train_net

F = CFG["federated"]


def dirichlet_split(y, seed, alpha=F["alpha"], clinics=F["clinics"], min_patients=F["min_patients"], tries=1000):
    """Clinic index per unique patient (before any masking, so all masked copies of a patient stay in one clinic).
    Each disease's patients, in seeded random order, are cut at its clinic shares drawn from Dirichlet(alpha);
    the whole draw is repeated from the same seeded stream until every clinic has min_patients."""
    rng = np.random.default_rng(seed)
    for _ in range(tries):
        order = np.lexsort((rng.random(len(y)), y))  # by disease, random within disease
        rank = np.empty(len(y))
        rank[order] = np.arange(len(y)) - np.searchsorted(y[order], y[order])
        pos = (rank + 0.5) / np.bincount(y)[y]  # place of the patient within its disease, in (0, 1)
        edges = np.cumsum(rng.dirichlet(np.full(clinics, alpha), y.max() + 1), axis=1)
        clinic = np.minimum((pos[:, None] > edges[y]).sum(axis=1), clinics - 1)
        if np.bincount(clinic, minlength=clinics).min() >= min_patients:
            return clinic
    raise RuntimeError(f"no split with {min_patients} patients per clinic in {tries} draws")


def get_params(net):
    return [p.detach().numpy().copy() for p in net.parameters()]


def set_params(net, params):
    with torch.no_grad():
        for p, v in zip(net.parameters(), params):
            p.copy_(torch.as_tensor(v))


def fedavg(updates, counts):
    """Per layer, the mean of the clinics' arrays weighted by their patient counts."""
    w = np.asarray(counts, float) / np.sum(counts)
    return [np.tensordot(w, np.stack(layer), axes=1) for layer in zip(*updates)]


def clip(update, max_norm):
    """Scale a whole update (all layers together) down to an L2 norm of at most max_norm."""
    norm = np.sqrt(sum(float((u.astype(float) ** 2).sum()) for u in update))
    return [u * min(1.0, max_norm / norm) for u in update]


def streams(seed, k):
    """Seeded mask and batch order streams of clinic k."""
    return np.random.default_rng([seed, k]), torch.Generator().manual_seed(seed * 100 + k)


def local_train(net, X, y, epochs, rng, gen):
    """Plain training from the net's current weights: a new Adam, a fresh mask every epoch."""
    opt = torch.optim.Adam(net.parameters(), lr=N["lr"])
    for _ in range(epochs):
        run_epoch(net, opt, X, y, rng, gen)
    return net


def federate(clinics, seed, rounds=F["rounds"], epochs=F["local_epochs"], max_norm=None, noise=0.0,
             track=lambda net: None):
    """FedAvg from one shared initialisation. Each round every clinic trains from the global weights and sends
    only its weight update (optionally clipped, plus Gaussian noise of std noise * max_norm); the global model
    adds the patient weighted mean update. Returns the net and track(net) after every round."""
    net, counts = make_net(seed), [len(y) for _, y in clinics]
    clinic_streams = [streams(seed, k) for k in range(len(clinics))]
    noise_rng, history = np.random.default_rng([seed, len(clinics)]), []
    for _ in range(rounds):
        start, updates = get_params(net), []
        for (X, y), (rng, gen) in zip(clinics, clinic_streams):
            set_params(net, start)
            update = [a - b for a, b in zip(get_params(local_train(net, X, y, epochs, rng, gen)), start)]
            if max_norm:
                update = [u + noise_rng.normal(0, noise * max_norm, u.shape) for u in clip(update, max_norm)]
            updates.append(update)
        set_params(net, [s + u for s, u in zip(start, fedavg(updates, counts))])
        history.append(track(net))
    return net, history


def scores(net, es, Xv, yv, **tags):
    """Val rows per hidden level after temperature scaling fit on the early stopping copies (as for the central net)."""
    T = fit_temperature(predict_logits(net, es[0]), es[1])
    return [{**tags, "hidden": level, "T": T, **evaluate(softmax(predict_logits(net, eval_mask(Xv, level, M["eval_seed"])),
                                                                 T), np.repeat(yv, M["eval_copies"]))}
            for level in M["eval_levels"]]


def own(es, y):
    """The early stopping copies of the diseases a clinic has seen: its own validation data."""
    keep = np.isin(es[1], y)
    return es[0][keep], es[1][keep]


def local_only(clinics, es, Xv, yv, seed, alpha):
    """Each clinic trains alone as the central net does, with early stopping and temperature on val copies of its own
    diseases (other diseases would stop it almost at once); mean and worst clinic on the FULL val set.
    Worst = the lowest top-1, top-3 and macro F1 and the highest ECE any clinic reached, per hidden level."""
    rows = pd.DataFrame([r for X, y in clinics for r in scores(train_net(X, y, *own(es, y), seed)[0], own(es, y), Xv, yv)])
    g = rows.groupby("hidden")
    worst = g[list(METRICS)].min().assign(ece=g["ece"].max())
    return [{"model": f"local only, {name} (alpha {alpha})", "hidden": h, **r}
            for name, table in (("mean", g[list(METRICS)].mean()), ("worst clinic", worst)) for h, r in table.iterrows()]


def run_seed(seed):
    """Central, federated (both alphas, plus clipped and noisy updates at the default alpha) and local only."""
    parts, _ = load_splits(seed)
    (X, y), (Xv, yv) = parts["train"], parts["val"]
    es, (Xa, ya) = es_val(Xv, yv), es_val(Xv, yv, seed=M["eval_seed"])

    def acc(net):
        z = predict_logits(net, Xa)
        return {"top1": top_k(z, ya, 1), "top3": top_k(z, ya, 3)}

    rows = scores(train_net(X, y, *es, seed)[0], es, Xv, yv, model="central, early stopping")
    budget = local_train(make_net(seed), X, y, F["rounds"] * F["local_epochs"], *streams(seed, 0))
    rows += scores(budget, es, Xv, yv, model=f"central, {F['rounds'] * F['local_epochs']} epochs (same budget)")
    curves, nets = [], {}
    for alpha in F["alphas"]:
        clinic = dirichlet_split(y, seed, alpha)
        clinics = [(X[clinic == k], y[clinic == k]) for k in range(F["clinics"])]
        n, d = np.bincount(clinic), [len(np.unique(c[1])) for c in clinics]
        print(f"seed {seed} alpha {alpha}: patients per clinic {min(n)}-{max(n)}, diseases per clinic {min(d)}-{max(d)}")
        runs = {f"federated (alpha {alpha})": {}}
        if alpha == F["alpha"]:
            runs[f"federated, clipped + noise (alpha {alpha})"] = {"max_norm": F["clip"], "noise": F["noise"]}
        for name, kw in runs.items():
            nets[name], hist = federate(clinics, seed, track=acc, **kw)
            rows += scores(nets[name], es, Xv, yv, model=name)
            curves += [{"model": name, "round": r + 1, **h} for r, h in enumerate(hist)]
        rows += local_only(clinics, es, Xv, yv, seed, alpha)
    return pd.DataFrame(rows), pd.DataFrame(curves), nets[f"federated (alpha {F['alpha']})"]


def register_candidate(net, seed=CFG["split"]["seed"]):
    """Save the federated model beside the live one and record it as a candidate; the live files stay as they are."""
    parts, classes = load_splits(seed)
    es = es_val(*parts["val"])
    T = fit_temperature(predict_logits(net, es[0]), es[1])

    def proba(X):
        return softmax(predict_logits(net, X), T)

    version, folder = F["candidate"], ART / "candidates" / F["candidate"]
    folder.mkdir(parents=True, exist_ok=True)
    export_model(net, {"version": version, "temperature": T, "symptoms": symptom_names(), "classes": classes},
                 folder / "model.json")
    conf = calibrate_split(proba, *parts["calib"])  # calibration data held centrally (see report)
    write_json(folder / "conformal.json", {"version": version, "alpha": CFG["conformal"]["alpha"],
                                            "min_present": CFG["conformal"]["min_present"], **conf}, indent=1)
    registry = ART / "registry.json"
    return add_candidate(registry, {
        "version": version, "parent": read(registry)["current"], "type": f"three-state MLP, federated averaging over "
        f"{F['clinics']} simulated clinics (alpha {F['alpha']}), temperature scaled", "split_seed": seed,
        "data_hash": data_hash(*parts["train"]), "val": val_metrics(proba, conf, *parts["val"]), "temperature": T,
        "files": [f"candidates/{version}/model.json", f"candidates/{version}/conformal.json"]})


def main():
    runs, curves, nets = zip(*[run_seed(s) for s in CFG["split"]["seeds"]])
    agg = aggregate(pd.concat(runs), (*METRICS, "T"))
    agg.to_csv(ROOT / "eval" / "federated.csv", index=False)
    rounds = pd.concat(curves).groupby(["model", "round"], sort=False).agg(["mean", "std"])
    rounds.columns = [f"{m}_{s}" for m, s in rounds.columns]
    rounds.reset_index().to_csv(ROOT / "eval" / "federated_rounds.csv", index=False)
    print(show(agg[agg.hidden == 0.5], (*METRICS, "T")))
    print(rounds[rounds.index.get_level_values("round") % 5 == 0].round(3).to_string())
    entry = register_candidate(dict(zip(CFG["split"]["seeds"], nets))[CFG["split"]["seed"]])
    live = next(m for m in read(ART / "registry.json")["models"] if m["version"] == entry["parent"])
    print(f"candidate {entry['version']} val {entry['val']} vs live {live['version']} val {live['val']}")


if __name__ == "__main__":
    main()
