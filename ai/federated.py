"""Federated averaging over simulated clinics, compared with central and local only training on val."""
import hashlib
import shutil
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from ai.baselines import METRICS
from ai.calibrate import fit_temperature, softmax
from ai.config import CFG, ROOT
from ai.coverage import calibrate_split
from ai.data_prep import load_splits, symptom_names
from ai.export import ART, export_model, write_json
from ai.masking import M, eval_mask
from ai.metrics import evaluate, top_k
from ai.registry import add_candidate, data_hash, read, val_metrics
from ai.tristate_net import es_val, make_net, predict_logits, run_epoch, train_net

F = CFG["federated"]
GRID = [{"lr": lr, "epochs": e, "copies": F["copies"], "batch": F["batch"]} for lr in F["lrs"] for e in F["local_epochs"]]
FIRST = "federated, 1 pass, too few local steps"
CACHE = ROOT / "logs" / "federated_tasks"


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


def norm(update) -> float:
    """L2 norm of a whole update (all layers together)."""
    return float(np.sqrt(sum(float((u.astype(float) ** 2).sum()) for u in update)))


def clip(update, max_norm):
    """Scale a whole update down to an L2 norm of at most max_norm."""
    return [u * min(1.0, max_norm / norm(update)) for u in update]


def streams(seed, k):
    """Seeded mask and batch order streams of clinic k."""
    return np.random.default_rng([seed, k]), torch.Generator().manual_seed(seed * 100 + k)


def local_train(net, X, y, rng, gen, lr, epochs, copies, batch):
    """Plain training from the net's current weights: a new Adam; each epoch `copies` freshly masked copies."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(epochs):
        run_epoch(net, opt, X, y, rng, gen, copies=copies, batch=batch)
    return net


def federate(clinics, seed, recipe, rounds=F["rounds"], clipped=False, track=lambda net: None):
    """FedAvg from one shared initialisation. Each round every clinic trains from the global weights with the recipe
    and sends only its weight update; the global model adds the patient weighted mean update. Clipped: every update
    is bounded by clip x the round's median update norm, plus Gaussian noise of std noise x bound per weight.
    A single clinic is local only training with the same recipe. Returns the net and track(net) after every round."""
    net, counts = make_net(seed), [len(y) for _, y in clinics]
    clinic_streams = [streams(seed, k) for k in range(len(clinics))]
    noise_rng, history = np.random.default_rng([seed, len(clinics)]), []
    for _ in range(rounds):
        start, updates = get_params(net), []
        for (X, y), (rng, gen) in zip(clinics, clinic_streams):
            set_params(net, start)
            updates.append([a - b for a, b in zip(get_params(local_train(net, X, y, rng, gen, **recipe)), start)])
        if clipped:
            bound = F["clip"] * np.median([norm(u) for u in updates])
            updates = [[a + noise_rng.normal(0, F["noise"] * bound, a.shape) for a in clip(u, bound)] for u in updates]
        set_params(net, [s + u for s, u in zip(start, fedavg(updates, counts))])
        history.append(track(net))
    return net, history


@lru_cache
def data(split_seed, part="val"):
    """Train and the evaluated split (val, or test in the final evaluation) of one split seed, the early stopping
    copies (always val) and the pooled comparison copies of the evaluated split."""
    parts, _ = load_splits(split_seed)
    return parts["train"], parts[part], es_val(*parts["val"]), es_val(*parts[part], seed=M["eval_seed"])


def scores(net, d, **tags):
    """Val rows per hidden level after temperature scaling fit on the early stopping copies (as for the central net);
    d = data(split seed)."""
    _, (Xv, yv), es, _ = d
    T = fit_temperature(predict_logits(net, es[0]), es[1])
    return [{**tags, "hidden": level, "T": T, **evaluate(softmax(predict_logits(net, eval_mask(Xv, level, M["eval_seed"])),
                                                                 T), np.repeat(yv, M["eval_copies"]))}
            for level in M["eval_levels"]]


def task(split_seed, partition, alpha, method, recipe, part="val", rounds=F["rounds"]):
    """Val rows of one method for one split seed and one PARTITION seed (the Dirichlet draw); federated methods also
    return top-1 and top-3 per round. Local only gives the mean and the worst clinic on the FULL val set (worst = the
    lowest top-1, top-3 and macro F1 and the highest ECE any clinic reached, per hidden level)."""
    d = data(split_seed, part)
    (X, y), _, es, (Xa, ya) = d
    tags = {"method": method, "split_seed": split_seed, "partition": partition, "alpha": alpha, **recipe}
    seed = split_seed * 100 + partition
    if method == "central, early stopping":
        return scores(train_net(X, y, *es, split_seed)[0], d, model=method, **tags), []
    if method == "central, same recipe":
        return scores(federate([(X, y)], seed, recipe, rounds)[0], d, model=method, **tags), []
    clinic = dirichlet_split(y, [split_seed, partition], alpha)
    clinics = [(X[clinic == k], y[clinic == k]) for k in range(F["clinics"])]
    if method == "local only":
        rows = pd.DataFrame([r for c in clinics for r in scores(federate([c], seed, recipe, rounds)[0], d)])
        g = rows.groupby("hidden")
        worst = g[list(METRICS)].min().assign(ece=g["ece"].max())
        return [{**tags, "model": f"local only, {name} (alpha {alpha})", "hidden": h, **r}
                for name, table in (("mean", g[list(METRICS)].mean()), ("worst clinic", worst))
                for h, r in table.iterrows()], []

    def acc(net):
        z = predict_logits(net, Xa)
        return {"top1": top_k(z, ya, 1), "top3": top_k(z, ya, 3)}

    name = f"{method} (alpha {alpha})"
    net, hist = federate(clinics, seed, recipe, rounds, clipped="clipped" in method, track=acc)
    return scores(net, d, model=name, **tags), [{**tags, "model": name, "round": r + 1, **h}
                                                          for r, h in enumerate(hist)]


def cached_task(*args):
    """task() with its result kept in logs until the run ends, so a run stopped by the laptop (memory) can resume."""
    path = CACHE / (hashlib.sha1(repr(args).encode()).hexdigest() + ".pkl")
    if not path.exists():
        pd.to_pickle(task(*args), path)
    return pd.read_pickle(path)


def run(tasks):
    """All tasks in parallel processes with one torch thread each; returns (val rows, round rows)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    with Pool(F["workers"], initializer=torch.set_num_threads, initargs=(1,)) as pool:
        out = pool.starmap(cached_task, tasks)
    return pd.DataFrame([r for rows, _ in out for r in rows]), pd.DataFrame([r for _, c in out for r in c])


def summary(rows, by=("model", "hidden")):
    """Mean over split seeds per partition seed, then mean and std over partition seeds (central rows carry their
    split seed as partition, so their std is over split seeds)."""
    per = rows.groupby([*by, "partition"], sort=False)[[*METRICS, "T"]].mean()
    out = per.groupby(list(by), sort=False).agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index()


def choose(table):
    """Per method and alpha, the recipe with the best mean top-3 at 50% hidden in a tuning table."""
    at50 = table[table.hidden == 0.5]
    best = at50.loc[at50.groupby(["method", "alpha"]).top3_mean.idxmax()]
    return {(m, a): {"lr": float(lr), "epochs": int(e), "copies": F["copies"], "batch": F["batch"]}
            for m, a, lr, e in zip(best.method, best.alpha, best.lr, best.epochs)}


def tune():
    """Per method and alpha, the recipe with the best mean val top-3 at 50% hidden on the tuning partition seeds."""
    tasks = [(s, p, a, m, r) for s in CFG["split"]["seeds"] for p in F["partition_tune"] for a in F["alphas"]
             for m in ("federated", "local only") for r in GRID]
    rows, _ = run(tasks)
    table = summary(rows[~rows.model.str.contains("worst")], ("method", "alpha", "lr", "epochs", "hidden"))
    table.to_csv(ROOT / "eval" / "federated_tuning.csv", index=False)
    print(table[table.hidden == 0.5].pivot_table(index=["lr", "epochs"], columns=["method", "alpha"],
                                                  values="top3_mean").round(3).to_string())
    return choose(table)


def register_candidate(recipe, split_seed=CFG["split"]["seed"], partition=F["partition_test"][0]):
    """Train the federated model of one split and partition and record it as a candidate; live files stay as they are."""
    (X, y), (Xv, yv), es, _ = data(split_seed)
    clinic = dirichlet_split(y, [split_seed, partition], F["alpha"])
    net, _ = federate([(X[clinic == k], y[clinic == k]) for k in range(F["clinics"])], split_seed * 100 + partition,
                      recipe)
    T = fit_temperature(predict_logits(net, es[0]), es[1])

    def proba(Z):
        return softmax(predict_logits(net, Z), T)

    parts, classes = load_splits(split_seed)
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
        f"{F['clinics']} simulated clinics (alpha {F['alpha']}, partition seed {partition}), temperature scaled",
        "recipe": recipe, "split_seed": split_seed, "data_hash": data_hash(X, y),
        "val": val_metrics(proba, conf, Xv, yv), "temperature": T,
        "files": [f"candidates/{version}/model.json", f"candidates/{version}/conformal.json"]})


def main():
    chosen = tune()
    print("chosen:", chosen)
    first, fed = F["first_recipe"], chosen[("federated", F["alpha"])]
    seeds, parts = CFG["split"]["seeds"], F["partition_test"]
    tasks = [(s, s, F["alpha"], m, fed) for s in seeds for m in ("central, early stopping", "central, same recipe")]
    tasks += [(s, p, a, m, chosen[(m, a)]) for s in seeds for p in parts for a in F["alphas"]
              for m in ("federated", "local only")]
    tasks += [(s, p, a, FIRST, first) for s in seeds for p in parts for a in F["alphas"]]
    tasks += [(s, p, F["alpha"], "federated, clipped + noise", fed) for s in seeds for p in parts]
    rows, curves = run(tasks)
    table = summary(rows)
    table.to_csv(ROOT / "eval" / "federated.csv", index=False)
    rounds = curves.groupby(["model", "round"], sort=False)[["top1", "top3"]].agg(["mean", "std"])
    rounds.columns = [f"{m}_{s}" for m, s in rounds.columns]
    rounds.reset_index().to_csv(ROOT / "eval" / "federated_rounds.csv", index=False)
    shown = table[table.hidden.isin([0.0, 0.5])]
    print(pd.DataFrame({"model": shown.model, "hidden %": (shown.hidden * 100).astype(int),
                        **{m: [f"{a:.3f} ± {b:.3f}" for a, b in zip(shown[f"{m}_mean"], shown[f"{m}_std"])]
                           for m in ("top1", "top3", "ece", "T")}}).to_string(index=False))
    entry = register_candidate(fed)
    live = next(m for m in read(ART / "registry.json")["models"] if m["version"] == entry["parent"])
    print(f"candidate {entry['version']} val {entry['val']} vs live {live['version']} val {live['val']}")
    shutil.rmtree(CACHE)


if __name__ == "__main__":
    main()
