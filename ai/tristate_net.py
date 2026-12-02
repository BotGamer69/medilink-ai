"""Three-state MLP (present +1, said no -1, unknown 0) with fresh masking every epoch, compared with the baselines on val."""
import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from ai.baselines import METRICS, aggregate, export_nb, show
from ai.calibrate import fit_temperature, nll, softmax
from ai.config import CFG, ROOT
from ai.data_prep import load_splits, symptom_names
from ai.masking import M, eval_mask, train_mask
from ai.metrics import evaluate

N = CFG["net"]
NET, NB = "Tri-state MLP (T-scaled)", "Naive Bayes"
VARIANTS = {"Tri-state MLP": True, "MLP, said-no as unknown": False}  # name: keep "said no" answers


def make_net(seed, n_in=131, n_out=41, layers=N["layers"], dropout=N["dropout"]):
    """MLP n_in -> layers -> n_out, ReLU and dropout after every hidden layer, seeded initial weights."""
    torch.manual_seed(seed)
    sizes = [n_in, *layers]
    hidden = [m for a, b in zip(sizes, sizes[1:]) for m in (nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout))]
    return nn.Sequential(*hidden, nn.Linear(sizes[-1], n_out))


def predict_logits(net, X):
    """Logits in eval mode (dropout off)."""
    net.eval()
    with torch.no_grad():
        return net(torch.as_tensor(X, dtype=torch.float32)).numpy()


def as_input(X, keep_no):
    """Masked rows as the net sees them; without "said no" every -1 becomes unknown (0)."""
    return X if keep_no else np.maximum(X, 0)


def es_val(X, y, keep_no=True, seed=N["es_seed"]):
    """Fixed masked val copies at every eval level for early stopping and temperature fitting."""
    Xm = np.vstack([eval_mask(X, level, seed) for level in M["eval_levels"]])
    return as_input(Xm, keep_no), np.tile(np.repeat(y, M["eval_copies"]), len(M["eval_levels"]))


def run_epoch(net, opt, X, y, rng, gen, keep_no=True, copies=1, batch=N["batch_size"]):
    """One pass over `copies` freshly masked copies of X (a mask drawn per copy), shuffled mini-batches of cross entropy."""
    Xm = torch.as_tensor(as_input(train_mask(np.tile(X, (copies, 1)), rng), keep_no))
    yt = torch.tensor(np.tile(y, copies))
    net.train()
    for idx in torch.randperm(len(Xm), generator=gen).split(batch):
        opt.zero_grad()
        nn.functional.cross_entropy(net(Xm[idx]), yt[idx]).backward()
        opt.step()


def train_net(X, y, Xv, yv, seed, keep_no=True, epochs=N["max_epochs"], patience=N["patience"], n_out=41):
    """Adam on cross entropy, a fresh mask every epoch; stop after `patience` epochs without a lower
    val loss and restore the best weights. Returns the net and the val loss per epoch."""
    net, rng = make_net(seed, X.shape[1], n_out), np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=N["lr"])
    hist = []
    for _ in range(epochs):
        run_epoch(net, opt, X, y, rng, gen, keep_no)
        hist.append(nll(predict_logits(net, Xv), yv))
        if np.argmin(hist) == len(hist) - 1:
            best = copy.deepcopy(net.state_dict())
        elif len(hist) - 1 - np.argmin(hist) >= patience:
            break
    net.load_state_dict(best)
    return net, hist


def save_net(path, net, T, symptoms, classes):
    """Weights plus everything needed to use them: temperature, version, symptom order, classes, shape."""
    torch.save({"state_dict": net.state_dict(), "temperature": T, "version": CFG["model_version"],
                "symptoms": symptoms, "classes": classes, "layers": N["layers"], "dropout": N["dropout"]}, path)


def load_net(path):
    """Rebuild a saved net; returns (net, metadata)."""
    meta = torch.load(path)
    net = make_net(0, len(meta["symptoms"]), len(meta["classes"]), meta["layers"], meta["dropout"])
    net.load_state_dict(meta.pop("state_dict"))
    return net, meta


def run_seed(seed):
    """Train both variants on one split seed; val metrics before and after temperature scaling."""
    parts, _ = load_splits(seed)
    Xv, yv = parts["val"]
    rows, nets = [], {}
    for name, keep_no in VARIANTS.items():
        Xes, yes = es_val(Xv, yv, keep_no)
        net, hist = train_net(*parts["train"], Xes, yes, seed, keep_no)
        T = fit_temperature(predict_logits(net, Xes), yes)
        nets[name] = net, T
        for level in M["eval_levels"]:
            z = predict_logits(net, as_input(eval_mask(Xv, level, M["eval_seed"]), keep_no))
            for tag, t in (("raw", 1.0), ("T-scaled", T)):
                rows.append({"model": f"{name} ({tag})", "hidden": level, "T": t, "best_epoch": np.argmin(hist) + 1,
                             **evaluate(softmax(z, t), np.repeat(yv, M["eval_copies"]))})
    return pd.DataFrame(rows), nets


def select_main(agg, net=NET, nb=NB):
    """Selection rule on val means: the net qualifies by top-3 at 50% hidden; then top-1 at 75% hidden decides
    if the gap exceeds the larger std, else the lower ECE at 75% hidden. Returns (winner, reason)."""
    r = agg.set_index(["model", "hidden"])
    if r.loc[(net, 0.5), "top3_mean"] < N["qualify_top3_50"]:
        return nb, f"net top-3 at 50% hidden {r.loc[(net, 0.5), 'top3_mean']:.3f} < {N['qualify_top3_50']}"
    gap = r.loc[(net, 0.75), "top1_mean"] - r.loc[(nb, 0.75), "top1_mean"]
    band = max(r.loc[(net, 0.75), "top1_std"], r.loc[(nb, 0.75), "top1_std"])
    if abs(gap) > band:
        return (net if gap > 0 else nb), f"top-1 at 75% hidden differs by {gap:+.3f}, more than one std ({band:.3f})"
    e75, e_all = (r.xs(0.75, level="hidden").ece_mean, agg.groupby("model").ece_mean.mean())
    win = net if e75[net] < e75[nb] else nb
    other = net if e_all[net] < e_all[nb] else nb
    return win, (f"top-1 at 75% hidden within one std ({gap:+.3f}, std {band:.3f}); ECE at 75% {e75[net]:.3f} net vs "
                 f"{e75[nb]:.3f} NB; mean ECE over levels {e_all[net]:.3f} vs {e_all[nb]:.3f}"
                 + ("" if other == win else " (FLAG: mean ECE points the other way)"))


def main():
    runs, nets = zip(*[run_seed(s) for s in CFG["split"]["seeds"]])
    net_agg = aggregate(pd.concat(runs), (*METRICS, "T", "best_epoch"))
    agg = pd.concat([net_agg, pd.read_csv(ROOT / "eval" / "baselines.csv")], ignore_index=True)
    agg.to_csv(ROOT / "eval" / "tristate.csv", index=False)
    print(show(agg))
    print(show(net_agg[net_agg.hidden == 0], ("T", "best_epoch")))
    print("main model: %s (%s)" % select_main(agg))
    dev = CFG["split"]["seed"]
    net42 = dict(zip(CFG["split"]["seeds"], nets))[dev]["Tri-state MLP"]
    save_net(ROOT / "artifacts" / "tristate.pt", *net42, symptom_names(), load_splits(dev)[1])
    export_nb(ROOT / "artifacts" / "naive_bayes.npz")


if __name__ == "__main__":
    main()
