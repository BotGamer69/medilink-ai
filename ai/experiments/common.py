"""Shared pieces of the final evaluation: the one-time test guard, per seed trained models, tables and figures."""
import datetime
import json
from functools import lru_cache

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ai.baselines import make_models, masked_train  # noqa: E402
from ai.calibrate import fit_temperature, softmax  # noqa: E402
from ai.config import CFG, ROOT  # noqa: E402
from ai.coverage import calibrate_split  # noqa: E402
from ai.data_prep import load_splits  # noqa: E402
from ai.export import likelihoods  # noqa: E402
from ai.masking import M, eval_mask  # noqa: E402
from ai.export import ART  # noqa: E402
from ai.tristate_net import as_input, es_val, load_net, predict_logits, train_net  # noqa: E402

EV = CFG["evaluation"]
SEEDS = [CFG["split"]["seed"]]  # final evaluation: one split seed only
MARKER = ROOT / EV["marker"]
CACHE = ROOT / EV["cache"]
LEVELS = M["eval_levels"]
MODE = {"epochs": CFG["net"]["max_epochs"], "limit": None, "cache": CACHE}  # smoke test: few epochs, few patients


def claim_test(marker=MARKER):
    """The test split is evaluated once: refuse while the marker exists, else write it before the first look."""
    if marker.exists():
        raise SystemExit(f"{marker} exists: the test split was already used. Delete it only to rerun after a bug, "
                         "and record the rerun and its reason.")
    marker.write_text(json.dumps({"started": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")


def finish_test(marker=MARKER):
    marker.write_text(json.dumps({**json.loads(marker.read_text()),
                                  "finished": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")


def summarise(df, by, cols):
    """Mean and std over split seeds per group, columns named <col>_mean and <col>_std."""
    agg = df.groupby(by, sort=False)[list(cols)].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    return agg.reset_index()


def pretty(agg):
    """The summary with each mean and std pair shown as 'mean ± std'."""
    out = agg[[c for c in agg.columns if not c.endswith(("_mean", "_std"))]].copy()
    for c in agg.columns[agg.columns.str.endswith("_mean")]:
        out[c[:-5]] = [f"{a:.3f}" if np.isnan(s) else f"{a:.3f} ± {s:.3f}"
                       for a, s in zip(agg[c], agg[c[:-5] + "_std"])]
    return out


class Run:
    """One evaluation run: reads `split` (val for the smoke test, test for the final run), writes under `out`."""

    def __init__(self, split, out=None):
        self.split = split
        self.out = out or (ROOT / "eval" if split == "test" else ROOT / "logs" / "smoke")
        (self.out / "figures").mkdir(parents=True, exist_ok=True)

    def table(self, name, df, show=True):
        """Write <out>/<name>.csv and print a compact version of it."""
        df.to_csv(self.out / f"{name}.csv", index=False)
        if show:
            print(f"-- {name}\n{pretty(df).round(3).to_string(index=False)}")

    def figure(self, name, fig):
        fig.savefig(self.out / "figures" / f"{name}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)


def masked(X, y, level):
    """The seeded masked copies of every patient at one hidden level, and their labels."""
    return eval_mask(X, level, M["eval_seed"]), np.repeat(y, M["eval_copies"])


def cached(name, build):
    """build() once, kept on disk: training never sees the evaluated split, so the dry run's models are reused."""
    path = MODE["cache"] / f"{name}.pkl"
    if not path.exists():
        MODE["cache"].mkdir(parents=True, exist_ok=True)
        pd.to_pickle(build(), path)
    return pd.read_pickle(path)


def proba_fn(d, temperature=None):
    """Probabilities of a fitted net dict (T-scaled unless a temperature is given)."""
    T = d["T"] if temperature is None else temperature
    return lambda X: softmax(predict_logits(d["net"], as_input(X, d["keep_no"])), T)


def fit_net(parts, seed, keep_no=True, drop=()):
    """Train as in the model comparison (without the diseases in `drop`), fit the temperature on val and calibrate
    conformal thresholds on calib."""
    keep = {k: (X[~np.isin(y, drop)], y[~np.isin(y, drop)]) for k, (X, y) in parts.items()}
    es = es_val(*keep["val"], keep_no)
    net = train_net(*keep["train"], *es, seed, keep_no, epochs=MODE["epochs"])[0]
    d = {"net": net, "T": fit_temperature(predict_logits(net, es[0]), es[1]), "keep_no": keep_no}
    return {**d, "conf": calibrate_split(proba_fn(d), *keep["calib"])}


def fit_baselines(parts, seed):
    """The four baselines trained on freshly masked copies of the training patients."""
    X, y = masked_train(*parts["train"], seed)
    return {name: model.fit(X, y) for name, model in make_models(seed).items()}


def unseen_classes(n_classes=41):
    """The diseases left out for the unknown disease test, drawn by a fixed seed."""
    return np.sort(np.random.default_rng(EV["unseen"]["seed"]).choice(n_classes, EV["unseen"]["count"], replace=False))


def live_net():
    """The live three-state net with its temperature and conformal thresholds, as saved in artifacts."""
    net, meta = load_net(ART / "tristate.pt")
    return {"net": net, "T": meta["temperature"], "keep_no": True,
            "conf": json.loads((ART / "conformal.json").read_text(encoding="utf-8"))}


@lru_cache
def models(seed):
    """Everything for one split seed: the splits, the live three-state net, the same net trained with "no" as
    unknown, the four baselines, the net without the unseen diseases and the question likelihoods."""
    parts, classes = load_splits(seed)
    if MODE["limit"]:
        parts = {k: (X[:MODE["limit"]], y[:MODE["limit"]]) for k, (X, y) in parts.items()}
    return {"parts": parts, "classes": classes, "three": live_net(),
            "no_unknown": cached(f"no_unknown_{seed}", lambda: fit_net(parts, seed, keep_no=False)),
            "unseen": cached(f"unseen_{seed}", lambda: fit_net(parts, seed, drop=unseen_classes())),
            "base": cached(f"base_{seed}", lambda: fit_baselines(parts, seed)),
            "lik": likelihoods(*parts["train"], len(classes))}
