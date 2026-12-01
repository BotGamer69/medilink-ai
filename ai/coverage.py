"""Calibrate conformal thresholds on calib and report coverage and set size on val over all split seeds."""
import numpy as np
import pandas as pd

from ai import conformal
from ai.calibrate import fit_temperature, softmax
from ai.config import CFG, ROOT
from ai.data_prep import load_splits
from ai.masking import M, eval_mask
from ai.tristate_net import es_val, predict_logits, train_net

C = CFG["conformal"]


def masked_copies(X, y, seed):
    """Masked copies of every patient at every hidden level, with a drawn said-no count.
    Returns rows, labels, patient index and hidden level per row."""
    levels, k = M["eval_levels"], M["eval_copies"]
    Xm = np.vstack([eval_mask(X, level, seed, say_no=C["say_no"]) for level in levels])
    patient = np.tile(np.repeat(np.arange(len(y)), k), len(levels))
    return Xm, y[patient], patient, np.repeat(levels, len(y) * k)


def calibrate_split(proba_fn, X, y) -> dict:
    """Conformal thresholds from one calib split; proba_fn gives temperature scaled probabilities."""
    Xm, ym, patient, _ = masked_copies(X, y, C["calib_seed"])
    return conformal.calibrate(proba_fn(Xm), ym, (Xm != 0).sum(axis=1), patient,
                               C["alphas"], C["group_edges"], C["min_group_patients"])


def coverage_rows(p, y, known, level, conf):
    """One row per alpha, method and slice (all, known-symptom group, hidden level)."""
    g, edges = conformal.group_of(known, conf["group_edges"]), conf["group_edges"]
    names = [f"{a}-{b - 1}" for a, b in zip(edges, edges[1:])] + [f"{edges[-1]}+"]
    slices = {("all", "all"): np.ones(len(y), bool),
              **{("known", name): g == i for i, name in enumerate(names)},
              **{("hidden %", f"{int(h * 100)}"): level == h for h in M["eval_levels"]}}
    for alpha in conf["alphas"]:
        for method, mondrian in (("mondrian", True), ("pooled", False)):
            sets = conformal.predict_sets(p, known, conf, alpha, mondrian)
            hit, size = sets[np.arange(len(y)), y], sets.sum(axis=1)
            for (by, value), m in slices.items():
                yield {"alpha": alpha, "by": by, "value": value, "method": method,
                       "coverage": hit[m].mean(), "set_size": size[m].mean(), "refer": (size[m] == 0).mean()}


def run_seed(seed):
    """Train the net for one split seed as in the model comparison, calibrate on calib, measure on val."""
    parts, _ = load_splits(seed)
    Xes, yes = es_val(*parts["val"])
    net, _ = train_net(*parts["train"], Xes, yes, seed)
    T = fit_temperature(predict_logits(net, Xes), yes)

    def proba(X):
        return softmax(predict_logits(net, X), T)

    conf = calibrate_split(proba, *parts["calib"])
    print(f"seed {seed}: T {T:.3f}, calib patients per group {conf['group_patients']}")
    Xm, y, _, level = masked_copies(*parts["val"], M["eval_seed"])
    return pd.DataFrame(coverage_rows(proba(Xm), y, (Xm != 0).sum(axis=1), level, conf))


def main():
    runs = pd.concat([run_seed(s) for s in CFG["split"]["seeds"]])
    agg = runs.groupby(["alpha", "by", "value", "method"], sort=False).agg(["mean", "std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.to_csv(ROOT / "eval" / "conformal.csv")
    shown = pd.DataFrame({m: [f"{a:.3f} ± {b:.3f}" for a, b in zip(agg[f"{m}_mean"], agg[f"{m}_std"])]
                          for m in ("coverage", "set_size", "refer")}, index=agg.index)
    print(shown.to_string())


if __name__ == "__main__":
    main()
