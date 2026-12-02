"""Accuracy and calibration at each hidden level, and robustness to wrongly reported symptoms."""
import numpy as np
import pandas as pd

from ai.baselines import METRICS, proba_all
from ai.experiments.common import EV, LEVELS, SEEDS, masked, models, plt, proba_fn, summarise
from ai.masking import M
from ai.metrics import evaluate, reliability, top_k

RAW, SCALED = "MLP (T = 1)", "MLP (T-scaled)"


def predictors(m):
    """name: probabilities of masked rows, for the four baselines and the net before and after temperature scaling."""
    base = {name: (lambda X, f=f: proba_all(f, X)) for name, f in m["base"].items()}
    return {**base, RAW: proba_fn(m["three"], 1.0), SCALED: proba_fn(m["three"])}


def add_wrong(Xm, X_true, k, seed):
    """Report k more symptoms present in every row, drawn from the symptoms the patient does not have and was not
    asked about. The same draw gives every model the same wrong symptoms (k = 2 extends k = 1)."""
    keys = np.where((Xm == 0) & (X_true == 0), np.random.default_rng(seed).random(Xm.shape), np.inf)
    out = Xm.copy()
    np.put_along_axis(out, np.argsort(keys, axis=1)[:, :k], 1, axis=1)
    return out


def reliability_figure(pairs):
    """Reliability diagram of the net before and after temperature scaling (probabilities pooled over seeds)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, (name, rows) in zip(axes, pairs.items()):
        p, y = np.vstack([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
        conf, acc, n = reliability(p, y)
        ax.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
        ax.plot(conf[n > 0], acc[n > 0], "o-", label="observed")
        ax.set(title=f"{name}, 50% symptoms hidden", xlabel="Confidence (highest probability)")
        ax.legend()
    axes[0].set_ylabel("Accuracy of the top prediction")
    return fig


def e1(run):
    """Four baselines and the net at every hidden level; table, top 3 chart and reliability diagram."""
    rows, rel = [], {RAW: [], SCALED: []}
    for seed in SEEDS:
        m = models(seed)
        masks = {level: masked(*m["parts"][run.split], level) for level in LEVELS}
        for name, f in predictors(m).items():
            for level, (Xm, y) in masks.items():
                p = f(Xm)
                rows.append({"model": name, "hidden": level, "seed": seed, **evaluate(p, y)})
                if level == 0.5 and name in rel:
                    rel[name].append((p, y))
    agg = summarise(pd.DataFrame(rows), ["model", "hidden"], METRICS)
    run.table("e1_accuracy", agg)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, g in agg[agg.model != RAW].groupby("model", sort=False):
        ax.errorbar(g.hidden * 100, g.top3_mean, g.top3_std, marker="o", capsize=3, label=name)
    ax.set(title="Top 3 accuracy as more symptoms are hidden (mean ± std over 5 splits)",
           xlabel="Symptoms hidden (%)", ylabel="Top 3 accuracy", xticks=[l * 100 for l in LEVELS])
    ax.legend()
    run.figure("e1_top3_vs_hidden", fig)
    run.figure("e1_reliability", reliability_figure(rel))


def e2(run):
    """Top 3 when 1 or 2 wrong symptoms are added, per model."""
    rows = []
    for seed in SEEDS:
        m = models(seed)
        X, y = m["parts"][run.split]
        Xm, ym = masked(X, y, EV["wrong_level"])
        X_true = np.repeat(X, M["eval_copies"], axis=0)
        for name, f in predictors(m).items():
            if name == RAW:
                continue
            base = top_k(f(Xm), ym, 3)
            for k in (0, *EV["wrong_symptoms"]):
                top3 = top_k(f(add_wrong(Xm, X_true, k, EV["wrong_seed"])), ym, 3) if k else base
                rows.append({"model": name, "wrong": k, "seed": seed, "top3": top3, "drop": base - top3})
    run.table("e2_wrong_symptoms", summarise(pd.DataFrame(rows), ["model", "wrong"], ["top3", "drop"]))
