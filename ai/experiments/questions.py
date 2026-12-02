"""Next question policies (information gain, random, most common first) and the value of "said no" answers."""
import numpy as np
import pandas as pd

from ai.config import CFG
from ai.conformal import predict_sets
from ai.experiments.common import EV, SEEDS, models, plt, proba_fn, summarise
from ai.metrics import top_k
from ai.reasoning.info_gain import best_question, next_step

ALPHA = CFG["conformal"]["alpha"]
Q = EV["questions"]


def starts(X, y):
    """`starts` consultations per patient, each beginning with one true symptom present and nothing else known."""
    rng = np.random.default_rng(Q["seed"])
    idx = np.repeat(np.arange(len(y)), Q["starts"])
    first = np.array([rng.choice(np.flatnonzero(X[i])) for i in idx])
    x = np.zeros((len(idx), X.shape[1]), np.float32)
    x[np.arange(len(idx)), first] = 1
    return x, X[idx], y[idx]


def pick(policy, p, conf, x, rng, common, lik):
    """Symptom to ask next: by information gain, at random among the unanswered, or the most common unanswered."""
    if policy == "information gain":
        return best_question(p, np.flatnonzero(predict_sets(p[None], np.array([np.count_nonzero(x)]), conf, ALPHA)[0]),
                             x, lik)[0]
    free = np.flatnonzero(x == 0)
    return int(rng.choice(free)) if policy == "random" else int(common[x[common] == 0][0])


def consult(policy, proba, conf, lik, x0, truth, common, stop=True, rng=None):
    """Ask questions for one patient who answers from `truth` (present +1, otherwise said no -1). With `stop` the
    engine's stop rules end the consultation (the gain rule only for the gain policy), else it asks until
    Q["checkpoints"][-1]. Returns the state after every question and the questions asked."""
    x, states = x0.copy(), [x0.copy()]
    while True:
        asked = len(states) - 1
        if stop:
            step = next_step(proba(x[None])[0], x, conf, asked, "ROUTINE", ALPHA, lik)
            if step["status"] == "stop" and (policy == "information gain" or step["reason"] != "no_informative_question"):
                break
        elif asked >= Q["checkpoints"][-1]:
            break
        s = pick(policy, proba(x[None])[0], conf, x, rng, common, lik)
        x[s] = 1 if truth[s] else -1
        states.append(x.copy())
    return states


def e4(run):
    """Questions until the stop rules fire, and top 3 and set size at that point, per policy."""
    rows = []
    for seed in SEEDS:
        m = models(seed)
        proba, conf, lik = proba_fn(m["three"]), m["three"]["conf"], m["lik"]
        common = np.argsort(-m["parts"]["train"][0].mean(axis=0), kind="stable")
        x0, truth, y = starts(*m["parts"][run.split])
        for policy in ("information gain", "random", "most common first"):
            rng = np.random.default_rng(Q["seed"])
            last = np.array([consult(policy, proba, conf, lik, a, t, common, rng=rng)[-1] for a, t in zip(x0, truth)])
            p = proba(last)
            size = predict_sets(p, (last != 0).sum(axis=1), conf, ALPHA).sum(axis=1)
            rows.append({"policy": policy, "seed": seed, "questions": (last != 0).sum(axis=1).mean() - 1,
                         "top3": top_k(p, y, 3), "set_size": size.mean(), "refer": (size == 0).mean()})
    agg = summarise(pd.DataFrame(rows), ["policy"], ["questions", "top3", "set_size", "refer"])
    run.table("e4_question_policies", agg)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, col, label in zip(axes, ("questions", "top3"), ("Questions asked before stopping", "Top 3 accuracy at stop")):
        ax.bar(agg.policy, agg[f"{col}_mean"], yerr=agg[f"{col}_std"], capsize=3, color=["C0", "C1", "C2"])
        ax.set(ylabel=label, title=label + ", by question policy")
        ax.tick_params(axis="x", labelrotation=15)
    run.figure("e4_question_policies", fig)


def e8(run):
    """Same questions (chosen by information gain with the three-state net) answered yes or no; top 3 and conformal
    coverage of the three-state net and of the net trained with "no" treated as unknown."""
    rows = []
    for seed in SEEDS:
        m = models(seed)
        three, blind = m["three"], m["no_unknown"]
        common = np.argsort(-m["parts"]["train"][0].mean(axis=0), kind="stable")
        x0, truth, y = starts(*m["parts"][run.split])
        states = np.array([consult("information gain", proba_fn(three), three["conf"], m["lik"], a, t, common, stop=False)
                           for a, t in zip(x0, truth)])  # (consultations, 1 + max questions, symptoms)
        for net, name in ((three, "three-state (no = -1)"), (blind, "no treated as unknown")):
            for k in (0, *Q["checkpoints"]):
                x = states[:, k]
                p = proba_fn(net)(x)
                sets = predict_sets(p, (x != 0).sum(axis=1), net["conf"], ALPHA)
                rows.append({"model": name, "questions": k, "seed": seed, "top3": top_k(p, y, 3),
                             "coverage": sets[np.arange(len(y)), y].mean(), "set_size": sets.sum(axis=1).mean()})
    agg = summarise(pd.DataFrame(rows), ["model", "questions"], ["top3", "coverage", "set_size"])
    run.table("e8_said_no", agg)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, label in zip(axes, ("top3", "coverage"), ("Top 3 accuracy", "Conformal coverage (alpha 0.1)")):
        for name, g in agg.groupby("model", sort=False):
            ax.errorbar(g.questions, g[f"{col}_mean"], g[f"{col}_std"], marker="o", capsize=3, label=name)
        ax.set(xlabel="Questions asked (chosen by information gain)", ylabel=label,
               title=label + ": value of said-no answers", xticks=[0, *Q["checkpoints"]])
    axes[1].axhline(1 - ALPHA, color="k", lw=0.8, ls="--")
    axes[0].legend()
    run.figure("e8_said_no", fig)
