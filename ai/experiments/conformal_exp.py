"""Conformal coverage and set size, refer rate against accuracy, and diseases the net has never seen."""
import numpy as np
import pandas as pd

from ai.config import CFG
from ai.conformal import predict_sets
from ai.coverage import coverage_rows, masked_copies
from ai.experiments.common import EV, LEVELS, SEEDS, models, plt, pretty, proba_fn, summarise, unseen_classes
from ai.masking import M

ALPHA = CFG["conformal"]["alpha"]


def refer_rows(p, y, known, level, conf):
    """Per alpha and hidden level (and all): refer rate, and how often the set holds the true disease and the top
    prediction is right among the cases that were not referred."""
    hit0, top1 = np.arange(len(y)), p.argmax(axis=1) == y
    for alpha in conf["alphas"]:
        sets = predict_sets(p, known, conf, alpha)
        refer, hit = sets.sum(axis=1) == 0, sets[hit0, y]
        for name, m in (("all", np.ones(len(y), bool)), *((f"{int(h * 100)}", level == h) for h in LEVELS)):
            kept = m & ~refer
            yield {"alpha": alpha, "hidden": name, "refer": refer[m].mean(), "coverage_answered": hit[kept].mean(),
                   "top1_answered": top1[kept].mean(), "top1_all": top1[m].mean()}


def e3(run):
    """Coverage and set size per alpha, hidden level and method (Mondrian or pooled), and refer against accuracy."""
    cov, refer = [], []
    for seed in SEEDS:
        m = models(seed)
        Xm, y, _, level = masked_copies(*m["parts"][run.split], M["eval_seed"])
        p, known = proba_fn(m["three"])(Xm), (Xm != 0).sum(axis=1)
        cov += [{**r, "seed": seed} for r in coverage_rows(p, y, known, level, m["three"]["conf"])]
        refer += [{**r, "seed": seed} for r in refer_rows(p, y, known, level, m["three"]["conf"])]
    agg = summarise(pd.DataFrame(cov), ["alpha", "by", "value", "method"], ["coverage", "set_size", "refer"])
    run.table("e3_conformal", agg, show=False)
    print("-- e3_conformal (Mondrian)\n" + pretty(agg[(agg.method == "mondrian") & (agg.by != "known")]).to_string(index=False))
    ref = summarise(pd.DataFrame(refer), ["alpha", "hidden"], ["refer", "coverage_answered", "top1_answered", "top1_all"])
    run.table("e3_refer_accuracy", ref, show=False)
    by_level = agg[agg.by == "hidden %"].assign(x=lambda d: d.value.astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for (alpha, method), g in by_level.groupby(["alpha", "method"], sort=False):
        for ax, col in zip(axes, ("coverage", "set_size")):
            line, = ax.plot(g.x, g[f"{col}_mean"], "-" if method == "mondrian" else ":", marker="o",
                            label=f"alpha {alpha}, {method}", color=f"C{CFG['conformal']['alphas'].index(alpha)}")
            if col == "coverage" and method == "mondrian":
                ax.axhline(1 - alpha, color=line.get_color(), lw=0.8, alpha=0.5)
    axes[0].set(title="Conformal coverage vs target (thin lines) by hidden level", xlabel="Symptoms hidden (%)",
                ylabel="Share of cases whose set holds the true disease")
    axes[1].set(title="Average conformal set size by hidden level", xlabel="Symptoms hidden (%)",
                ylabel="Diseases in the set")
    axes[1].legend(fontsize=7)
    run.figure("e3_coverage_set_size", fig)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for alpha, g in ref[ref.hidden != "all"].groupby("alpha"):
        ax.plot(g.refer_mean * 100, g.top1_answered_mean, marker="o", label=f"alpha {alpha}")
        for _, r in g.iterrows():
            ax.annotate(f"{r.hidden}% hidden", (r.refer_mean * 100, r.top1_answered_mean), fontsize=7)
    ax.set(title="Referring unsure cases: refer rate vs accuracy on the rest", xlabel="Referred (% of cases)",
           ylabel="Top 1 accuracy on cases not referred")
    ax.legend()
    run.figure("e3_refer_vs_accuracy", fig)


def flag_rates(sets, unseen, large):
    """Share of unseen and of known disease rows that are flagged (refer, or a set of `large` or more diseases),
    with the refer and large set parts and the average set size."""
    size = sets.sum(axis=1)
    refer, big = size == 0, size >= large
    return {f"{g}_{k}": v[m].mean() for g, m in (("unseen", unseen), ("known", ~unseen))
            for k, v in (("flagged", refer | big), ("refer", refer), ("large", big), ("set_size", size))}


def e3b(run):
    """Test patients of diseases the net never saw: how often is the case flagged, against a plain classifier
    that always names a disease (always wrong for an unseen one)."""
    drop, rows = unseen_classes(), []
    for seed in SEEDS:
        m = models(seed)
        d = m["unseen"]
        Xm, y, _, level = masked_copies(*m["parts"][run.split], M["eval_seed"])
        sets = predict_sets(proba_fn(d)(Xm), (Xm != 0).sum(axis=1), d["conf"], ALPHA)
        for name, sel in (("all", np.ones(len(y), bool)), *((f"{int(h * 100)}", level == h) for h in LEVELS)):
            unseen = np.isin(y, drop)[sel]
            known_hit = sets[sel][np.arange(sel.sum()), y[sel]][~unseen].mean()
            rows.append({"hidden": name, "seed": seed, **flag_rates(sets[sel], unseen, EV["large_set"]),
                         "known_coverage": known_hit, "plain_flagged": 0.0, "plain_wrong": 1.0})
    agg = summarise(pd.DataFrame(rows), ["hidden"], [c for c in rows[0] if c not in ("hidden", "seed")])
    run.table("e3b_unseen", agg, show=False)
    classes = models(SEEDS[0])["classes"]
    run.table("e3b_unseen_diseases", pd.DataFrame({"seed": EV["unseen"]["seed"], "disease": [classes[i] for i in drop]}),
              show=False)
    print(f"-- e3b: diseases left out (seed {EV['unseen']['seed']}): {[classes[i] for i in drop]}")
    print(agg[["hidden", "unseen_flagged_mean", "unseen_flagged_std", "known_flagged_mean", "known_refer_mean"]]
          .round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w, x = 0.27, np.arange(len(agg))
    for i, (col, label) in enumerate((("unseen_flagged", "Unseen disease flagged (refer or set of 3 or more)"),
                                      ("plain_flagged", "Plain classifier flags it (never)"),
                                      ("known_flagged", "Known disease flagged (false alarm)"))):
        ax.bar(x + (i - 1) * w, agg[f"{col}_mean"], w, yerr=agg.get(f"{col}_std"), capsize=3, label=label)
    ax.set(title="Diseases the model has never seen: share of cases flagged", xlabel="Symptoms hidden (%, all = pooled)",
           ylabel="Share of cases flagged", xticks=x, xticklabels=agg.hidden)
    ax.legend(fontsize=7)
    run.figure("e3b_unseen_flagged", fig)
