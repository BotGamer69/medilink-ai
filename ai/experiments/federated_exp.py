"""Federated against central and local only training (Dirichlet alpha 0.5), on the evaluated split."""
import pandas as pd

from ai.baselines import METRICS
from ai.config import CFG, ROOT
from ai.experiments.common import plt
from ai.federated import F, choose, run as run_tasks

SPLIT_SEED = CFG["split"]["seed"]
EARLY = "central, early stopping"


def e9(run, smoke=False):
    """Central, federated and local only with the tuned recipe; alpha 5.0 rows are the saved validation results."""
    chosen = choose(pd.read_csv(ROOT / "eval" / "federated_tuning.csv"))
    fed, local, rounds = chosen[("federated", F["alpha"])], chosen[("local only", F["alpha"])], F["rounds"]
    if smoke:
        fed, local, rounds = {**fed, "copies": 1}, {**local, "copies": 1}, 1
    methods = [("central, same recipe", fed), ("federated", fed), ("local only", local)]
    if not smoke:
        methods.insert(0, (EARLY, fed))
    tasks = [(SPLIT_SEED, SPLIT_SEED if m.startswith("central") else F["partition_test"][0], F["alpha"], m, r, run.split,
              rounds) for m, r in methods]
    rows, curves = run_tasks(tasks)
    cols = ["model", "hidden", *METRICS]
    table = rows[cols].assign(split=run.split)
    val = pd.read_csv(ROOT / "eval" / "federated.csv")
    val = val[val.model.str.startswith(("federated (", "local only")) & val.model.str.contains("alpha 5.0")].rename(columns={f"{c}_mean": c for c in METRICS})
    run.table("e9_federated", pd.concat([table, val[cols].assign(split="val (earlier results)")]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    c = curves[curves.model.str.startswith("federated")]
    ax.plot(c["round"], c.top3, marker=".", label=f"federated (alpha {F['alpha']})")
    for name, g in rows[~rows.model.str.startswith("federated")].groupby("model"):
        ax.axhline(g.top3.mean(), ls="--", color=f"C{len(ax.lines)}", label=name)
    ax.set(title=f"Top 3 accuracy per federated round ({run.split} split, all hidden levels pooled)",
           xlabel="Round", ylabel="Top 3 accuracy")
    ax.legend(fontsize=7)
    run.figure("e9_federated_rounds", fig)
