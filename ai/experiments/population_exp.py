"""Outbreak detection and drift results (simulated data, from the saved tables), and the prior shift in outbreaks."""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ai.config import CFG, ROOT
from ai.conformal import case_result
from ai.drift import D, SIGNALS, live_setup, stream_signals
from ai.experiments.common import EV, SEEDS, models, plt, proba_fn
from ai.masking import eval_mask
from ai.metrics import top_k
from ai.population.ears import METHODS, signals
from ai.population.evaluate import windows
from ai.population.priors import shift_prior
from ai.population.simulator import LABEL, simulate

E, O = CFG["ears"], EV["outbreak"]
ALPHA = CFG["conformal"]["alpha"]


def e5(run):
    """EARS C1, C2, C3 with default and tuned thresholds on the test seeds (saved results), and one simulated series."""
    t = pd.read_csv(ROOT / "eval" / "ears.csv")
    t = t[t.seeds.str.contains("test")]
    run.table("e5_ears", t.assign(data="simulated"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, col, label in zip(axes, ("sensitivity", "false_per_100"),
                              ("Outbreaks detected (share)", "False alarms per 100 district-disease days")):
        p = t.pivot(index="method", columns="setting", values=col)
        p.plot.bar(ax=ax, rot=0, ylabel=label, xlabel="EARS method", title=f"{label}\n(simulated, seeds 6-10)")
    run.figure("e5_ears_default_vs_tuned", fig)
    sim = simulate(E["test_seeds"][0])
    o = sim["outbreaks"][0]
    d, k = o["district"], sim["diseases"].index(o["disease"])
    flags = signals(METHODS["C3"](sim["counts"]), E["tuned"]["C3"])[d, k]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(sim["counts"][d, k], label="daily cases")
    ax.axvspan(o["start"], o["end"], color="C3", alpha=0.2, label="injected outbreak")
    ax.plot(np.flatnonzero(flags), sim["counts"][d, k][flags], "kv", label="C3 signal (tuned)")
    ax.set(title=f"{LABEL}: {o['disease']} in district {d + 1}", xlabel="Day (0 = 1 July)", ylabel="Cases per day")
    ax.legend()
    run.figure("e5_ears_example_series", fig)


def e10(run):
    """Drift monitor results on the test seeds (saved table) and an example stream (simulated)."""
    t = pd.read_csv(ROOT / "eval" / "drift.csv")
    run.table("e10_drift", t[t.seeds == "test"])
    live = live_setup()
    start = D["reference"] + D["window"] - 1
    fig, ax = plt.subplots(figsize=(9, 4))
    for label, kind, noise in (("stable", "stable", 0.0), ("stable, 10% wrong doctor labels", "stable", D["label_noise"]),
                               ("symptom mix changes at case 600", "mix", 0.0)):
        sig = stream_signals(live, D["test_seeds"][0], kind, noise=noise)["agreement"]
        ax.plot(start + np.arange(len(sig)), sig, label=label)
    ax.axhline(D["thresholds"]["agreement"], color="k", ls="--", lw=0.8, label="alert threshold")
    ax.axvline(D["change"], color="C3", lw=0.8)
    ax.set(title="SIMULATED case streams: drop in doctor agreement (top 3) over time", xlabel="Case number",
           ylabel="Fall in rolling agreement vs the first 200 cases")
    ax.legend(fontsize=7)
    run.figure("e10_drift_agreement", fig)


def outbreak_patients(m, split):
    """Simulated patients linked to simulated outbreak days: each district-day yields `patients_per_day` patients whose
    disease is drawn in proportion to that day's simulated case counts of the tracked diseases; the patient is a
    random test patient with that disease (masked at level, one copy). Returns the simulation, rows and their
    (district, disease, day, inside the outbreak window of that district and disease)."""
    sim = simulate(O["seed"])
    X, y = m["parts"][split]
    tracked = np.array([m["classes"].index(d) for d in sim["diseases"]])
    pools = [np.flatnonzero(y == c) for c in tracked]
    n = np.array([len(p) for p in pools])
    rng = np.random.default_rng(O["seed"])
    w = sim["counts"] * (n > 0)[None, :, None]
    cum = (w / w.sum(axis=1, keepdims=True)).cumsum(axis=1)
    D_, T_ = w.shape[0], w.shape[2]
    d, t = np.repeat(np.arange(D_), T_ * O["patients_per_day"]), np.tile(np.repeat(np.arange(T_), O["patients_per_day"]), D_)
    k = (rng.random(len(d))[:, None] > cum[d, :, t]).sum(axis=1)
    idx = np.array([rng.choice(pools[i]) for i in k])
    inside = windows(sim)[d, k, t]
    return sim, eval_mask(X[idx], O["level"], O["seed"], copies=1), y[idx], d, k, t, inside


def e6(run):
    """Top 3 and conformal set size with and without the outbreak prior shift, inside and outside outbreak windows."""
    m = models(SEEDS[0])
    sim, Xm, y, d, k, t, inside = outbreak_patients(m, run.split)
    conf, p = m["three"]["conf"], proba_fn(m["three"])(Xm)
    flags = signals(METHODS[O["method"]](sim["counts"]), E["tuned"][O["method"]])
    flags[..., :E["warmup"]] = False
    day0 = date(2024, 7, 1)
    alerts = [{"disease": sim["diseases"][j], "district": f"District {i + 1}", "raised": day0 + timedelta(days=int(day)),
               "method": O["method"]} for i, j, day in zip(*np.nonzero(flags))]
    uniform = np.full(len(m["classes"]), 1 / len(m["classes"]))
    shifted = {key: shift_prior(uniform, m["classes"], alerts, f"District {key[0] + 1}", day0 + timedelta(days=key[1]))
               ["factors"] for key in set(zip(d.tolist(), t.tolist()))}
    factors = np.array([shifted[key] for key in zip(d.tolist(), t.tolist())])
    plain = [case_result(pi, xi, conf, ALPHA) for pi, xi in zip(p, Xm)]
    shift = [case_result(pi, xi, conf, ALPHA, f) for pi, xi, f in zip(p, Xm, factors)]
    rows = []
    for name, sel in (("inside outbreak window", inside), ("outside outbreak windows", ~inside)):
        for label, res, q in (("without shift", plain, p), ("with shift", shift, p * factors)):
            sets = [res[i]["diseases"] for i in np.flatnonzero(sel)]
            rows.append({"patients": name, "prior": label, "n": int(sel.sum()), "shifted_share": (factors[sel] > 1).any(axis=1).mean(),
                         "top3": top_k(q[sel], y[sel], 3), "set_size": np.mean([len(s) for s in sets]),
                         "coverage": np.mean([yi in s for yi, s in zip(y[sel], sets)])})
    run.table("e6_prior_shift", pd.DataFrame(rows).assign(data="simulated"))
