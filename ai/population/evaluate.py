"""Score C1, C2 and C3 on simulated outbreaks, tune thresholds on the tuning seeds and test on the test seeds.

True event: only an injected outbreak. Its window runs from its start day to its end day plus `tolerance` days.
Detected: the method signals on at least one day of that window in the outbreak's district and disease; days to
detection is that first signal day minus the start day. False alarm: a signal day outside every outbreak window
(the normal dengue season is not an outbreak, so a signal there is a false alarm). The false alarm rate divides
by the district-disease days outside outbreak windows, from the warm-up on."""
import numpy as np
import pandas as pd

from ai.config import CFG, ROOT
from ai.population.ears import METHODS, signals
from ai.population.simulator import LABEL, simulate

E = CFG["ears"]
OUT = ROOT / "eval" / "ears.csv"


def windows(sim: dict) -> np.ndarray:
    """Boolean (districts, diseases, days): inside an outbreak's start-to-end-plus-tolerance window."""
    inside = np.zeros(sim["counts"].shape, bool)
    for o in sim["outbreaks"]:
        inside[o["district"], sim["diseases"].index(o["disease"]), o["start"]:o["end"] + E["tolerance"] + 1] = True
    return inside


def score(sim: dict, flags: np.ndarray) -> np.ndarray:
    """[detected, outbreaks, false alarm days, days at risk, summed days to detection] for one run."""
    flags = flags.copy()
    flags[..., :E["warmup"]] = False
    inside, risk = windows(sim), np.arange(flags.shape[-1]) >= E["warmup"]
    first = [np.flatnonzero(flags[o["district"], sim["diseases"].index(o["disease"]),
                                  o["start"]:o["end"] + E["tolerance"] + 1])
             for o in sim["outbreaks"]]
    delays = [f[0] for f in first if len(f)]
    return np.array([len(delays), len(first), (flags & ~inside).sum(), (~inside & risk).sum(), sum(delays)])


def metrics(total: np.ndarray) -> dict:
    detected, n, false, risk, delay = total
    return {"sensitivity": detected / n, "detected": f"{detected}/{n}", "false_per_100": 100 * false / risk,
            "days_to_detection": delay / detected if detected else np.nan}


def pooled(seeds, method: str, threshold: float) -> np.ndarray:
    """Counts summed over seeds."""
    sims = [simulate(s) for s in seeds]
    return sum(score(s, signals(METHODS[method](s["counts"]), threshold)) for s in sims)


def tune(seeds, method: str) -> float:
    """Lowest threshold on the grid whose false alarms stay within the target; the top of the grid if none does."""
    lo, hi, step = E["grid"]
    grid = np.round(np.arange(lo, hi + step / 2, step), 6)
    sims = [(s, METHODS[method](s["counts"])) for s in map(simulate, seeds)]
    for t in grid:
        total = sum(score(s, signals(z, t)) for s, z in sims)
        if metrics(total)["false_per_100"] <= E["target_false_alarms"]:
            return float(t)
    return float(grid[-1])


def evaluate(seeds, label: str, thresholds: dict) -> list:
    return [{"seeds": label, "method": m, "setting": name, "threshold": t[m],
             **metrics(pooled(seeds, m, t[m]))} for name, t in thresholds.items() for m in METHODS]


def main():
    tuned = {m: tune(E["tune_seeds"], m) for m in METHODS}
    print(LABEL, "| tuned on seeds", E["tune_seeds"], "->", tuned, "| config.yaml has", E["tuned"])
    thresholds = {"default": E["default"], "tuned": E["tuned"]}
    rows = (evaluate(E["tune_seeds"], f"{E['tune_seeds'][0]}-{E['tune_seeds'][-1]} (tuning)", thresholds)
            + evaluate(E["test_seeds"], f"{E['test_seeds'][0]}-{E['test_seeds'][-1]} (test)", thresholds))
    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
