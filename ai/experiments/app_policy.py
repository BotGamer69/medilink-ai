"""Validation check (split seed 42, never the test split) of the demo app's consultation policy: "no" answers are
kept out of the model's input and at least 5 questions are asked, against the policy the test results used."""
import numpy as np
import pandas as pd

from ai.config import CFG, ROOT
from ai.conformal import predict_sets
from ai.experiments.common import EV, SEEDS, models, pretty, proba_fn
from ai.experiments.questions import starts
from ai.metrics import top_k
from ai.reasoning.info_gain import app_step, best_question, consult_view

ALPHA, Q = CFG["conformal"]["alpha"], EV["questions"]
# (no answers hidden from the model, minimum questions); the last one is the app
POLICIES = {"no as -1, at least 3 questions": (False, 3), "no as unknown, at least 3 questions": (True, 3),
            "no as unknown, at least 5 questions (app)": (True, 5)}


def consult(proba, conf, lik, x0, truth, hide_no, min_questions, stop=True):
    """Answer questions from `truth` until the stop rules fire (or, without `stop`, after the last checkpoint);
    returns the full state (present +1, no -1) after every question."""
    x, states = x0.copy(), [x0.copy()]
    while True:
        seen, mask = consult_view(x, lik=lik) if hide_no else (x, lik)
        p = proba(seen[None])[0]
        if stop:
            step = app_step(p, seen, conf, len(states) - 1, "ROUTINE", ALPHA, mask, min_questions)
            if step["status"] == "stop":
                return states
            s = step["symptom"]
        elif len(states) > Q["checkpoints"][-1]:
            return states
        else:
            sets = predict_sets(p[None], np.array([np.count_nonzero(seen)]), conf, ALPHA)[0]
            s = best_question(p, np.flatnonzero(sets), seen, mask)[0]
        x[s] = 1 if truth[s] else -1
        states.append(x.copy())


def score(x, y, proba, conf, hide_no):
    """Top 3, conformal coverage, set size and refer share for the states the model would see."""
    seen = np.where(x == 1, 1.0, 0.0) if hide_no else x
    p = proba(seen)
    sets = predict_sets(p, (seen != 0).sum(axis=1), conf, ALPHA)
    return {"top3": top_k(p, y, 3), "coverage": sets[np.arange(len(y)), y].mean(), "set_size": sets.sum(axis=1).mean(),
            "refer": (sets.sum(axis=1) == 0).mean()}


def main():
    m = models(SEEDS[0])
    proba, conf, lik = proba_fn(m["three"]), m["three"]["conf"], m["lik"]
    x0, truth, y = starts(*m["parts"]["val"])
    rows = []
    for name, (hide, min_q) in POLICIES.items():
        last = np.array([consult(proba, conf, lik, a, t, hide, min_q)[-1] for a, t in zip(x0, truth)])
        rows.append({"experiment": "questions until stop", "policy": name, "questions": (last != 0).sum(axis=1).mean() - 1,
                     **score(last, y, proba, conf, hide)})
    for name, (hide, _) in list(POLICIES.items())[:2]:
        states = np.array([consult(proba, conf, lik, a, t, hide, 3, stop=False) for a, t in zip(x0, truth)])
        rows += [{"experiment": "fixed number of questions", "policy": name, "questions": k,
                  **score(states[:, k], y, proba, conf, hide)} for k in (0, *Q["checkpoints"])]
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "eval" / "app_policy_val.csv", index=False)
    print("validation, split seed", SEEDS[0], "\n", pretty(table).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
