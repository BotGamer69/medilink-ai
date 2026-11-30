"""Baseline classifiers on masked symptoms, evaluated on val over all split seeds (mean ± std)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB
from sklearn.tree import DecisionTreeClassifier

from ai.config import CFG, ROOT
from ai.data_prep import load_splits
from ai.masking import M, eval_mask, train_mask
from ai.metrics import evaluate

B = CFG["baselines"]
METRICS = ("top1", "top3", "macro_f1", "ece")


class ShiftedNB(CategoricalNB):
    """CategoricalNB on {-1,0,1} shifted to {0,1,2}: said-no, unknown and present each get a probability."""

    def __init__(self):
        super().__init__(min_categories=3)

    def fit(self, X, y):
        return super().fit(X + 1, y)

    def predict_proba(self, X):
        return super().predict_proba(X + 1)


def make_models(seed, trees=B["rf_trees"]):
    return {"Naive Bayes": ShiftedNB(), "Decision Tree": DecisionTreeClassifier(random_state=seed),
            "Random Forest": RandomForestClassifier(n_estimators=trees, n_jobs=-1, random_state=seed),
            "Logistic Regression": LogisticRegression(max_iter=2000, random_state=seed)}


def masked_train(X, y, seed, copies=B["train_copies"]):
    """`copies` freshly masked versions of every training patient."""
    rng = np.random.default_rng(seed)
    return np.vstack([train_mask(X, rng) for _ in range(copies)]), np.tile(y, copies)


def proba_all(model, X, n_classes=41):
    """predict_proba aligned to class indices 0..n_classes-1."""
    out = np.zeros((len(X), n_classes))
    out[:, model.classes_] = model.predict_proba(X)
    return out


def run_seed(seed):
    parts, _ = load_splits(seed)
    Xt, yt = masked_train(*parts["train"], seed)
    Xv, yv = parts["val"]
    rows = []
    for name, model in make_models(seed).items():
        model.fit(Xt, yt)
        for level in M["eval_levels"]:
            p = proba_all(model, eval_mask(Xv, level, M["eval_seed"]))
            rows.append({"model": name, "hidden": level, **evaluate(p, np.repeat(yv, M["eval_copies"]))})
    return pd.DataFrame(rows)


def main():
    runs = pd.concat([run_seed(s) for s in CFG["split"]["seeds"]])
    agg = runs.groupby(["model", "hidden"], sort=False)[list(METRICS)].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg = agg.reset_index()
    (ROOT / "eval").mkdir(exist_ok=True)
    agg.to_csv(ROOT / "eval" / "baselines.csv", index=False)
    show = pd.DataFrame({"model": agg.model, "hidden %": (agg.hidden * 100).astype(int)})
    for m in METRICS:
        show[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(agg[f"{m}_mean"], agg[f"{m}_std"])]
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
