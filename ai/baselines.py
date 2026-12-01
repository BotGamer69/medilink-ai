"""Baseline classifiers on masked symptoms, evaluated on val over all split seeds (mean ± std)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB
from sklearn.tree import DecisionTreeClassifier

from ai.calibrate import softmax
from ai.config import CFG, ROOT
from ai.data_prep import load_splits, symptom_names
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


def save_nb(model, path, symptoms, classes):
    """Write a fitted ShiftedNB as plain arrays, usable without scikit-learn."""
    np.savez(path, class_log_prior=model.class_log_prior_, feature_log_prob=np.stack(model.feature_log_prob_),
             classes=np.array(classes)[model.classes_], symptoms=np.array(symptoms), version=CFG["model_version"])


def nb_proba(nb, X):
    """Posteriors from saved arrays: log prior plus, per symptom, the log probability of its state (-1, 0, 1)."""
    flp = nb["feature_log_prob"]  # (symptoms, classes, 3 states)
    return softmax(nb["class_log_prior"] + flp[np.arange(len(flp)), :, X.astype(int) + 1].sum(axis=1))


def export_nb(path, seed=CFG["split"]["seed"]):
    """Fit Naive Bayes exactly as in the comparison for one split seed and save it."""
    parts, classes = load_splits(seed)
    save_nb(ShiftedNB().fit(*masked_train(*parts["train"], seed)), path, symptom_names(), classes)


def aggregate(runs, cols=METRICS):
    """Mean and std over split seeds per model and hidden level, columns named <metric>_mean, <metric>_std."""
    agg = runs.groupby(["model", "hidden"], sort=False)[list(cols)].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()


def show(agg, cols=METRICS):
    """Compact 'mean ± std' table."""
    out = pd.DataFrame({"model": agg.model, "hidden %": (agg.hidden * 100).astype(int)})
    for m in cols:
        out[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(agg[f"{m}_mean"], agg[f"{m}_std"])]
    return out.to_string(index=False)


def main():
    agg = aggregate(pd.concat([run_seed(s) for s in CFG["split"]["seeds"]]))
    (ROOT / "eval").mkdir(exist_ok=True)
    agg.to_csv(ROOT / "eval" / "baselines.csv", index=False)
    print(show(agg))


if __name__ == "__main__":
    main()
