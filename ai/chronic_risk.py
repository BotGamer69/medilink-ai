"""Train the "diabetes or prediabetes risk (screening only)" questionnaire model on the CDC Diabetes Health
Indicators survey (UCI id 891), compare it with gradient boosting and export it to artifacts/diabetes_risk.json."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from ai.config import CFG, ROOT
from ai.export import write_json
from ai.metrics import ece
from ai.reasoning.chronic import RISK_FILE, risk_probability

NAME = "diabetes or prediabetes risk (screening only)"
R = CFG["diabetes_risk"]
TARGET = "Diabetes_binary"  # the person's own report of diabetes or prediabetes


def split(data: pd.DataFrame, seed: int) -> list:
    """Stratified train, validation (calibration and threshold) and held out parts."""
    train_frac, val_frac, _ = R["fracs"]
    train, rest = train_test_split(data, train_size=train_frac, stratify=data[TARGET], random_state=seed)
    val, test = train_test_split(rest, train_size=val_frac / (1 - train_frac), stratify=rest[TARGET],
                                 random_state=seed)
    return [(part[R["features"]].to_numpy(float), part[TARGET].to_numpy()) for part in (train, val, test)]


def fit(X, y, X_val, y_val):
    """Class weighted logistic regression, then Platt scaling on validation to undo the distortion the class
    weights put into the probabilities. Both steps are linear, so they merge into one weight vector."""
    lr = LogisticRegression(class_weight="balanced", max_iter=5000).fit(X, y)
    platt = LogisticRegression(C=np.inf).fit(lr.decision_function(X_val)[:, None], y_val)
    a, b = platt.coef_[0, 0], platt.intercept_[0]
    return {"weights": a * lr.coef_[0], "intercept": a * lr.intercept_[0] + b}, lr, platt


def screening_threshold(p, y, sensitivity: float = R["target_sensitivity"]) -> float:
    """Highest cut point that still flags at least this share of the positives."""
    return float(np.quantile(p[y == 1], 1 - sensitivity, method="lower"))


def summary(p, y, threshold: float) -> dict:
    flag = p >= threshold
    return {"auroc": roc_auc_score(y, p), "sensitivity": flag[y == 1].mean(), "specificity": (~flag[y == 0]).mean(),
            "ppv": y[flag].mean(), "flagged": flag.mean(), "brier": brier_score_loss(y, p),
            "ece": ece(np.c_[1 - p, p], y), "mean_p": p.mean(), "threshold": threshold}


def export(model: dict, threshold: float, path=RISK_FILE):
    write_json(path, {"name": NAME, "version": CFG["model_version"], "features": R["features"],
                      "weights": model["weights"].tolist(), "intercept": float(model["intercept"]),
                      "threshold": threshold}, indent=1)


def main():
    seed = CFG["split"]["seed"]
    (X, y), (X_val, y_val), (X_test, y_test) = split(pd.read_csv(ROOT / R["raw"]), seed)
    model, lr, _ = fit(X, y, X_val, y_val)
    boost = HistGradientBoostingClassifier(max_depth=3, max_iter=100, random_state=seed).fit(X, y)
    probabilities = {
        "LR class weights, raw": lambda Z: lr.predict_proba(Z)[:, 1],
        "LR class weights, recalibrated": lambda Z: risk_probability(model, Z),
        "Gradient boosting": lambda Z: boost.predict_proba(Z)[:, 1],
    }
    rows, thresholds = [], {}
    for name, predict in probabilities.items():
        thresholds[name] = screening_threshold(predict(X_val), y_val)
        rows.append({"model": name, **summary(predict(X_test), y_test, thresholds[name])})
    table = pd.DataFrame(rows).round(4)
    export(model, thresholds["LR class weights, recalibrated"])
    (ROOT / "eval").mkdir(exist_ok=True)
    table.to_csv(ROOT / "eval" / "diabetes_risk.csv", index=False)
    p = risk_probability(model, X_test)
    bins = pd.DataFrame({"predicted": p, "observed": y_test}).groupby(pd.qcut(p, 10), observed=True).mean()
    print(f"rows train {len(y)}, val {len(y_val)}, held out {len(y_test)}; prevalence {y_test.mean():.4f}")
    print(table.to_string(index=False))
    print("exported model, held out deciles\n" + bins.round(3).to_string(index=False))
    print("weights", dict(zip(R["features"], model["weights"].round(3).tolist())))


if __name__ == "__main__":
    main()
