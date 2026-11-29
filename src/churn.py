"""Churn prediction & retention analytics on the public Telco Customer Churn set.

Design decisions (the reasoned ones):
- Leakage: drop customerID; all remaining fields are known at scoring time (tenure,
  charges, contract, services) so there is no target leak. Stratified split.
- Imbalance (~26.5% churn): handle with class_weight='balanced' + a decision threshold
  on *calibrated* probabilities, not resampling.
- Metric: accuracy is a trap at this base rate. Report ROC-AUC, PR-AUC (average
  precision) and calibration (Brier); choose the operating threshold by EXPECTED VALUE.
- Action: given a retention offer cost and the value of a saved customer, pick the
  threshold that maximises expected savings, and report top-decile lift.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# business assumptions for the expected-value threshold (illustrative)
OFFER_COST = 200.0        # cost of a retention offer per targeted customer
SAVED_VALUE = 1000.0      # value retained if a true churner is saved by the offer
SAVE_RATE = 0.30          # fraction of targeted true-churners actually retained


def load():
    df = pd.read_csv(ROOT / "data" / "telco_churn.csv")
    df = df.drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["Churn"])
    return X, y


def build_pipeline(estimator, X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return Pipeline([("pre", pre), ("clf", estimator)])


def expected_value_threshold(y_true, p):
    """Threshold maximising expected savings: target customers above it."""
    best_t, best_v = 0.5, -1e18
    for t in np.linspace(0.05, 0.95, 181):
        targeted = p >= t
        tp = int(((y_true == 1) & targeted).sum())
        fp = int(((y_true == 0) & targeted).sum())
        value = tp * SAVE_RATE * SAVED_VALUE - (tp + fp) * OFFER_COST
        if value > best_v:
            best_v, best_t = value, t
    return round(best_t, 3), round(best_v, 1)


def decile_lift(y_true, p, frac=0.1):
    n = len(p)
    order = np.argsort(-p)
    top = order[: max(1, int(frac * n))]
    return round((y_true.values[top].mean()) / y_true.mean(), 2)


def main():
    X, y = load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y,
                                          random_state=0)
    models = {
        "logistic_balanced": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            random_state=0, class_weight="balanced"),
    }
    report = {"n": int(len(y)), "churn_rate": round(float(y.mean()), 3), "models": {}}
    best_name, best_ap, best_p = None, -1, None

    for name, est in models.items():
        pipe = build_pipeline(est, X)
        # calibrate probabilities with isotonic on a CV split of the training data
        cal = CalibratedClassifierCV(pipe, method="isotonic", cv=5)
        cal.fit(Xtr, ytr)
        p = cal.predict_proba(Xte)[:, 1]
        m = {
            "roc_auc": round(roc_auc_score(yte, p), 3),
            "pr_auc": round(average_precision_score(yte, p), 3),
            "brier": round(brier_score_loss(yte, p), 4),
            "top_decile_lift": decile_lift(yte, p),
        }
        t, val = expected_value_threshold(yte, p)
        m["ev_threshold"], m["ev_savings_on_test"] = t, val
        report["models"][name] = m
        if m["pr_auc"] > best_ap:
            best_ap, best_name, best_p = m["pr_auc"], name, p

    report["chosen_model"] = best_name
    _plots(yte, best_p, best_name)
    (RESULTS / "churn_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def _plots(y, p, name):
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].plot(mean_pred, frac_pos, "o-")
    ax[0].set_title(f"calibration — {name}", fontsize=10)
    ax[0].set_xlabel("predicted prob."); ax[0].set_ylabel("observed churn")
    order = np.argsort(-p)
    cum = np.cumsum(y.values[order]) / y.sum()
    xs = np.arange(1, len(p) + 1) / len(p)
    ax[1].plot(xs, cum, label="model")
    ax[1].plot([0, 1], [0, 1], "k--", lw=1, label="random")
    ax[1].set_title("cumulative gains", fontsize=10)
    ax[1].set_xlabel("fraction targeted"); ax[1].set_ylabel("churners captured")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(RESULTS / "churn_curves.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
