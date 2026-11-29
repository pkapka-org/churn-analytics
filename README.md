# Churn Prediction & Retention Analytics

Predict customer churn on the public **Telco Customer Churn** set (7,032 customers,
26.6% churn) and turn the probabilities into a **retention decision** — not just a
classifier score.

## The reasoned decisions

- **Leakage:** drop the ID; every remaining field (tenure, charges, contract, services)
  is known at scoring time, so there is no target leak. Stratified train/test split.
- **Imbalance (26.6%):** handled with `class_weight="balanced"` and a decision threshold
  on **calibrated** probabilities (isotonic) — not resampling.
- **Metric:** accuracy is a trap at this base rate (predict "no churn" → 73% and useless).
  Report **ROC-AUC**, **PR-AUC**, and **calibration (Brier)**.
- **Probability → action:** pick the operating threshold by **expected value** — offer
  cost vs. value of a saved customer — and report **top-decile lift** and cumulative
  gains.

## Results (measured on a held-out 25%)

| model | ROC-AUC | PR-AUC | Brier | top-decile lift | EV threshold |
|---|---|---|---|---|---|
| logistic (balanced) | 0.844 | 0.648 | 0.137 | 2.82× | 0.62 |
| **hist gradient boosting** | 0.839 | **0.657** | 0.138 | **2.90×** | 0.555 |

The top 10% of customers by predicted risk churn **~2.9× the base rate** — that is who a
retention budget should target. Probabilities are calibrated, so the threshold is chosen
by expected savings rather than an arbitrary 0.5.

![curves](results/churn_curves.png)

*(EV savings use illustrative offer cost / saved-value assumptions set at the top of
`src/churn.py`; change them to your economics.)*

## Run

```bash
pip install -r requirements.txt
python src/churn.py        # writes results/churn_report.json + results/churn_curves.png
```

## Tests

```bash
pytest -q
```

Covers the lift calculation (perfect vs random ranking) and the expected-value threshold.

## Honest limits

One public snapshot, not a live population; the business constants (offer cost, save
rate, customer value) are illustrative and drive the threshold — swap in real numbers. A
stronger version adds time-based validation (train on earlier cohorts, test on later) and
uplift modelling (who is *persuadable*, not just who is at risk).
