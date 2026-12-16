# Concept map

Each topic appears in the step that first needs it. An arrow means "you need this first".

```mermaid
flowchart TD
  S0["Step 0<br/>Supervised learning, probability vs yes/no,<br/>parameters vs hyperparameters"]
  S1["Step 1<br/>Targets, leakage, grouped splits,<br/>selection bias, missing data"]
  S2["Step 2<br/>Bootstrap, confounding, hypothesis tests,<br/>regression to the mean"]
  S3["Step 3<br/>Least squares, gradient descent,<br/>ridge, maximum likelihood"]
  S4["Step 4<br/>Logistic regression, log loss,<br/>L1 and L2, odds"]
  S5["Step 5<br/>AUC, Brier, calibration plot, promotion gate,<br/>cross-validation, bias-variance"]
  S6["Step 6<br/>Decision trees, bagging,<br/>random forests, importance"]
  S7["Step 7<br/>Gradient boosting, Hessians,<br/>early stopping"]
  S8["Step 8<br/>XGBoost, LightGBM, CatBoost,<br/>target encoding"]
  S9["Step 9<br/>Feature building, ablation, tuning,<br/>imbalance, stacking"]
  S10["Step 10<br/>Shapley values, calibration methods, drift"]
  S11["Step 11<br/>Empirical Bayes, shrinkage, priors"]
  S12["Step 12<br/>Neural networks, transfer,<br/>conformal prediction"]
  S13["Step 13<br/>Pre-registration, domain shift"]
  S14["Step 14<br/>Serving, skew, latency, rollback"]

  S0 --> S1 --> S2
  S1 --> S3 --> S4
  S2 --> S5
  S4 --> S5
  S5 --> S6 --> S7 --> S8 --> S9 --> S10
  S4 --> S7
  S2 --> S11
  S9 --> S11
  S3 --> S12
  S9 --> S12
  S5 --> S13
  S10 --> S13 --> S14
```

Three threads run through the whole map:

- **Can I trust the data?** Steps 1, 2, 13
- **Can the model learn the pattern?** Steps 3, 4, 6, 7, 8, 9, 12
- **Can I prove it and explain it?** Steps 5, 10, 11, 13, 14
