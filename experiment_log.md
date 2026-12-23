# Experiment log

Write one entry per run: date, what you ran, settings, result, what you learned.

## Environment
| Item | Value |
|---|---|
| Local machine | GTX 1650, Python 3.13.5, VS Code |
| SDV | 2.2.0 |
| Other platforms used | Kaggle (data split), GitHub Codespaces (debug), Colab (planned) |

## Real-data baseline (upper bound for TSTR)
Trained on all of `target_train`, scored on `test` (95 fraud rows). Threshold chosen on `validation` (47 fraud rows), test used once.

| Classifier | AUPRC | ROC-AUC | Precision at val-threshold | Recall at val-threshold |
|---|---|---|---|---|
| Logistic Regression | 0.697 | 0.963 | 0.857 | 0.758 |
| Random Forest | 0.807 | 0.933 | 0.844 | 0.800 |
| XGBoost | 0.792 | 0.970 | 0.857 | 0.758 |

Notes: base rate on test is about 0.0017. Random Forest ROC-AUC was 0.939 on Kaggle and 0.933 locally (different library versions). Confidence intervals are in `code/runs/real_baseline_reference_seed0.json`.

## Debug runs (pipeline checks only, NOT results)
CPU, `--epochs 2 --n-train 5000`. The generators are essentially untrained, so these numbers say nothing about CTGAN or TVAE quality.

| Model | Seconds/epoch (CPU) | Synthetic fraud share (natural) | Note |
|---|---|---|---|
| CTGAN | 13-17 | 36.6% | Pipeline works end to end |
| TVAE | 12-16 | 0.0% | No fraud rows; matched sampling reported 0 of 236 |

Code changes needed for SDV 2.x: new metadata function, `fit()` takes `{table: DataFrame}`, SDV quality score unavailable (own correlation distance used instead).

## Real runs
| Date | Model | Epochs | Seed | Batch | GPU | Seconds/epoch | Fraud share (natural) | KS mean | Classifier AUC | TSTR AUPRC (best) | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
|  |  |  |  |  |  |  |  |  |  |  |  |
