# Research decisions (one page)

Status key: **fixed** = already implemented and tested. **proposed** = my working choice, to confirm with the supervisor.

## Data (fixed)
- Dataset: ULB Credit Card Fraud Detection (Kaggle, Machine Learning Group, Université Libre de Bruxelles). 284,807 rows, 492 fraud.
- Exact duplicate rows removed: 1,081. Result: 283,726 rows, 473 fraud (0.167%).
- Stratified split, seed 42, by `week1_data_split.py`:

| Split | Rows | Fraud rows | Role |
|---|---|---|---|
| target_train | 141,862 | 236 | The ONLY data a generator under audit may see |
| reference | 85,118 | 142 | Real data the generator never sees (see below) |
| test | 56,746 | 95 | Real test set for TSTR and the real-data baseline |

- `reference` is split once more (stratified, random_state 42): one third becomes `validation` (28,373 rows, 47 fraud) and two thirds `reference_attack` (56,745 rows, 95 fraud) for the later membership inference attack.

## Evaluation rules (fixed)
- Generators train on `target_train` only.
- Decision thresholds are chosen on `validation`, never on `test`. The test set is used once.
- Generator tuning is judged on fidelity and `validation`, never on `test`.
- Headline utility metrics: AUPRC and ROC-AUC, with bootstrap 95% confidence intervals. Secondary: precision and recall at the validation-chosen threshold (precision >= 0.80). Accuracy is not reported (0.17% fraud).
- Classifiers: Logistic Regression, Random Forest, XGBoost. Amount is log1p-transformed.
- Fidelity: per-column KS statistic, correlation distance, real-vs-synthetic classifier AUC (0.5 = indistinguishable), distance to closest record.
- Two sampling modes: `natural` (class mix the generator learned) and `matched` (forced to the real class counts; failure to produce enough fraud rows is recorded as a finding).

## Generators (fixed)
- CTGAN and TVAE via SDV 2.2.0, non-private baseline first. Epochs: to be set after the GPU timing run.

## Differential privacy (proposed)
- DP-SGD with Opacus (or a reimplementation following Zuo et al.; their repository has no licence file, so ask the authors or the supervisor before reusing code).
- delta = 1e-6, below 1/n (n = 141,862, so 1/n is about 7e-6). State this wherever epsilon is reported.
- Epsilon grid: start with infinity, 10, 5, 1; then add 0.5 and 20 (proposal grid: 0.5, 1, 3, 5, 10, 20, infinity).
- At least 6 seeds per condition. An exact two-sided Wilcoxon signed-rank test with 5 pairs cannot go below p = 0.0625.

## Membership inference attack (proposed)
- Target: the generator, not a downstream classifier.
- Attacker sees only the released synthetic table, knows the algorithm and hyperparameters, and has `reference_attack` as auxiliary data.
- Method: canary-based shadow-model attack (following Zuo et al. and Stadler et al.). Canaries include fraud records, the most exposed ones.
- Positive control: run the same attack on a deliberately overfit non-private generator, so that a result near 0.5 can be interpreted.
- Report attack AUC or accuracy with confidence intervals.

## Open items
- [ ] Supervisor confirms delta, the epsilon grid and the attack design.
- [ ] Licence question for the Zuo et al. code.
- [ ] Epochs and number of seeds, after the timing run.
- [ ] Progress report and viva dates.
