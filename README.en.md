# Model Doctor

[Bahasa Indonesia](README.md)

A Claude Code skill that finds out **why a machine learning model misbehaves**, proves the cause, and fixes the code.

Ask it things like:

- "My accuracy is 99%, is that real?"
- "It works in the notebook but fails in production."
- "Why is my test score so far below train?"
- "It predicts class 0 for everything."

## Example

[`examples/churn`](examples/churn) holds a churn model that looks perfect. The data is made up and the problems are planted.

| | Before | After |
|---|---|---|
| Reported score | Accuracy 1.000 | ROC AUC 0.758 |
| `closing_bill` (filled in only after a customer leaves) | Used | Dropped |
| 180 repeated rows | Spread over train and test | Removed before the split |
| Leaving customers caught | All of them, but not for real | 49%, at a threshold of 0.21 |

The score fell because the old one was not real. The two scores use different metrics and data, so do not compare them directly. The full examination is in [`checkup.md`](examples/churn/checkup.md).

## Install

In Claude Code:

```
/plugin marketplace add Sifaaurahman18/model-doctor
/plugin install model-doctor@model-doctor
```

The data checks need Python 3.10+ with scikit-learn and pandas:

```bash
pip install "scikit-learn>=1.4" "pandas>=2.0"
```

Then open your project and describe the problem, or call `/model-doctor:model-doctor`.

## How it works

1. **History.** Claude reads the code and data, and asks only what the files cannot answer.
2. **Examination.** Two scripts look for symptoms in the code, the data and the predictions.
3. **Diagnosis.** Each suspicion is tested with an experiment.
4. **Prescription.** You see the plan first, including any score that is about to drop.
5. **Treatment.** One fix at a time, measured each time.
6. **Report.** Verdict, evidence, before and after, and what is still unknown.

## What it checks

| Area | Checks |
|---|---|
| Leakage | Columns that give the answer away, test rows found in train, preprocessing or resampling before the split, features from the future |
| Split | Random split compared with splits by group and by time |
| Metric | Accuracy trap, threshold, calibration, uncertainty of the score |
| Model | Overfitting, no better than guessing, beaten by a standard model, weak slices |
| Data | Repeated rows, contradictory labels, class imbalance, drift, unseen categories |

## Use the scripts without Claude

```bash
python skills/model-doctor/scripts/scan_code.py my_project/
```

```bash
python skills/model-doctor/scripts/checkup.py --train train.csv --test test.csv --target churned
```

Add `--score-col` or `--pred-col` to examine predictions from any framework, including PyTorch, XGBoost and R. See `--help` for every option.

## Limits

- Tabular classification and regression only. No images, audio or LLMs.
- Findings are **suspicions**. A very strong column is not always a leak: on the iris data, petal length is flagged although it is legitimate. That is why there is a step for proof.
- "No findings" means the checks that ran found nothing. It does not guarantee a healthy model.
- Model files (`.joblib`, `.pkl`) can run code when opened. The script refuses them unless you add `--trust-model`.
- The scripts run on your machine and send nothing anywhere. File contents and results that Claude reads are still processed by Claude, so follow your own data rules.

## Development

```bash
pip install -r requirements-dev.txt
```

```bash
python -m pytest
```

[MIT](LICENSE) licensed.
