# Evaluation: split, metric, threshold, certainty

## Contents

- Choosing the split
- Choosing the metric
- Choosing the threshold
- Calibration
- How sure is the score

## Choosing the split

The test set should differ from training in the same way that production will.

| In production the model meets | Split |
|---|---|
| New rows of the same kind, unrelated to each other | Random, stratified for classification |
| New customers, patients or machines | By group |
| The future | By time, with the newest rows in the test set |
| New customers in the future | By both: later rows of entities not in training |
| New sites or countries | Leave one site out |

If the honest split scores much lower, the honest number is the real one. The random split was answering an easier question.

## Choosing the metric

Start from the decision the model supports, then choose.

| Situation | Look at |
|---|---|
| Balanced classes, similar costs | Accuracy, with the confusion matrix |
| Rare positives | PR AUC, recall and precision for the rare class |
| Limited capacity, such as 100 calls a day | Precision and recall in the top 100 |
| A miss is far worse than a false alarm | Recall at a precision you can live with, or expected cost |
| Ranking only | ROC AUC; with very rare positives also PR AUC |
| The probability itself is used | Brier score or log loss, and calibration |
| Several classes | Macro F1 and recall per class |
| Numbers, with outliers | MAE or median error |
| Numbers, where large misses hurt | RMSE |

Always put a naive answer next to it: the commonest class, the mean, or for time series the last known value. A PR AUC of 0.30 is excellent at 2% positives and poor at 40%, because guessing scores the positive rate.

ROC AUC can look comfortable when positives are rare, because the many easy negatives keep the false positive rate low.

## Choosing the threshold

Check: `poor-threshold`, `accuracy-trap`

0.5 is right only if the probabilities are calibrated and both mistakes cost the same. "It predicts everything as class 0" is often just this: the ranking is fine and the cut-off is too high.

1. Get out-of-fold probabilities on the training data: `cross_val_predict(..., method="predict_proba")`.
2. Choose the threshold there, by cost if costs are known: `cost = misses * cost_miss + false_alarms * cost_alarm`.
3. Apply it once to the test set.

`TunedThresholdClassifierCV` (scikit-learn 1.5+) does this for you. F1 is a stand-in for when nobody can state costs, so ask first.

Try a threshold before resampling. It is simpler and keeps the probabilities meaningful.

## Calibration

Check: `miscalibrated`

Calibrated means that among cases given 20%, about 20% turn out positive. It matters when the number is multiplied by money, shown to people, or compared with a fixed cut-off. It hardly matters for pure ranking.

Common causes are resampling, class weights, a changed base rate, and models that push scores to the extremes. Treat it with `CalibratedClassifierCV`, using isotonic for thousands of rows and sigmoid for fewer.

## How sure is the score

Check: `uncertain-test-score`

A score is an estimate. The checkup prints a 95% interval for the test score. Rows are not the limit, the rarer class is: a test set with 20 positives says little about recall.

- Before calling one model better, compare both on the same folds and look at the difference per fold.
- With little data, use `RepeatedStratifiedKFold` instead of a single split.
- A gain smaller than the spread between folds is not a gain yet.
- The interval covers sampling luck only. It says nothing about leakage or drift.
