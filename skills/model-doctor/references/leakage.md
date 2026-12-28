# Leakage

Leakage means the model gets information in training that it will not have when it is used. The score looks great and production disappoints.

One question settles most cases: **at the moment of prediction, would this value already exist, and be the same?**

## Contents

- Types and how to prove them
- Treatments
- What is not leakage

## Types and how to prove them

### A feature recorded after the outcome

Checks: `leaky-feature`, `too-good-to-be-true`

Typical names contain: closing, final, settled, refund, cancelled, reason, status, resolved, total, days_until. The column may also be blank until the outcome happens, so that the blank itself is the answer.

Prove it:
1. Find where the column is written: source code, SQL, data dictionary, or the person who owns the table.
2. Cross-tabulate it with the target. A value or a blank that appears in one class only is a strong sign.
3. Train with and without it. The checkup prints both scores under "Reference model".

Watch for relatives. After removing `closing_bill`, look for `closing_bill_date` and `account_status`. Run the checkup again until the strongest single columns look plausible.

### Preprocessing learned from all rows

Checks: `fit-before-split`, `fill-before-split`, `aggregate-before-split`

The damage varies, so measure instead of assuming:
- Scaling or mean imputation on plenty of rows: usually tiny. Fix it, but do not blame it for a large gap.
- Feature selection, target encoding or anything else that sees the target: can be severe. With many columns and few rows, selecting first can turn pure noise into a high score.

### Resampling before the split

Check: `resample-before-split`

SMOTE and oversampling create copies or blends of rows. If that happens first, relatives of test rows are in training. It also changes the class mix of the test set, so precision is wrong as well.

### Shared rows or entities

Checks: `train-test-overlap`, `duplicate-rows`, `random-split-hides-group`

Several scans of one patient, visits by one customer or frames of one video resemble each other. The model recognises the entity instead of learning the pattern.

Prove it: compare a random split with a split by group. The checkup does this when given `--group`.

### The future

Checks: `random-split-hides-time`, `time-overlap`, `looks-ahead`

Look for rolling windows that include the current row or later ones, lifetime totals joined onto old events, and lookup tables that show today's value instead of the value at that time.

### Tuning on the test set

Check: `tuned-on-test`

Early stopping, model choice or threshold choice on the test set makes its score optimistic. The more options tried, the worse it gets.

## Treatments

| Cause | Treatment |
|---|---|
| Recorded after the outcome | Drop it, or rebuild it as it was known at prediction time |
| Preprocessing on all rows | `Pipeline` with `ColumnTransformer`, fitted on the training part |
| Target encoding | `sklearn.preprocessing.TargetEncoder` inside the pipeline; it cross-fits |
| Resampling | `imblearn.pipeline.Pipeline`, or class weights with no resampling at all |
| Duplicates | Remove before splitting |
| Entities | `GroupShuffleSplit`, `GroupKFold`, `StratifiedGroupKFold` |
| Time | Cut at a date, or `TimeSeriesSplit`; use the `gap` argument if outcomes take time to become known |
| Tuning on test | Separate validation data, or nested cross-validation |

```python
model = make_pipeline(
    make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), categorical),
        (make_pipeline(SimpleImputer(), StandardScaler()), numeric),
    ),
    LogisticRegression(max_iter=1000),
)
scores = cross_val_score(model, X_train, y_train, cv=GroupKFold(5), groups=customer, scoring="roc_auc")
```

## What is not leakage

- A strong feature that is known in time. Last month's sales may predict this month's very well, and legitimately.
- The same customer in train and test, if the model will only ever serve existing customers. Even so, split by time.
- Missing values that carry meaning, if they are missing for the same reason at prediction time.
