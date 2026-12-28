# Model Doctor checkup

- **Target:** churned
- **Task:** binary (positive class: yes)
- **Train rows:** 3180
- **Features checked:** 7
- **Treated as id:** customer_id
- **Treated as free text:** none
- **Strongest single columns:**
  - closing_bill: 1
  - support_calls: 0.6289
  - tenure_months: 0.6137
  - contract: 0.6027
  - last_login_days: 0.5891
- **Reference model roc auc:**
  - with suspects: 1
  - without suspects: 0.7426

## Findings (1 critical, 1 warning, 1 info)

### 1. [CRITICAL] 'closing_bill' predicts the target almost by itself

- **Evidence:** Cross-validated ROC AUC using only this column: 1.000. Best column below suspicion: 0.629.
- **Why it matters:** A column this strong is often recorded after the outcome, or computed from it, so it will not exist when the model makes a real prediction.
- **Next step:** Ask when and how 'closing_bill' gets its value. If that is after the prediction moment, remove it and re-measure.
- **Check:** `leaky-feature`

### 2. [WARNING] 5.7% of training rows are repeats of another row

- **Evidence:** 180 of 3180 rows match an earlier row on every column except IDs.
- **Why it matters:** Copies that fall on both sides of a split let the model answer from memory, which inflates the score.
- **Next step:** Find out why they repeat. Remove true duplicates before splitting; if repeats are real events, split by entity.
- **Check:** `duplicate-rows`

### 3. [INFO] Class 'yes' is only 13.9% of the data

- **Evidence:** 442 of 3180 rows. Always answering 'no' already scores 86.1% accuracy.
- **Why it matters:** Accuracy looks excellent here even for a model that never finds the rare class.
- **Next step:** Judge the model on recall, precision and PR AUC for the rare class, and stratify the split.
- **Check:** `class-imbalance`

## Checks run

- Data quality: duplicates, contradictions, missing values, useless columns
- Class balance
- Leakage: does any single column give the answer away

## Checks skipped

- Leakage: training rows that reappear in the test table: no test table was given
- Split honesty: random split against a split by group: no --group column was given; this table has a candidate: customer_id
- Split honesty: random split against a split by time: no --time column was given
- Drift: do train and test look like the same population: no test table was given
- Model checks: fit, metric, threshold, calibration, slices: no model or predictions were given
