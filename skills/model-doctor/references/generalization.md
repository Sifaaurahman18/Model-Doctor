# Generalisation: overfitting, underfitting, drift, production

Settle leakage, split and metric first. Until then these symptoms cannot be read.

## Contents

- Reading train against held-out
- Overfitting
- Underfitting
- Weak slices
- Drift
- Works in the notebook, fails in production

## Reading train against held-out

| Train | Held-out | Likely meaning |
|---|---|---|
| High | Much lower | Overfitting, or the two sets differ (check drift) |
| Low | Low, similar | Underfitting, or little signal in the features |
| High | High | Good, or leakage. Check before celebrating |
| Low | Higher | Easier test set, a small one, or a bug |

A forest that scores 1.00 on its training rows is normal. The size of the gap is not the target. The held-out score is.

## Overfitting

Check: `overfitting`

Draw a learning curve with `LearningCurveDisplay`. If the held-out score still climbs at full size, more data will help. If it is flat, simplify.

In rough order of value:
1. Remove features that make no sense or barely vary.
2. Limit the model: larger `min_samples_leaf`, smaller `max_depth`, smaller `C`, larger `alpha`; for boosting a lower learning rate with early stopping on validation data.
3. Try a simple linear model. On small data it often wins.
4. Get more rows.

Judge each by the cross-validated score. Shrinking the gap by making the training score worse is no improvement.

## Underfitting

Checks: `beaten-by-reference`, `no-better-than-guessing`

1. If it is no better than guessing, suspect a bug first: shuffled labels, misaligned indexes after a join, or the wrong target column. Check ten rows by hand against the source.
2. If the reference model does better, compare what it receives. Dropped columns, categories encoded as arbitrary numbers for a linear model, and unscaled inputs for SVM, k-NN or neural networks are common.
3. If both are poor, the features hold little signal. Talk to someone who knows the domain about what drives the outcome. That beats tuning.

## Weak slices

Check: `weak-slice`

Look at how many training rows the slice has, whether its labels are reliable, and whether it behaves differently. Then collect more, fix the labels, or add a feature that captures the difference. If the slice is a group of people, raise it as a fairness question, not just an accuracy one.

A slice with more positives naturally has more errors in an imbalanced problem, so compare its recall and precision as well.

## Drift

Checks: `data-drift`, `unseen-categories`, `target-shift`

Rule out bugs before blaming the world:

1. **Units and formats:** cents against whole currency, decimal commas, dates with day and month swapped.
2. **Encoding:** "Jakarta" against "JAKARTA ", new codes, a default that changed from blank to 0.
3. **Collection:** a new form, a new sensor, a filter in the query.
4. **Real change:** new market, season, policy, behaviour.

The first three are fixed in the pipeline. For real change, retrain on recent data, consider weighting recent rows, and agree on when to retrain. Drift in a column the model hardly uses may not matter, so check the score before acting.

## Works in the notebook, fails in production

Take a handful of real production requests and compare, step by step:

1. **Same input?** Recompute the features for those cases with the training code. Any difference is the bug, and this is the most common cause by far.
2. **Same model?** Version, package versions, column order.
3. **Same question?** The training rows may be filtered in a way production is not, for example to customers who stayed a full year.
4. **Same time?** Features may be fresher in the training table than they are live.
5. **Honest offline score?** Go back to leakage and split.

Prevent it by saving the whole `Pipeline` instead of the bare model, computing features with the same code in both places, and logging inputs and predictions so that this comparison is possible.
