---
name: model-doctor
description: Diagnose and repair machine learning models that misbehave, on tabular data. Finds data leakage, overfitting, wrong splits, misleading metrics, drift, bad thresholds and poor calibration, then confirms the cause with an experiment and fixes the training code. Use this skill whenever someone has a model whose results are bad, suspicious or confusing, even if they never say "diagnose" - for example "my accuracy is 99%, is that right?", "works in the notebook but fails in production", "the test score is much lower than train", "it predicts everything as class 0", "why is my model bad", "review my training notebook before I ship". Also for Indonesian requests such as "modelku jelek", "akurasi ketinggian", "kok beda sama production", "cek model saya", "overfitting ya?". Not for building a first model from scratch, tuning LLM prompts, or plain data visualisation.
---

# Model Doctor

Find out why a model misbehaves, prove it, fix it, and show an honest before and after.

A good doctor examines before prescribing. The usual failure here is to hear "my model is bad" and reach for a bigger algorithm or more tuning, when the score itself was never trustworthy. So the order below matters: a wrong measurement makes every later comparison meaningless.

Reply in the language the person writes in. Match their level: explain a term such as "leakage" in a few words the first time, unless they clearly know it.

## 1. Take the history

Look before asking. Read the training code, notebooks, data headers and saved results in the project. Then work out:

- **Symptom:** what they saw, and where (notebook, test set, production).
- **Prediction moment:** when the model is used, and what is known by then. This decides what counts as leakage, and no script can work it out.
- **Unit:** what one row is, and whether the same customer, patient or machine appears in several rows.
- **Cost:** which mistake hurts more, a miss or a false alarm.

Ask only for what the files do not answer and what would change the diagnosis, in one short message. If they are not around to answer, state your assumption and carry on.

## 2. Examine

Two scripts sit in `scripts/` next to this file. Neither changes anything in the project. Quote the paths, since folders often contain spaces.

**Read the code for known mistakes** (Python files and notebooks, standard library only):

```bash
python "<skill-dir>/scripts/scan_code.py" "path/to/project"
```

**Examine the data and the model** (needs scikit-learn 1.4+ and pandas 2+):

```bash
python "<skill-dir>/scripts/checkup.py" --train train.csv --test test.csv --target churned
```

| Add | When |
|---|---|
| `--group customer_id` | the same entity has several rows |
| `--time order_date` | rows happen over time, or the model predicts the future |
| `--ignore col1 col2` | columns that the model does not use |
| `--positive yes` | the positive class was guessed wrongly |
| `--score-col proba` and/or `--pred-col pred` | predictions are saved as columns in both tables. Works with any framework: PyTorch, XGBoost, R |
| `--model model.joblib --trust-model` | a scikit-learn compatible model that takes the raw columns |
| `--report out.md`, `--json out.json` | the result should be kept |

Things to know:

- Use the project's own Python environment. If a package is missing, ask before installing it.
- Loading a model file runs code from it. Add `--trust-model` only for a file the person made or vouches for. Otherwise use prediction columns.
- With one unsplit table, run it with `--train` alone, then recreate the project's own split to check the model.
- If features are built inside the training script, write the tables it really trains on to a temporary folder, with predictions as columns, and examine those. That tests what the model saw.
- Read "Checks skipped". A skipped check is an unknown, not a pass. If it names a candidate group or date column that fits, run again with it.

Then read the training code yourself, from loading to final score. The scan knows common patterns only and cannot follow data across files.

## 3. Diagnose

The scripts report suspicions. Turn each important one into a yes or no before calling it a cause:

| Suspicion | How to confirm |
|---|---|
| Leaky feature | Find out when it is recorded, then compare scores without it |
| Overlap or shared groups | Rebuild the split without it and compare scores |
| Overfitting | Compare simpler settings by cross-validation |
| Wrong metric | Show the confusion matrix beside "always answer the commonest class" |
| Drift | Look at the moved columns; check units, encoding and dates first |

For a leaky feature these are two separate facts. The drop in score proves that the model depends on the column. Only the source (the code, SQL or person that fills it in) proves when it is recorded. If you inferred the timing from the column's name or values, call that part "very likely", say so, and list the question for whoever owns the data.

A strong feature is not automatically a leak. Petal length nearly identifies an iris species, and that is fine because it is known when you need it. Timing decides, not strength.

Handle causes in this order, because each one distorts those after it:

1. **Leakage and broken data**: the score is fiction until this is fixed.
2. **Split**: it must imitate how the model will be used.
3. **Metric and threshold**: they must reflect what mistakes cost.
4. **Overfitting or underfitting**: only now do model changes mean anything.
5. **Drift and production mismatch**: why a truly good score fades.

Read the reference that matches what you found:

- `references/leakage.md`: types of leakage, how to prove each, how to treat it
- `references/evaluation.md`: choosing a split, metric and threshold; calibration; how sure a score is
- `references/generalization.md`: overfitting, underfitting, drift, "works in the notebook, fails in production"

Say how sure you are, because people act differently on "confirmed" and "suspected".

## 4. Prescribe

Before changing their code, show the diagnosis and the plan: what is wrong, the evidence, what you will change, and what will probably happen to the score. Warn them when the score is going to fall. An honest 0.76 beats a fictional 1.00, but it is a nasty surprise if nobody mentioned it.

If they already asked for the fix, go ahead with changes that follow directly from a confirmed cause. Check with them first about dropping a feature whose timing you could not establish, changing what is predicted, or anything that alters their data files.

## 5. Treat

- Fix one cause at a time and re-measure, so that each change has a known effect.
- Keep raw data untouched. Fix problems in code, where they can be seen and repeated.
- If the project is not in version control, first copy each file you will change to `<name>_original.<ext>` beside it, so the person can find it and go back.
- Put preprocessing in a `Pipeline`, so that it is learned from training rows only.
- Choose models, settings and thresholds on training data by cross-validation. Use the test set once, at the end. Looking at it repeatedly turns it into training data.
- Change what the diagnosis calls for, and leave the rest of their code and style alone. That includes model settings: change one only after cross-validation shows that it beats what they had, and report that comparison.
- Give the final score with its spread, from cross-validation folds or the interval in the checkup. One number from one split invites false confidence.
- Compare before and after on the same honest split and metric. Setting the old score on the leaky split against the new one on the clean split shows only that the ruler changed, so say so if you show both.

Then verify, since a fix that was never re-examined is only a hope:

1. Run the fixed code from start to finish.
2. Run `scan_code.py` on it.
3. Save the cleaned train and test tables, with the new predictions as a column, to a temporary folder and run `checkup.py` on them with `--score-col` or `--pred-col`. This checks the leak, the overlap, the fit and the threshold in one go, and prints the interval.

If a finding remains, explain why it is acceptable or keep working.

## 6. Report

Finish with the report described in `references/report-template.md`: short, verdict first, numbers with evidence, and what is still unknown.

If nothing is wrong, say so and list what was checked. If the model is about as good as this data allows, say that too: better features or more data will help more than another algorithm.
