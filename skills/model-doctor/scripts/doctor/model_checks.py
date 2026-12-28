"""Checks on what a trained model predicts: fit, honesty of the score, and where it fails."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from . import frame as fr
from .data_checks import Case
from .report import Report, UserError

GAP_WARNING = 0.05
GAP_CRITICAL = 0.15
TOO_GOOD = 0.99
MIN_SLICE = 30


@dataclass
class Predictions:
    """Predicted classes as codes (or numbers), plus a score for the positive class if there is one."""

    label: np.ndarray
    score: np.ndarray | None = None
    is_probability: bool = False


def load_model(path):
    import joblib

    try:
        return joblib.load(path)
    except FileNotFoundError as error:
        raise UserError(f"Model file not found: {path}") from error
    except Exception as error:  # unpickling can raise anything at all
        raise UserError(
            f"Could not load the model ({type(error).__name__}: {error}). Run this in the environment that trained it, "
            "or save its predictions as columns and pass --pred-col / --score-col."
        ) from error


def predict(model, case: Case, df: pd.DataFrame, ignore: set) -> Predictions:
    wanted = getattr(model, "feature_names_in_", None)
    if wanted is None:
        columns = [c for c in df.columns if c not in ignore]
    else:
        columns = list(wanted)
        absent = [c for c in columns if c not in df.columns]
        if absent:
            raise UserError(
                f"The model expects columns that are not in the table: {absent[:10]}. If features are built outside the "
                "model, save its predictions as columns and pass --pred-col / --score-col."
            )
    X = df[columns]
    try:
        raw = np.asarray(model.predict(X))
        if case.task == "regression":
            return Predictions(raw.astype(float).ravel())
        score, is_probability = None, False
        if case.task == "binary":
            positive = [i for i, c in enumerate(model.classes_) if str(c) == str(case.classes[1])] if hasattr(model, "classes_") else [1]
            if hasattr(model, "predict_proba") and positive:
                score, is_probability = np.asarray(model.predict_proba(X))[:, positive[0]], True
            elif hasattr(model, "decision_function") and positive:
                score = np.asarray(model.decision_function(X)) * (1 if positive[0] == 1 else -1)
    except UserError:
        raise
    except Exception as error:  # whatever the model raises, the person needs the same advice
        raise UserError(
            f"The model could not predict on this table ({type(error).__name__}: {error}). "
            "Save its predictions as columns and pass --pred-col / --score-col."
        ) from error
    return Predictions(encode_labels(raw, case), score, is_probability)


def from_columns(df: pd.DataFrame, case: Case, pred_col, score_col) -> Predictions:
    for col in (pred_col, score_col):
        if col and df[col].isna().any():
            raise UserError(f"Column '{col}' has missing predictions.")
    if case.task == "regression":
        if not pred_col:
            raise UserError("A numeric target needs --pred-col, the predicted value.")
        return Predictions(df[pred_col].to_numpy(dtype=float))
    score, is_probability = None, False
    if score_col:
        if case.task != "binary":
            raise UserError("--score-col only applies to a target with two classes.")
        score = df[score_col].to_numpy(dtype=float)
        is_probability = bool(score.min() >= 0 and score.max() <= 1)
    if pred_col:
        return Predictions(encode_labels(df[pred_col].to_numpy(), case), score, is_probability)
    if not is_probability:
        raise UserError(f"'{score_col}' is not a probability, so pass --pred-col as well.")
    return Predictions((score >= 0.5).astype(int), score, True)


def encode_labels(raw, case: Case) -> np.ndarray:
    codes = {label_key(c): i for i, c in enumerate(case.classes)}
    unknown = {label_key(v) for v in raw} - set(codes)
    if unknown:
        raise UserError(
            f"Predictions contain {sorted(unknown)[:5]}, but the target's classes are {sorted(codes)}. "
            "Map them to the same labels first."
        )
    return np.array([codes[label_key(v)] for v in raw])


def label_key(value) -> str:
    """'1', 1, 1.0 and True should all count as the same label."""
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def measure(task: str, y, p: Predictions) -> dict:
    if task == "regression":
        return {
            "R²": float(skm.r2_score(y, p.label)),
            "MAE": float(skm.mean_absolute_error(y, p.label)),
            "RMSE": float(np.sqrt(np.mean((y - p.label) ** 2))),
        }
    out = {
        "accuracy": float(skm.accuracy_score(y, p.label)),
        "balanced accuracy": float(np.mean([np.mean(p.label[y == c] == c) for c in np.unique(y)])),
        "MCC": float(skm.matthews_corrcoef(y, p.label)),
    }
    if task == "multiclass":
        out["macro F1"] = float(skm.f1_score(y, p.label, average="macro", zero_division=0))
        return out
    out["precision"] = float(skm.precision_score(y, p.label, zero_division=0))
    out["recall"] = float(skm.recall_score(y, p.label, zero_division=0))
    out["F1"] = float(skm.f1_score(y, p.label, zero_division=0))
    if p.score is not None and len(np.unique(y)) == 2:
        out["ROC AUC"] = float(skm.roc_auc_score(y, p.score))
        out["PR AUC"] = float(skm.average_precision_score(y, p.score))
        if p.is_probability:
            out["Brier score"] = float(np.mean((p.score - y) ** 2))
    return out


def headline(task: str, measured: dict) -> str:
    if task == "regression":
        return "R²"
    return "ROC AUC" if "ROC AUC" in measured else "balanced accuracy"


def guess_level(task: str, name: str, n_classes: int) -> float:
    """What the headline metric gives a model that ignores its input."""
    if task == "regression":
        return 0.0
    return 0.5 if name == "ROC AUC" else 1 / n_classes


def bootstrap(task: str, y, p: Predictions, name: str, rounds: int = 300) -> tuple[float, float]:
    rng = np.random.default_rng(fr.SEED)
    values = []
    for _ in range(rounds):
        pick = rng.integers(0, len(y), len(y))
        if task != "regression" and len(np.unique(y[pick])) < len(np.unique(y)):
            continue
        part = Predictions(p.label[pick], None if p.score is None else p.score[pick], p.is_probability)
        if name == "ROC AUC":
            values.append(skm.roc_auc_score(y[pick], part.score))
        elif name == "R²":
            values.append(skm.r2_score(y[pick], part.label))
        else:
            values.append(np.mean([np.mean(part.label[y[pick] == c] == c) for c in np.unique(y)]))
    if len(values) < rounds / 2:
        return float("nan"), float("nan")
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def check_model(case: Case, on_train: Predictions, on_test: Predictions, report: Report):
    if case.task != "regression" and len(np.unique(case.y_test)) < 2:
        only = case.classes[int(case.y_test[0])]
        report.add(
            "single-class-test",
            "critical",
            f"Every test row has the class '{only}'",
            f"{len(case.y_test)} rows, one class.",
            "With one class there is no way to tell a good model from one that always gives the same answer.",
            "Rebuild the test set so that it holds every class, for example with a stratified split.",
        )
        report.skipped("Model checks: fit, metric, threshold, calibration, slices", "the test table holds a single class")
        return
    train, test = measure(case.task, case.y_train, on_train), measure(case.task, case.y_test, on_test)
    report.summary["model_on_train"], report.summary["model_on_test"] = train, test
    name = headline(case.task, test)
    if name not in train:
        raise UserError("The training table holds a single class, so the model cannot be compared across tables.")
    low, high = bootstrap(case.task, case.y_test, on_test, name)
    report.summary["test_95_percent_interval"] = {name: f"{low:.3f} to {high:.3f}"}
    check_fit(case, train, test, name, low, high, report)
    check_yardstick(case, test, name, report)
    check_metric_trap(case, test, report)
    check_threshold(case, on_test, report)
    check_calibration(case, on_test, report)
    check_slices(case, on_test, report)


def check_fit(case, train, test, name, low, high, report):
    report.ran("Fit: train against test, against guessing, and how sure the test score is")
    n_classes = len(case.classes) if case.classes else 0
    floor = guess_level(case.task, name, n_classes)
    gap = train[name] - test[name]
    shown = f"{name}: {train[name]:.3f} on train, {test[name]:.3f} on test (95% interval {low:.3f} to {high:.3f})."
    if np.isfinite(low) and low <= floor:
        report.add(
            "no-better-than-guessing",
            "critical",
            "The test score is not clearly better than guessing",
            f"{shown} Guessing gives {floor:.2f}.",
            "Whatever the model learned does not carry over to new data.",
            "Check that rows and labels line up and that features are built the same way in both tables, "
            "before trying other algorithms.",
        )
    if gap >= GAP_WARNING and not train[name] <= high:
        report.add(
            "overfitting",
            "critical" if gap >= GAP_CRITICAL else "warning",
            "The model does clearly better on data it has seen",
            shown,
            "Part of what it learned is noise from the training rows. Flexible models such as forests nearly always show "
            "some gap, so what counts is whether a simpler setting scores better on held-out data.",
            "Compare simpler or more regularised settings with cross-validation, and keep the change only if that improves.",
            {"gap": gap},
        )
    if test[name] >= TOO_GOOD:
        report.add(
            "too-good-to-be-true",
            "critical",
            f"A test {name} of {test[name]:.3f} is suspicious",
            shown,
            "Real problems are rarely this clean. Leakage or shared rows explain it more often than a great model.",
            "Rule out leaky features and train/test overlap before reporting this number to anyone.",
        )
    if np.isfinite(low) and high - low >= 0.10:
        report.add(
            "uncertain-test-score",
            "warning",
            "The test set is too small to pin the score down",
            f"{shown} That is a spread of {high - low:.2f} from {len(case.y_test)} rows.",
            "Differences between models smaller than this spread may be pure luck.",
            "Use repeated cross-validation, or collect more test rows, before choosing between models.",
        )


def check_yardstick(case, test, name, report):
    label = "Yardstick: an untuned reference model on the same tables"
    columns = [c for c in case.X_train.columns if c in case.X_test.columns and c not in (case.time, case.group)]
    if not columns or (case.task != "regression" and np.bincount(case.y_train).min() < 5):
        report.skipped(label, "too few usable features or rows")
        return
    model = fr.reference_model(case.task, case.X_train[columns], case.schema)
    model.fit(case.X_train[columns], case.y_train)
    pred = Predictions(model.predict(case.X_test[columns]))
    if case.task == "binary":
        pred.score, pred.is_probability = model.predict_proba(case.X_test[columns])[:, 1], True
    reference = measure(case.task, case.y_test, pred).get(name)
    if reference is None:
        report.skipped(label, "the test table holds a single class")
        return
    report.ran(label)
    report.summary["reference_model_on_test"] = {name: reference}
    if reference - test[name] >= 0.05:
        report.add(
            "beaten-by-reference",
            "warning",
            "An untuned standard model does better",
            f"{name} on test: {test[name]:.3f} for this model, {reference:.3f} for gradient boosting with default settings.",
            "There is signal in these columns that the model is not picking up. If the reference score comes from a leaky "
            "column, this finding says nothing.",
            "Settle any leakage finding first. Then look at preprocessing, dropped columns and model settings.",
            {"reference": reference},
        )


def check_metric_trap(case, test, report):
    if case.task == "regression":
        return
    report.ran("Metric: does accuracy hide a class the model never finds")
    majority = float(np.bincount(case.y_test).max() / len(case.y_test))
    if test["accuracy"] >= 0.80 and test["balanced accuracy"] <= test["accuracy"] - 0.15:
        extra = f", recall for '{case.classes[1]}' {test['recall']:.1%}" if case.task == "binary" else ""
        report.add(
            "accuracy-trap",
            "critical" if test["accuracy"] - majority < 0.02 else "warning",
            "Accuracy looks good while whole classes are missed",
            f"Accuracy {test['accuracy']:.1%}, but always answering the commonest class gives {majority:.1%}. "
            f"Balanced accuracy {test['balanced accuracy']:.1%}{extra}.",
            "Accuracy rewards the common class and hides failure on the class people usually care about.",
            "Report recall, precision and PR AUC, then tune the threshold or class weights on validation data.",
        )


def check_threshold(case, p: Predictions, report):
    name = "Threshold: is the cut-off a sensible one"
    if case.task != "binary" or not p.is_probability or len(np.unique(case.y_test)) < 2:
        report.skipped(name, "needs a two-class target and predicted probabilities")
        return
    report.ran(name)
    precision, recall, cuts = skm.precision_recall_curve(case.y_test, p.score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best = int(f1.argmax())
    now = float(skm.f1_score(case.y_test, p.label, zero_division=0))
    if f1[best] - now >= 0.05:
        report.add(
            "poor-threshold",
            "warning" if f1[best] - now >= 0.10 else "info",
            "The decision threshold leaves performance on the table",
            f"F1 is {now:.3f} with the current decisions and could reach about {f1[best]:.3f} near a cut-off of {cuts[best]:.2f}.",
            "The ranking is better than the decisions made from it. The 0.5 default suits few real problems.",
            "Choose the threshold on validation data, not on this test set, and weigh what a miss costs against a false alarm.",
            {"suggested_threshold": float(cuts[best])},
        )


def calibration_error(y, score, bins=10) -> float:
    order = np.argsort(score, kind="stable")
    parts = [part for part in np.array_split(order, bins) if len(part)]
    return float(sum(len(i) * abs(y[i].mean() - score[i].mean()) for i in parts) / len(y))


def check_calibration(case, p: Predictions, report):
    name = "Calibration: do predicted probabilities match reality"
    if case.task != "binary" or not p.is_probability or len(case.y_test) < 200:
        report.skipped(name, "needs a two-class target, probabilities and at least 200 test rows")
        return
    report.ran(name)
    actual = calibration_error(case.y_test, p.score)
    # Even perfect probabilities look a bit off on finite data, so compare with simulated perfect ones.
    rng = np.random.default_rng(fr.SEED)
    luck = np.quantile(
        [calibration_error((rng.random(len(p.score)) < p.score).astype(int), p.score) for _ in range(200)], 0.95
    )
    if actual >= 0.05 and actual > luck:
        report.add(
            "miscalibrated",
            "warning",
            "Predicted probabilities do not mean what they say",
            f"Average gap between predicted and actual rate: {actual:.3f} (chance alone explains up to {luck:.3f}). "
            f"Mean prediction {p.score.mean():.1%}, actual rate {case.y_test.mean():.1%}.",
            "Ranking still works, but expected-value sums and fixed cut-offs based on these numbers will be wrong.",
            "Wrap the model in CalibratedClassifierCV. If classes were resampled or reweighted, that is the likely cause.",
            {"ece": actual},
        )


def check_slices(case, p: Predictions, report):
    name = "Slices: is there a group the model serves badly"
    if len(case.y_test) < 200:
        report.skipped(name, "needs at least 200 test rows")
        return
    report.ran(name)
    regression = case.task == "regression"
    loss = np.abs(case.y_test - p.label) if regression else (case.y_test != p.label).astype(float)
    overall, tested, found = loss.mean(), 0, []
    for col in case.X_test.columns:
        values = case.X_test[col]
        if col in case.schema.categorical:
            if values.nunique() > 30:
                continue
            slices = values.fillna("missing").astype(str)
        else:
            try:
                slices = pd.qcut(values, 4, duplicates="drop").astype(str)
            except ValueError:
                continue
        for level, rows in slices.groupby(slices).indices.items():
            rest = np.delete(loss, rows)
            if len(rows) < MIN_SLICE or len(rest) < MIN_SLICE:
                continue
            tested += 1
            spread = np.sqrt(loss[rows].var() / len(rows) + rest.var() / len(rest))
            z = (loss[rows].mean() - rest.mean()) / spread if spread > 0 else 0.0
            # A strict cut-off, because dozens of slices are tested at once.
            if z > 4 and loss[rows].mean() >= 1.5 * overall:
                found.append((loss[rows].mean(), f"{col} = {level}", len(rows)))
    if found:
        found.sort(reverse=True)
        unit = "average error" if regression else "error rate"
        show = (lambda v: f"{v:.4g}") if regression else (lambda v: f"{v:.1%}")
        report.add(
            "weak-slice",
            "warning",
            f"Errors pile up in {len(found)} slice(s) of the data",
            f"Overall {unit} {show(overall)}. "
            + "; ".join(f"{label}: {show(value)} over {size} rows" for value, label, size in found[:5])
            + f". {tested} slices were tested.",
            "An average score hides groups that get poor predictions, which can also be a fairness problem.",
            "See whether these rows are scarce, mislabelled or harder by nature, then add data or features aimed at them.",
        )
