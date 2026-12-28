import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import ids, severity
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

import checkup as command
from doctor.report import UserError


def pipeline(estimator):
    encode = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), ["city"]), remainder="passthrough")
    return make_pipeline(encode, estimator)


@pytest.fixture
def examine(checkup, tmp_path):
    def run(model, train, test):
        model.fit(train.drop(columns="y"), train["y"])
        joblib.dump(model, tmp_path / "model.joblib")
        return checkup(train, "--model", tmp_path / "model.joblib", "--trust-model", test=test)

    return run


def test_sound_model_raises_no_alarm(examine, healthy):
    report = examine(pipeline(LogisticRegression()), healthy(), healthy(1500))
    assert not [f for f in report.findings if f.severity != "info"]


def test_overfitting(examine, healthy):
    report = examine(pipeline(DecisionTreeClassifier(random_state=0)), healthy(), healthy(1500))
    assert severity(report, "overfitting") == "critical"
    assert "beaten-by-reference" in ids(report)


def test_text_labels_and_model_agree(examine, healthy):
    train, test = (healthy(n).assign(y=lambda d: d.y.map({0: "no", 1: "yes"})) for n in (1000, 1000))
    report = examine(pipeline(LogisticRegression()), train, test)
    assert report.summary["model_on_test"]["ROC AUC"] > 0.7


def test_model_file_needs_consent(checkup, healthy, tmp_path):
    with pytest.raises(UserError, match="--trust-model"):
        checkup(healthy(200), "--model", tmp_path / "m.joblib", test=healthy(100))


def test_guessing_and_accuracy_trap(checkup, rng):
    def make(n):
        y = (rng.random(n) < 0.05).astype(int)
        return pd.DataFrame({"a": rng.normal(size=n), "y": y, "p": rng.random(n) * 0.3})

    report = checkup(make(2000), "--score-col", "p", test=make(2000))
    assert severity(report, "no-better-than-guessing") == "critical"
    assert severity(report, "accuracy-trap") == "critical"


def test_prediction_columns_are_not_mistaken_for_leaks(checkup, healthy):
    train, test = healthy(800).assign(p=lambda d: d.y), healthy(800).assign(p=lambda d: d.y)
    report = checkup(train, "--pred-col", "p", test=test)
    assert "leaky-feature" not in ids(report)
    assert "too-good-to-be-true" in ids(report)


def test_calibration_and_threshold(checkup, rng):
    def make(n):
        a = rng.normal(size=n)
        p = 1 / (1 + np.exp(-(1.5 * a - 2)))
        return pd.DataFrame({"a": a, "y": (rng.random(n) < p).astype(int), "p": p, "squeezed": p / 3})

    train, test = make(3000), make(3000)
    honest = ids(checkup(train.drop(columns="squeezed"), "--score-col", "p", test=test.drop(columns="squeezed")))
    assert "miscalibrated" not in honest
    bad = ids(checkup(train.drop(columns="p"), "--score-col", "squeezed", test=test.drop(columns="p")))
    assert {"miscalibrated", "poor-threshold"} <= bad


def test_weak_slice_is_named(checkup, healthy, rng):
    def make():
        df = healthy(1500)
        wrong = np.where(df.city == "bandung", 0.6, 0.05)
        return df.assign(p=np.where(rng.random(len(df)) < wrong, 1 - df.y, df.y))

    finding = next(f for f in checkup(make(), "--pred-col", "p", test=make()).findings if f.id == "weak-slice")
    assert "city = bandung" in finding.evidence


def test_regression_predictions(checkup, rng):
    def make(n, noise):
        a = rng.normal(size=n)
        y = 3 * a + rng.normal(size=n)
        return pd.DataFrame({"a": a, "y": y, "p": y + rng.normal(size=n) * noise})

    report = checkup(make(800, 0.1), "--pred-col", "p", test=make(800, 3))
    assert "overfitting" in ids(report)


def test_single_class_test_table(checkup, healthy):
    df = healthy(300).assign(p=0.4)
    found = ids(checkup(df, "--score-col", "p", test=df[df.y == 1]))
    assert "single-class-test" in found and "overfitting" not in found


def test_mismatched_labels_are_explained(checkup, healthy):
    df = healthy(300).assign(p="maybe")
    with pytest.raises(UserError, match="Map them to the same labels"):
        checkup(df, "--pred-col", "p", test=df)


def test_command_line_writes_reports(healthy, tmp_path, capsys):
    healthy(300).to_csv(tmp_path / "t.csv", index=False)
    out = tmp_path / "deep" / "report.md"
    code = command.main(["--train", str(tmp_path / "t.csv"), "--target", "y", "--report", str(out), "--json", str(tmp_path / "r.json")])
    assert code == 0 and out.read_text().startswith("# Model Doctor checkup")
    assert command.main(["--train", "missing.csv", "--target", "y"]) == 2
    assert "File not found" in capsys.readouterr().err
