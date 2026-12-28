import json

import numpy as np
import pandas as pd
import pytest
from conftest import ids, severity

from doctor.report import UserError


def test_healthy_data_raises_no_alarm(checkup, healthy):
    report = checkup(healthy(), test=healthy(600))
    assert not [f for f in report.findings if f.severity != "info"]


def test_leaky_column_is_caught_and_its_effect_measured(checkup, healthy, rng):
    df = healthy()
    df["refund"] = np.where(df.y == 1, rng.normal(50, 5, len(df)), 0)
    report = checkup(df)
    leaks = [f for f in report.findings if f.id == "leaky-feature"]
    assert [f.details["column"] for f in leaks] == ["refund"]
    assert leaks[0].severity == "critical"
    scores = report.summary["reference_model_roc_auc"]
    assert scores["with suspects"] > 0.99 > 0.9 > scores["without suspects"]


def test_leak_through_missingness_is_explained(checkup, healthy, rng):
    df = healthy()
    df["closed_on_day"] = np.where(df.y == 1, rng.normal(size=len(df)), np.nan)
    leak = next(f for f in checkup(df).findings if f.id == "leaky-feature")
    assert "missing is enough" in leak.evidence


def test_leaky_category_is_caught(checkup, healthy):
    df = healthy()
    df["status"] = np.where(df.y == 1, "terminated", "active")
    assert "leaky-feature" in ids(checkup(df))


def test_regression_leak(checkup, rng):
    x = rng.normal(size=(800, 3))
    y = x @ [1.0, 2.0, 0.5] + rng.normal(size=800) * 2
    df = pd.DataFrame(x, columns=list("abc")).assign(y=y, copy=y * 1.1 + 3)
    report = checkup(df)
    assert [f.details["column"] for f in report.findings if f.id == "leaky-feature"] == ["copy"]


def test_train_test_overlap(checkup, healthy):
    train = healthy()
    test = pd.concat([healthy(400), train.sample(100, random_state=0)])
    report = checkup(train, test=test)
    assert severity(report, "train-test-overlap") == "critical"


def test_coincidental_matches_are_not_critical(checkup, rng):
    def coarse(n):
        a, b = rng.integers(0, 4, n), rng.integers(0, 3, n)
        return pd.DataFrame({"a": a, "b": b, "y": (rng.random(n) < 0.2 + a * 0.15).astype(int)})

    report = checkup(coarse(800), test=coarse(300))
    assert severity(report, "train-test-overlap") == "warning"


def test_group_leak_shows_up_as_a_split_gap(checkup, rng):
    patients = 120
    level, sick = rng.normal(size=(patients, 4)), rng.integers(0, 2, patients)
    who = np.repeat(np.arange(patients), 10)
    df = pd.DataFrame(level[who] + rng.normal(size=(len(who), 4)) * 0.05, columns=list("abcd"))
    df["patient"], df["y"] = who, sick[who]
    order = rng.permutation(len(df))
    report = checkup(df.iloc[order[:900]], "--group", "patient", test=df.iloc[order[900:]])
    assert severity(report, "random-split-hides-group") == "critical"
    assert severity(report, "group-overlap") == "warning"


def test_harmless_shared_groups_are_only_a_note(checkup, healthy, rng):
    train, test = (healthy(n).assign(store=rng.integers(0, 30, n)) for n in (1500, 500))
    report = checkup(train, "--group", "store", test=test)
    assert severity(report, "group-overlap") == "info"
    assert "random-split-hides-group" not in ids(report)


def test_time_shift_shows_up_as_a_split_gap(checkup, rng):
    n = 2000
    x, t = rng.normal(size=n), np.arange(n)
    flip = np.where(t < n * 0.75, 1, -1)
    y = (x * flip + rng.normal(size=n) * 0.3 > 0).astype(int)
    df = pd.DataFrame({"x": x, "z": rng.normal(size=n), "y": y})
    df["day"] = pd.date_range("2020-01-01", periods=n).astype(str)
    assert "random-split-hides-time" in ids(checkup(df, "--time", "day"))


def test_test_period_before_training_period(checkup, healthy):
    train, test = healthy(600), healthy(300)
    train["day"] = pd.date_range("2024-01-01", periods=600).astype(str)
    test["day"] = pd.date_range("2022-01-01", periods=300).astype(str)
    assert severity(checkup(train, "--time", "day", test=test), "time-overlap") == "critical"


def test_drift_and_unseen_categories(checkup, healthy):
    train, test = healthy(), healthy(600)
    test["a"] = test["a"] * 100
    test.loc[:200, "city"] = "surabaya"
    report = checkup(train, test=test)
    assert severity(report, "data-drift") == "critical"
    assert "unseen-categories" in ids(report)


def test_imbalance_duplicates_and_contradictions(checkup, rng):
    df = pd.DataFrame({"a": rng.normal(size=1000), "y": (np.arange(1000) < 40).astype(int)})
    clash = df.tail(30).assign(y=1)
    report = checkup(pd.concat([df, df.head(100), clash]))
    assert {"class-imbalance", "duplicate-rows", "contradictory-labels"} <= ids(report)


@pytest.mark.parametrize("labels", [["no", "yes"], ["B", "A", "C"]])
def test_text_targets(checkup, healthy, labels):
    df = healthy(900)
    df["y"] = [labels[(v + i % (len(labels) - 1)) % len(labels)] for i, v in enumerate(df.y)]
    assert checkup(df).summary["task"].startswith("binary" if len(labels) == 2 else "multiclass")


def test_ids_and_dates_are_not_used_as_categories(checkup, healthy):
    df = healthy(500)
    df["customerID"] = [f"C-{i}" for i in range(500)]
    df["paid"] = np.arange(500)[::-1]
    df["joined"] = pd.date_range("2021-01-01", periods=500).strftime("%Y-%m-%d")
    report = checkup(df)
    assert report.summary["treated_as_id"] == ["customerID"]
    assert report.summary["features_checked"] == 5


def test_repeating_id_is_an_id_and_hinted_as_group(checkup, healthy, rng):
    df = healthy(600)
    df["customer_id"] = [f"C-{i}" for i in rng.permutation(np.repeat(np.arange(400), 2)[:600])]
    report = checkup(df)
    assert report.summary["treated_as_id"] == ["customer_id"]
    assert any("customer_id" in s["reason"] for s in report.checks_skipped)


def test_coarse_repeats_are_only_a_note(checkup, rng):
    df = pd.DataFrame({"a": rng.integers(0, 4, 500), "b": rng.integers(0, 3, 500), "y": rng.integers(0, 2, 500)})
    report = checkup(df)
    assert {severity(report, "duplicate-rows"), severity(report, "contradictory-labels")} == {"info"}


def test_multiclass_with_a_class_too_rare_to_score(checkup, healthy):
    df = healthy(300).assign(y=lambda d: d.y.map({0: "p", 1: "q"}))
    df.loc[:1, "y"] = "z"
    assert checkup(df).summary["task"] == "multiclass"


def test_messy_tables_do_not_crash(checkup, healthy):
    df = healthy(400)
    df["empty"], df["fixed"] = np.nan, 3
    df["mixed"] = [1 if i % 2 else "x" for i in range(400)]
    df.loc[:5, "a"] = np.inf
    df["y"] = df["y"].astype(object)
    df.loc[10:20, "y"] = None
    report = checkup(df, test=df.head(200))
    assert "missing-target" in ids(report)
    json.loads(report.to_json())
    assert "# Model Doctor checkup" in report.to_markdown()


@pytest.mark.parametrize(
    "change, flags, message",
    [
        (lambda d: d, ["--group", "nope"], "Not in the training table"),
        (lambda d: d.assign(y=1), [], "distinct value"),
        (lambda d: d.assign(y=[f"t{i}" for i in range(len(d))]), [], "ID or free text"),
        (lambda d: d.head(10), [], "Too few rows"),
        (lambda d: d, ["--positive", "9"], "Positive class"),
        (lambda d: d, ["--time", "city"], "cannot be read as a date"),
    ],
)
def test_bad_input_gets_a_clear_message(checkup, healthy, change, flags, message):
    with pytest.raises(UserError, match=message):
        checkup(change(healthy(200)), *flags)
