"""Checks that need only the data: quality, leakage, splits and drift."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from . import frame as fr
from .report import Report

# One feature that almost settles the answer alone is rarely legitimate.
SOLO_CRITICAL = 0.98
SOLO_WARNING = 0.90
SOLO_GAP = 0.10  # ...and a warning needs it to stand well clear of the runner-up.
SPLIT_WARNING = 0.05
SPLIT_CRITICAL = 0.10
DRIFT_WARNING = 0.70  # ROC AUC of a model that tells train rows from test rows
DRIFT_CRITICAL = 0.85
PSI_LIMIT = 0.20


@dataclass
class Case:
    """Everything the checks share about one patient."""

    task: str
    target: str
    train: pd.DataFrame
    y_train: np.ndarray
    schema: fr.Schema
    X_train: pd.DataFrame
    test: pd.DataFrame | None = None
    y_test: np.ndarray | None = None
    X_test: pd.DataFrame | None = None
    classes: list | None = None  # original labels, in the order of their codes
    time: str | None = None
    group: str | None = None
    full_train: pd.DataFrame | None = None  # with ignored and prediction columns still in place
    full_test: pd.DataFrame | None = None

    def model(self, X=None):
        return lambda: fr.reference_model(self.task, self.X_train if X is None else X, self.schema)


def scorable(case: Case, max_folds: int = 5):
    """Rows that can take part in cross-validation, and how many folds they allow."""
    if case.task == "regression":
        rows = np.arange(len(case.y_train))
        return rows, min(max_folds, len(rows) // 10)
    counts = np.bincount(case.y_train)
    keep = np.flatnonzero(counts >= 5)
    rows = np.flatnonzero(np.isin(case.y_train, keep))
    if len(keep) < 2:
        return rows, 0
    return rows, int(min(max_folds, counts[keep].min()))


def is_coarse(table: pd.DataFrame) -> bool:
    return table.shape[1] == 0 or max(table[c].nunique() for c in table.columns) <= 100


def check_quality(case: Case, report: Report):
    report.ran("Data quality: duplicates, contradictions, missing values, useless columns")
    df, schema = case.train, case.schema
    content = [c for c in df.columns if c not in schema.ids and c != "Unnamed: 0"]
    has_features = any(c != case.target for c in content)
    duplicated = df.duplicated(subset=content, keep="first").mean() if has_features else 0.0
    # With only a few coarse columns, different people can look identical by chance.
    coarse = is_coarse(df[[c for c in content if c != case.target]])
    chance = " All columns are coarse, so many of these may be coincidence." if coarse else ""
    if duplicated >= 0.01:
        report.add(
            "duplicate-rows",
            "info" if coarse else "warning",
            f"{duplicated:.1%} of training rows are repeats of another row",
            f"{int(df.duplicated(subset=content).sum())} of {len(df)} rows match an earlier row on every column except IDs."
            + chance,
            "Copies that fall on both sides of a split let the model answer from memory, which inflates the score.",
            "Find out why they repeat. Remove true duplicates before splitting; if repeats are real events, split by entity.",
        )
    features = [c for c in content if c != case.target]
    if features:
        labels = df.groupby(features, dropna=False, sort=False)[case.target].nunique()
        sizes = df.groupby(features, dropna=False, sort=False)[case.target].size()
        clashing = int(sizes[labels > 1].sum()) if case.task != "regression" else 0
        if clashing / len(df) >= 0.01:
            report.add(
                "contradictory-labels",
                "info" if coarse else "warning",
                f"{clashing / len(df):.1%} of rows share identical features but have different targets",
                f"{clashing} rows belong to feature combinations that carry more than one label."
                + chance,
                "No model can get these all right, so they cap the reachable score.",
                "Check for labelling errors, or look for the missing feature that would tell these rows apart.",
            )
    missing = df[[c for c in df.columns if c != case.target]].isna().mean()
    sparse = missing[missing >= 0.5].sort_values(ascending=False)
    if len(sparse):
        report.add(
            "mostly-missing",
            "info",
            f"{len(sparse)} column(s) are at least half empty",
            ", ".join(f"{c} {v:.0%}" for c, v in sparse.head(10).items()),
            "They carry little signal, and the reason a value is missing may itself be tied to the target.",
            "Ask how each gets filled in. If it is filled only after the outcome, it is leakage.",
        )
    useless = schema.constant
    if useless:
        report.add(
            "constant-columns",
            "info",
            f"{len(useless)} column(s) never change",
            ", ".join(map(str, useless[:10])),
            "They add nothing and can hide a broken join or filter upstream.",
            "Drop them, after checking that they are meant to be constant.",
        )


def check_balance(case: Case, report: Report):
    if case.task == "regression":
        report.skipped("Class balance", "the target is a number, not a class")
        return
    report.ran("Class balance")
    counts = np.bincount(case.y_train, minlength=len(case.classes))
    share = counts / counts.sum()
    rare = int(share.argmin())
    if share[rare] < 0.20:
        report.add(
            "class-imbalance",
            "warning" if share[rare] < 0.10 else "info",
            f"Class '{case.classes[rare]}' is only {share[rare]:.1%} of the data",
            f"{counts[rare]} of {counts.sum()} rows. Always answering '{case.classes[int(share.argmax())]}' "
            f"already scores {share.max():.1%} accuracy.",
            "Accuracy looks excellent here even for a model that never finds the rare class.",
            "Judge the model on recall, precision and PR AUC for the rare class, and stratify the split.",
            {"rare_class": str(case.classes[rare]), "share": share[rare], "majority_accuracy": share.max()},
        )


def solo_scores(case: Case, rows: np.ndarray, n_folds: int) -> pd.Series:
    """How well each column predicts the target entirely on its own."""
    y = case.y_train[rows]
    if case.task != "regression":
        y = np.unique(y, return_inverse=True)[1]
    numeric_ids = [c for c in case.schema.ids if pd.api.types.is_numeric_dtype(case.train[c])]
    columns = [c for c in case.schema.usable + numeric_ids if c not in (case.time, case.group)]
    table = fr.tidy(case.train, case.schema, columns).iloc[rows]
    tree_class = DecisionTreeRegressor if case.task == "regression" else DecisionTreeClassifier
    leaf = max(5, len(rows) // 200)
    scores = {}
    for col in columns:
        X = table[[col]]

        def make(col=col):
            if col in case.schema.categorical:
                encoder = OneHotEncoder(max_categories=30, handle_unknown="infrequent_if_exist", sparse_output=False)
                return make_pipeline(encoder, tree_class(min_samples_leaf=leaf, random_state=fr.SEED))
            return tree_class(max_depth=5, min_samples_leaf=leaf, random_state=fr.SEED)

        splits = fr.folds(case.task, y, n_folds).split(X, y)
        scores[col] = fr.cv_score(make, case.task, X, y, splits)
    return pd.Series(scores, dtype=float).dropna().sort_values(ascending=False)


def check_leaky_features(case: Case, report: Report):
    name = "Leakage: does any single column give the answer away"
    rows, n_folds = scorable(case, 3)
    if n_folds < 2:
        report.skipped(name, "too few rows per class to cross-validate")
        return
    scores = solo_scores(case, rows, n_folds)
    if scores.empty:
        report.skipped(name, "there are no usable feature columns")
        return
    report.ran(name)
    metric = fr.score_name(case.task)
    report.summary["strongest_single_columns"] = {c: float(v) for c, v in scores.head(5).items()}
    # Regression features such as last month's value are often honestly strong, so ask for more there.
    warn_at = 0.95 if case.task == "regression" else SOLO_WARNING
    honest = scores[scores < warn_at]
    runner_up = honest.iloc[0] if len(honest) else (0.0 if case.task == "regression" else 0.5)
    suspects = [
        c for c, v in scores.items() if v >= SOLO_CRITICAL or (v >= warn_at and v - runner_up >= SOLO_GAP)
    ]
    for col in suspects:
        value = scores[col]
        blank = case.train[col].isna().iloc[rows]
        note = ""
        if case.task != "regression" and 0.01 < blank.mean() < 0.99:
            table = pd.crosstab(blank.to_numpy(), case.y_train[rows], normalize="index")
            if (table.to_numpy().max(axis=1) > 0.95).all():
                note = " Whether the value is missing is enough to tell the classes apart."
        report.add(
            "leaky-feature",
            "critical" if value >= SOLO_CRITICAL else "warning",
            f"'{col}' predicts the target almost by itself",
            f"Cross-validated {metric} using only this column: {value:.3f}. "
            f"Best column below suspicion: {runner_up:.3f}.{note}",
            "A column this strong is often recorded after the outcome, or computed from it, "
            "so it will not exist when the model makes a real prediction.",
            f"Ask when and how '{col}' gets its value. If that is after the prediction moment, remove it and re-measure.",
            {"column": str(col), "score": value, "metric": metric},
        )
    if suspects:
        measure_without(case, report, suspects, rows, n_folds)


def measure_without(case: Case, report: Report, suspects: list, rows, n_folds):
    """What an ordinary model scores with and without the suspect columns."""
    y = case.y_train[rows]
    if case.task != "regression":
        y = np.unique(y, return_inverse=True)[1]
    base = [c for c in case.X_train.columns if c not in (case.time, case.group)]
    clean = [c for c in base if c not in suspects]
    result = {}
    for label, columns in (("with suspects", base), ("without suspects", clean)):
        if columns:
            X = case.X_train[columns].iloc[rows]
            splits = fr.folds(case.task, y, n_folds).split(X, y)
            result[label] = fr.cv_score(case.model(X), case.task, X, y, splits)
    report.summary["reference_model_" + ("r2" if case.task == "regression" else "roc_auc")] = result


def check_overlap(case: Case, report: Report):
    name = "Leakage: training rows that reappear in the test table"
    if case.test is None:
        report.skipped(name, "no test table was given")
        return
    columns = [c for c in case.schema.usable + case.schema.text if c in case.test.columns]
    if not columns:
        report.skipped(name, "no shared feature columns")
        return
    report.ran(name)
    table = fr.tidy(case.train, case.schema, [c for c in columns if c not in case.schema.text])
    other = fr.tidy(case.test, case.schema, list(table.columns))
    for col in (c for c in columns if c in case.schema.text):
        table[col], other[col] = case.train[col].astype(str), case.test[col].astype(str)
    seen = set(pd.util.hash_pandas_object(table, index=False))
    share = float(pd.util.hash_pandas_object(other, index=False).isin(seen).mean())
    if share < 0.01:
        return
    coarse = is_coarse(table)
    severity = "critical" if share >= 0.10 else "warning"
    if coarse:
        severity = "warning" if severity == "critical" else "info"
    report.add(
        "train-test-overlap",
        severity,
        f"{share:.1%} of test rows also appear in the training data",
        f"{round(share * len(other))} of {len(other)} test rows match a training row on every feature."
        + (" All columns are coarse, so some matches may be coincidence." if coarse else ""),
        "The model has already seen these answers, so the test score overstates how it does on new data.",
        "Remove duplicates before splitting, then rebuild the test set and measure again.",
        {"share": share},
    )


def check_split(case: Case, report: Report):
    """Does the way the data was split match how the model will be used?"""
    overlap = None
    if case.test is not None and case.group and case.group in case.test.columns:
        report.ran("Split: groups shared between train and test")
        shared = float(case.test[case.group].isin(set(case.train[case.group].dropna())).mean())
        if shared > 0:
            overlap = report.add(
                "group-overlap",
                "info",
                f"{shared:.1%} of test rows belong to a '{case.group}' that is also in training",
                f"{case.test.loc[case.test[case.group].isin(case.train[case.group]), case.group].nunique()} "
                f"values of '{case.group}' appear in both tables.",
                f"If the model must work for a new '{case.group}', this test cannot show whether it does.",
                f"If new ones matter in production, split so that each '{case.group}' is on one side only.",
                {"share": shared},
            )
    if case.test is not None and case.time and case.time in case.test.columns:
        report.ran("Split: test period comes after the training period")
        train_time, test_time = fr.to_time(case.train[case.time]), fr.to_time(case.test[case.time])
        early = float((test_time < train_time.max()).mean())
        if early > 0.01:
            report.add(
                "time-overlap",
                "critical" if early > 0.5 else "warning",
                f"{early:.1%} of test rows are older than the newest training row",
                f"Training runs to {case.train[case.time].iloc[int(train_time.argmax())]}; "
                f"the test table starts at {case.test[case.time].iloc[int(test_time.argmin())]}.",
                "The model learns from the future and is tested on the past, which it can never do in real use.",
                f"Sort by '{case.time}' and put the most recent stretch in the test set.",
                {"share": early},
            )
    rows, n_folds = scorable(case)
    for column, kind in ((case.group, "group"), (case.time, "time")):
        name = f"Split honesty: random split against a split by {kind}"
        if not column:
            hints = case.schema.repeating_ids if kind == "group" else case.schema.datetime
            hint = f"; this table has a candidate: {', '.join(map(str, hints[:5]))}" if hints else ""
            report.skipped(name, f"no --{kind} column was given{hint}")
            continue
        random, honest = split_scores(case, rows, n_folds, kind)
        if not (np.isfinite(random) and np.isfinite(honest)):
            report.skipped(name, "too few groups or classes for a fair comparison")
            continue
        report.ran(name)
        metric = fr.score_name(case.task)
        report.summary[f"reference_model_by_{kind}"] = {f"{metric}, random split": random, f"{metric}, {kind} split": honest}
        drop = random - honest
        if drop >= SPLIT_WARNING:
            if kind == "group" and overlap:
                overlap.severity = "warning"  # sharing groups only matters if it moves the score
            unseen = f"an unseen '{column}'" if kind == "group" else "a later period"
            report.add(
                f"random-split-hides-{kind}",
                "critical" if drop >= SPLIT_CRITICAL else "warning",
                f"A random split flatters the score compared with testing on {unseen}",
                f"Reference model {metric}: {random:.3f} with a random split, {honest:.3f} when tested on {unseen}.",
                f"Rows sharing a '{column}' resemble each other, so a random split leaks between the two sides."
                if kind == "group"
                else "The pattern shifts over time, and a random split lets the model peek at the later pattern.",
                f"Evaluate with GroupKFold on '{column}'." if kind == "group"
                else f"Evaluate on the most recent stretch by '{column}', or with TimeSeriesSplit.",
                {"random": random, "honest": honest},
            )


def split_scores(case: Case, rows, n_folds, kind) -> tuple[float, float]:
    nothing = (float("nan"), float("nan"))
    if n_folds < 2:
        return nothing
    columns = [c for c in case.X_train.columns if c not in (case.time, case.group)]
    if not columns:
        return nothing
    X, y = case.X_train[columns].iloc[rows], case.y_train[rows]
    if case.task != "regression":
        y = np.unique(y, return_inverse=True)[1]
    make = case.model(X)
    if kind == "group":
        groups = case.train[case.group].iloc[rows].astype(str).to_numpy()
        if len(np.unique(groups)) < n_folds:
            return nothing
        random = fr.cv_score(make, case.task, X, y, fr.folds(case.task, y, n_folds).split(X, y))
        honest = fr.cv_score(make, case.task, X, y, GroupKFold(n_folds).split(X, y, groups))
        return random, honest
    # Both sides train on 80% so that only the choice of rows differs, not the amount.
    order = np.argsort(fr.to_time(case.train[case.time]).iloc[rows].to_numpy(), kind="stable")
    cut = int(len(order) * 0.8)
    honest = fr.cv_score(make, case.task, X, y, [(order[:cut], order[cut:])])
    shuffled = [
        train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed,
                         stratify=None if case.task == "regression" else y)
        for seed in range(3)
    ]
    return fr.cv_score(make, case.task, X, y, shuffled), honest


def psi(expected: pd.Series, actual: pd.Series, categorical: bool) -> float:
    """Population stability index, with missing values as their own bin."""
    if categorical:
        top = expected.value_counts().index[:20]
        a = expected.where(expected.isin(top) | expected.isna(), "\0other").fillna("\0missing")
        b = actual.where(actual.isin(top) | actual.isna(), "\0other").fillna("\0missing")
    else:
        edges = np.unique(np.nanquantile(expected, np.linspace(0, 1, 11)[1:-1])) if expected.notna().any() else []
        a = pd.Series(np.where(expected.isna(), -1, np.searchsorted(edges, expected, side="left")))
        b = pd.Series(np.where(actual.isna(), -1, np.searchsorted(edges, actual, side="left")))
    bins = sorted(set(a) | set(b))
    p = a.value_counts().reindex(bins, fill_value=0).to_numpy() + 0.5
    q = b.value_counts().reindex(bins, fill_value=0).to_numpy() + 0.5
    p, q = p / p.sum(), q / q.sum()
    return float(((q - p) * np.log(q / p)).sum())


def check_drift(case: Case, report: Report):
    name = "Drift: do train and test look like the same population"
    if case.test is None:
        report.skipped(name, "no test table was given")
        return
    columns = [c for c in case.X_train.columns if c in case.X_test.columns and c not in (case.time, case.group)]
    if not columns or min(len(case.X_train), len(case.X_test)) < 50:
        report.skipped(name, "needs shared features and at least 50 rows on each side")
        return
    report.ran(name)
    size = min(len(case.X_train), len(case.X_test), 10_000)
    both = pd.concat(
        [case.X_train[columns].sample(size, random_state=fr.SEED), case.X_test[columns].sample(size, random_state=fr.SEED)],
        ignore_index=True,
    )
    side = np.repeat([0, 1], size)
    splits = fr.folds("binary", side, 3).split(both, side)
    auc = fr.cv_score(lambda: fr.reference_model("binary", both, case.schema), "binary", both, side, splits)
    shifts = {}
    for col in columns:
        value = psi(case.X_train[col], case.X_test[col], col in case.schema.categorical)
        noise = 10 * (1 / len(case.X_train) + 1 / len(case.X_test))  # expected PSI with no drift at all
        if value >= max(PSI_LIMIT, 3 * noise):
            shifts[str(col)] = value
    shifts = dict(sorted(shifts.items(), key=lambda kv: -kv[1])[:10])
    report.summary["train_vs_test_separability"] = auc
    if auc >= DRIFT_WARNING or shifts:
        moved = ", ".join(f"{c} (PSI {v:.2f})" for c, v in shifts.items()) or "no single column stands out"
        report.add(
            "data-drift",
            "critical" if auc >= DRIFT_CRITICAL else "warning",
            "Train and test come from visibly different populations",
            f"A model can tell train rows from test rows with ROC AUC {auc:.3f} (0.5 means identical). Moved most: {moved}.",
            "The model is being asked about cases unlike those it learned from.",
            "Find the cause first: a changed unit or pipeline is a bug to fix, a changed population calls for newer data.",
            {"auc": auc, "psi": shifts},
        )
    unseen = {}
    for col in (c for c in columns if c in case.schema.categorical):
        known = set(case.X_train[col].dropna())
        share = float((case.X_test[col].notna() & ~case.X_test[col].isin(known)).mean())
        if share >= 0.05:
            unseen[str(col)] = share
    if unseen:
        report.add(
            "unseen-categories",
            "warning",
            f"{len(unseen)} column(s) hold categories in test that training never saw",
            ", ".join(f"{c} {v:.0%} of test rows" for c, v in unseen.items()),
            "Encoders either fail on these or silently turn them into zeros.",
            "Check for spelling or casing changes, then decide how the encoder should treat unknown values.",
        )
    if case.y_test is not None and case.task == "binary":
        a, b = float(case.y_train.mean()), float(case.y_test.mean())
        pooled = np.concatenate([case.y_train, case.y_test]).mean()
        error = np.sqrt(pooled * (1 - pooled) * (1 / len(case.y_train) + 1 / len(case.y_test)))
        if error > 0 and abs(a - b) / error > 4 and (abs(a - b) >= 0.05 or max(a, b) / max(min(a, b), 1e-9) >= 1.5):
            report.add(
                "target-shift",
                "warning",
                "The positive class is not equally common in train and test",
                f"{a:.1%} in train against {b:.1%} in test.",
                "Predicted probabilities and any fixed threshold will be off, even if the ranking is fine.",
                "Find out whether one side was resampled. If so, evaluate on the natural rate and recalibrate.",
                {"train_rate": a, "test_rate": b},
            )
