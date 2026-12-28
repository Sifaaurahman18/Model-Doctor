#!/usr/bin/env python3
"""Run a diagnostic checkup on a dataset and, optionally, a trained model.

Data only:     checkup.py --train train.csv --target churn
With test:     checkup.py --train train.csv --test test.csv --target churn
With a model:  ... --model model.joblib --trust-model
Predictions:   ... --pred-col predicted --score-col probability
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import sklearn  # noqa: F401
except ImportError as error:
    sys.exit(f"error: {error.name} is not installed here. Needed: pip install 'scikit-learn>=1.4' 'pandas>=2.0'")

from doctor import data_checks as dc
from doctor import frame as fr
from doctor import model_checks as mc
from doctor.report import Report, UserError


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True, help="training table (CSV, TSV or Parquet)")
    p.add_argument("--target", required=True, help="name of the column to predict")
    p.add_argument("--test", help="held-out table with the same columns")
    p.add_argument("--task", choices=["binary", "multiclass", "regression"], help="override the detected task")
    p.add_argument("--positive", help="positive class of a two-class target")
    p.add_argument("--time", help="column that says when each row happened")
    p.add_argument("--group", help="column naming the entity that repeats, such as a customer or patient")
    p.add_argument("--ignore", nargs="*", default=[], metavar="COL", help="columns that are not features")
    p.add_argument("--model", help="trained scikit-learn compatible model saved with joblib or pickle")
    p.add_argument("--trust-model", action="store_true",
                   help="confirm the model file is from a source you trust; loading it can run code")
    p.add_argument("--pred-col", help="column holding predictions, present in both tables")
    p.add_argument("--score-col", help="column holding the positive class probability, present in both tables")
    p.add_argument("--max-rows", type=int, default=50_000, help="sample larger tables down to this (default 50000)")
    p.add_argument("--report", help="write the Markdown report here")
    p.add_argument("--json", help="write the machine-readable report here")
    return p.parse_args(argv)


def validate(args, train, test):
    extra = [args.pred_col, args.score_col]
    for label, table in (("training", train), ("test", test)):
        if table is None:
            continue
        needed = [args.target, args.time, args.group, *args.ignore, *extra]
        absent = [c for c in needed if c and c not in table.columns]
        if absent:
            raise UserError(f"Not in the {label} table: {absent}. Columns are: {list(table.columns)}")
        if args.time and fr.to_time(table[args.time]).notna().mean() < 0.5:
            raise UserError(f"Most values of '{args.time}' in the {label} table cannot be read as a date or number.")
    if args.model and any(extra):
        raise UserError("Pass either --model or prediction columns, not both.")
    if (args.model or any(extra)) and test is None:
        raise UserError("Checking a model needs --test, a table it was not trained on.")
    if args.model and not args.trust_model:
        raise UserError(
            "Loading a model file can run arbitrary code. If you know where this file came from, add --trust-model. "
            "Otherwise pass its predictions with --pred-col / --score-col."
        )


def prepare(args, report: Report) -> dc.Case:
    train = fr.load_table(args.train)
    test = fr.load_table(args.test) if args.test else None
    validate(args, train, test)

    tables = []
    for label, table in (("train", train), ("test", test)):
        if table is None:
            tables.append(None)
            continue
        size = len(table)
        table = table[table[args.target].notna()]
        if len(table) < size:
            report.add(
                "missing-target", "warning" if (size - len(table)) / size > 0.05 else "info",
                f"{size - len(table)} {label} rows have no target",
                f"{(size - len(table)) / size:.1%} of the {label} table. They were left out of every check.",
                "If the target is missing for a reason, the rows that remain are not a fair sample.",
                "Find out why it is missing before dropping these rows.",
            )
        if len(table) > args.max_rows:
            table = table.sample(args.max_rows, random_state=fr.SEED).sort_index()
        report.summary[f"{label}_rows"] = f"{len(table)} (sampled from {size})" if len(table) == args.max_rows < size else size
        tables.append(table.reset_index(drop=True))
    train, test = tables
    if len(train) < 30 or (test is not None and len(test) == 0):
        raise UserError("Too few rows with a target: the checks need at least 30 for training and some for testing.")

    task = args.task or fr.infer_task(train[args.target])
    classes = None
    if task == "regression":
        try:
            y_train = train[args.target].to_numpy(dtype=float)
            y_test = None if test is None else test[args.target].to_numpy(dtype=float)
        except ValueError as error:
            raise UserError(f"Target '{args.target}' is not numeric, so it cannot be a regression target.") from error
    else:
        counts = train[args.target].value_counts()
        classes = sorted(counts.index, key=str)
        if task == "binary":
            if len(classes) != 2:
                raise UserError(f"A binary target needs 2 classes, but this one has {len(classes)}.")
            positive = fr.pick_positive(classes, counts, args.positive)
            classes = [c for c in classes if c != positive] + [positive]
        codes = {mc.label_key(c): i for i, c in enumerate(classes)}
        y_train = np.array([codes[mc.label_key(v)] for v in train[args.target]])
        y_test = None
        if test is not None:
            unknown = {mc.label_key(v) for v in test[args.target].unique()} - set(codes)
            if unknown:
                raise UserError(f"The test table has target classes that training never saw: {sorted(unknown)}")
            y_test = np.array([codes[mc.label_key(v)] for v in test[args.target]])

    set_aside = {args.target, args.pred_col, args.score_col, *args.ignore}
    features = [c for c in train.columns if c not in set_aside]
    # Predictions and ignored columns must not reach the checks, or they would look like leakage.
    train_view = train[[*features, args.target]]
    test_view = None if test is None else test[[c for c in [*features, args.target] if c in test.columns]]
    schema = fr.build_schema(train, features)
    if test is not None:
        absent = [c for c in features if c not in test.columns]
        if absent:
            report.add(
                "missing-test-columns", "critical", f"{len(absent)} feature column(s) are missing from the test table",
                ", ".join(map(str, absent[:10])),
                "A model trained on them cannot be scored fairly, and production may lack them too.",
                "Find out why the tables differ. A column that exists only in training is often recorded after the outcome.",
            )
    shared = [c for c in schema.usable if test is None or c in test.columns]
    report.summary = {
        "target": args.target,
        "task": task + (f" (positive class: {classes[1]})" if task == "binary" else ""),
        **report.summary,
        "features_checked": len(schema.usable),
        "treated_as_id": schema.ids,
        "treated_as_free_text": schema.text,
    }
    return dc.Case(
        task=task, target=args.target, train=train_view, y_train=y_train, schema=schema,
        X_train=fr.tidy(train, schema), test=test_view, y_test=y_test,
        X_test=None if test is None else fr.tidy(test, schema, shared),
        classes=classes, time=args.time, group=args.group, full_train=train, full_test=test,
    )


def run(args) -> Report:
    report = Report()
    case = prepare(args, report)
    dc.check_quality(case, report)
    dc.check_balance(case, report)
    dc.check_leaky_features(case, report)
    dc.check_overlap(case, report)
    dc.check_split(case, report)
    dc.check_drift(case, report)
    if args.model:
        model = mc.load_model(args.model)
        ignore = {args.target, *args.ignore}
        mc.check_model(
            case, mc.predict(model, case, case.full_train, ignore), mc.predict(model, case, case.full_test, ignore), report
        )
    elif args.pred_col or args.score_col:
        mc.check_model(
            case, mc.from_columns(case.full_train, case, args.pred_col, args.score_col),
            mc.from_columns(case.full_test, case, args.pred_col, args.score_col), report,
        )
    else:
        report.skipped("Model checks: fit, metric, threshold, calibration, slices", "no model or predictions were given")
    return report


def main(argv=None) -> int:
    args = parse_args(argv)
    warnings.filterwarnings("ignore")
    try:
        report = run(args)
    except UserError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    text = report.to_markdown()
    for path, content in ((args.report, text), (args.json, report.to_json() + "\n")):
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(content, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
