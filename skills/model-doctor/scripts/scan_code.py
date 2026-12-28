#!/usr/bin/env python3
"""Scan training code for common modelling mistakes, without running it.

Usage: scan_code.py train.py notebook.ipynb src/ [--json out.json]

Reads Python files and Jupyter notebooks. Needs only the standard library.
Every hit is a lead to read in context, not a verdict.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

LEARNS_FROM_DATA = {
    "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "QuantileTransformer", "PowerTransformer",
    "KBinsDiscretizer", "SimpleImputer", "KNNImputer", "IterativeImputer", "PCA", "TruncatedSVD", "NMF",
    "SelectKBest", "SelectPercentile", "SelectFromModel", "RFE", "RFECV", "VarianceThreshold", "TargetEncoder",
    "LeaveOneOutEncoder", "CatBoostEncoder", "WOEEncoder", "JamesSteinEncoder", "TfidfVectorizer", "CountVectorizer",
}
USES_TARGET = {
    "SelectKBest", "SelectPercentile", "SelectFromModel", "RFE", "RFECV", "TargetEncoder", "LeaveOneOutEncoder",
    "CatBoostEncoder", "WOEEncoder", "JamesSteinEncoder",
}
SPLITTERS = {"train_test_split", "cross_val_score", "cross_validate", "cross_val_predict"}
OTHER_METRICS = {
    "f1_score", "precision_score", "recall_score", "roc_auc_score", "average_precision_score", "matthews_corrcoef",
    "balanced_accuracy_score", "classification_report", "confusion_matrix", "log_loss", "brier_score_loss",
    "fbeta_score", "precision_recall_curve", "cohen_kappa_score", "precision_recall_fscore_support",
}
REGRESSION_METRICS = {"r2_score", "mean_squared_error", "root_mean_squared_error", "mean_absolute_error",
                      "mean_absolute_percentage_error", "median_absolute_error"}
HELD_OUT = re.compile(r"(?:^|_)(?:test|holdout|hold_out)(?:_|$)|[a-z]Test$", re.I)
TRAINING = re.compile(r"(?:^|_)(?:train|training|tr|fit)(?:_|$)|[a-z]Train$", re.I)
SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".ipynb_checkpoints", "site-packages"}
ORDER = {"critical": 0, "warning": 1, "info": 2}


@dataclass
class Lead:
    rule: str
    severity: str
    where: str
    code: str
    message: str
    fix: str


class Source:
    """Python text plus a way to point back at the original line or notebook cell."""

    def __init__(self, path: Path):
        self.path = path
        if path.suffix == ".ipynb":
            self.lines, self.origin = self._read_notebook(path)
        else:
            self.lines = path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff").splitlines()
            self.origin = [f"{path}:{i}" for i in range(1, len(self.lines) + 1)]

    @staticmethod
    def _read_notebook(path):
        lines, origin = [], []
        cells = json.loads(path.read_text(encoding="utf-8")).get("cells", [])
        for number, cell in enumerate(cells, 1):
            if cell.get("cell_type") != "code":
                continue
            source = cell.get("source", "")
            text = source if isinstance(source, str) else "".join(source)
            if text.lstrip().startswith("%%") and not text.lstrip().startswith(("%%time", "%%capture")):
                continue
            for i, line in enumerate(text.splitlines(), 1):
                bare = line.lstrip()
                if bare.startswith(("%", "!", "?")) or bare.rstrip().endswith("?"):
                    line = line[: len(line) - len(bare)] + "pass"
                lines.append(line)
                origin.append(f"{path} cell {number} line {i}")
        return lines, origin

    def where(self, node) -> str:
        return self.origin[node.lineno - 1]

    def text(self, node) -> str:
        return self.lines[node.lineno - 1].strip()[:160]


def call_name(node) -> str:
    """'fit' for model.fit(...), 'PCA' for PCA(...)."""
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def names_in(node) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def strings_in(node) -> set:
    return {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def keyword(call, name):
    return next((k.value for k in call.keywords if k.arg == name), None)


def is_const(node, value) -> bool:
    return isinstance(node, ast.Constant) and node.value is value


def scopes(tree):
    """The module body and every function, each with the nodes that belong to it alone."""
    functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for scope in [tree, *functions]:
        nodes, stack = [], list(ast.iter_child_nodes(scope))
        while stack:
            node = stack.pop()
            nodes.append(node)
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stack.extend(ast.iter_child_nodes(node))
        yield sorted((n for n in nodes if hasattr(n, "lineno")), key=lambda n: (n.lineno, n.col_offset))


class Scanner:
    def __init__(self, source: Source):
        self.source, self.leads = source, []

    def add(self, rule, severity, node, message, fix):
        lead = Lead(rule, severity, self.source.where(node), self.source.text(node), message, fix)
        if lead not in self.leads:
            self.leads.append(lead)

    def scan(self) -> list:
        tree = ast.parse("\n".join(self.source.lines) + "\n")
        for nodes in scopes(tree):
            calls = [n for n in nodes if isinstance(n, ast.Call)]
            assigns = [n for n in nodes if isinstance(n, ast.Assign)]
            self.fitted_before_split(calls, assigns)
            self.fitted_on_test(calls)
            self.target_among_features(assigns)
            self.future_values(calls)
        every_call = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        self.split_settings(tree, every_call)
        self.evaluation(every_call)
        return sorted(self.leads, key=lambda lead: ORDER[lead.severity])

    def fitted_before_split(self, calls, assigns):
        splits = [c.lineno for c in calls if call_name(c) in SPLITTERS]
        if not splits:
            return
        last_split = max(splits)
        made_by = {}
        for a in assigns:
            if isinstance(a.value, ast.Call) and isinstance(a.targets[0], ast.Name):
                made_by[a.targets[0].id] = call_name(a.value)
        for c in calls:
            if c.lineno >= last_split or not isinstance(c.func, ast.Attribute):
                continue
            if c.args and any(TRAINING.search(n) for n in names_in(c.args[0])):
                continue
            method, owner = c.func.attr, c.func.value
            kind = call_name(owner) if isinstance(owner, ast.Call) else made_by.get(getattr(owner, "id", ""), "")
            if method in ("fit_resample", "fit_sample"):
                self.add("resample-before-split", "critical", c,
                         "Rows are resampled before the split, so copies or blends of test rows end up in training.",
                         "Split first, then resample the training part only (imblearn's Pipeline does this inside CV).")
            elif method in ("fit", "fit_transform") and kind in LEARNS_FROM_DATA:
                strong = kind in USES_TARGET
                self.add("fit-before-split", "critical" if strong else "warning", c,
                         f"{kind} learns from all rows before the split"
                         + (", and it looks at the target, so test answers leak into the features." if strong
                            else ", so test rows influence the training features."),
                         "Put it in a Pipeline and fit that on the training part only.")
            elif method == "fillna" and any(
                call_name(n) in ("mean", "median", "mode") for a in c.args for n in ast.walk(a) if isinstance(n, ast.Call)
            ):
                self.add("fill-before-split", "warning", c, "Missing values are filled with a statistic of all rows, before the split.",
                         "Use SimpleImputer inside a Pipeline.")
            elif method == "transform" and strings_in(c) & {"mean", "median", "std", "sum"} and any(
                call_name(n) == "groupby" for n in ast.walk(owner) if isinstance(n, ast.Call)
            ):
                self.add("aggregate-before-split", "warning", c,
                         "A group statistic over all rows is computed before the split. If the column is the target, this is direct leakage.",
                         "Compute it on training rows and map it onto the test rows, or use TargetEncoder in a Pipeline.")

    def fitted_on_test(self, calls):
        for c in calls:
            method = call_name(c)
            if method in ("fit", "fit_transform", "partial_fit", "fit_resample") and c.args and isinstance(c.func, ast.Attribute):
                if any(HELD_OUT.search(n) and not TRAINING.search(n) for n in names_in(c.args[0])):
                    self.add("fit-on-test", "critical", c, "Something is fitted on the test data.",
                             "Fit on training data and only call transform or predict on the test data.")
            if method in ("fit", "train"):
                watched = keyword(c, "eval_set") or keyword(c, "validation_data") or keyword(c, "evals") or keyword(c, "valid_sets")
                if watched is not None and any(HELD_OUT.search(n) for n in names_in(watched)):
                    self.add("tuned-on-test", "warning", c,
                             "The test set steers training. If early stopping or model choice uses it, its score is no longer independent.",
                             "Carve a validation set out of the training data and keep the test set for one final look.")

    def target_among_features(self, assigns):
        target, frame = None, None
        for a in assigns:
            name = getattr(a.targets[0], "id", "")
            value = a.value
            if name.lower() in ("y", "target", "labels", "label") and isinstance(value, ast.Subscript):
                if isinstance(value.slice, ast.Constant) and isinstance(value.value, ast.Name):
                    target, frame = value.slice.value, value.value.id
        if target is None:
            return
        for a in assigns:
            name, value = getattr(a.targets[0], "id", ""), a.value
            if name not in ("X", "x", "features"):
                continue
            whole = isinstance(value, ast.Name) and value.id == frame
            dropped = False
            if isinstance(value, ast.Call) and call_name(value) == "drop" and getattr(value.func, "value", None) is not None:
                literal = [value.args[0]] if value.args else [k.value for k in value.keywords if k.arg == "columns"]
                known = literal and not any(isinstance(n, ast.Name) for n in ast.walk(literal[0]))
                dropped = bool(known and getattr(value.func.value, "id", "") == frame and target not in strings_in(literal[0]))
            if whole or dropped:
                self.add("target-in-features", "critical", a, f"The target '{target}' appears to stay in the feature table.",
                         f"Drop '{target}' from X.")

    def future_values(self, calls):
        for c in calls:
            method = call_name(c)
            if method == "shift" and isinstance(c.func, ast.Attribute):
                step = c.args[0] if c.args else keyword(c, "periods")
                if isinstance(step, ast.UnaryOp) and isinstance(step.op, ast.USub):
                    self.add("looks-ahead", "warning", c, "A negative shift pulls a later value into this row.",
                             "Fine for building the target. As a feature it leaks the future.")
            elif method == "rolling" and is_const(keyword(c, "center"), True):
                self.add("looks-ahead", "warning", c, "A centred window averages over later rows.",
                         "Use a trailing window, shifted by one step.")
            elif method in ("bfill", "backfill"):
                self.add("looks-ahead", "info", c, "Back-filling copies later values into earlier rows.",
                         "For data ordered in time, use ffill or an imputer fitted on the training part.")

    def split_settings(self, tree, calls):
        strings = " ".join(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str))
        dated = any(call_name(c) == "to_datetime" or keyword(c, "parse_dates") is not None for c in calls) or bool(
            re.search(r"\b(?:date|timestamp|datetime)\b|_date\b|_at\b", strings)
        )
        regression = any(call_name(c) in REGRESSION_METRICS or call_name(c).endswith("Regressor") for c in calls)
        for c in calls:
            if call_name(c) != "train_test_split":
                continue
            ordered = is_const(keyword(c, "shuffle"), False)
            if dated and not ordered:
                self.add("random-split-on-dates", "warning", c, "The data has dates but is split at random.",
                         "If the model predicts the future, test on the most recent period.")
            if not regression and not ordered and keyword(c, "stratify") is None:
                self.add("no-stratify", "info", c, "The split is not stratified.",
                         "For classification, pass stratify=y so that both sides keep the class mix.")
            if not ordered and keyword(c, "random_state") is None:
                self.add("no-seed", "info", c, "The split has no random_state, so scores change on every run.",
                         "Set random_state.")

    def evaluation(self, calls):
        metrics = OTHER_METRICS | REGRESSION_METRICS | {"accuracy_score"}
        scored = [c for c in calls if call_name(c) in metrics or (call_name(c) == "score" and len(c.args) == 2)]
        on_train = [c for c in scored if c.args and any(TRAINING.search(n) for n in names_in(c.args[0]))]
        validated = any(call_name(c) in SPLITTERS - {"train_test_split"} or call_name(c).endswith("SearchCV") for c in calls)
        if on_train and len(on_train) == len(scored) and not validated:
            self.add("scored-on-train", "critical", on_train[0], "Every score in this file is computed on training data.",
                     "Score on rows the model has not seen.")
        accuracy = [c for c in scored if call_name(c) == "accuracy_score"]
        if accuracy and not any(call_name(c) in OTHER_METRICS for c in calls):
            self.add("accuracy-only", "info", accuracy[0], "Accuracy is the only classification metric used.",
                     "Add recall, precision and PR AUC, above all when one class is rare.")


def collect(paths) -> list:
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files += [
                f for f in sorted(path.rglob("*"))
                if f.suffix in (".py", ".ipynb") and not SKIP_DIRS & set(f.relative_to(path).parts)
            ]
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    return files


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Python files, notebooks or folders")
    parser.add_argument("--json", help="write the leads here as JSON")
    args = parser.parse_args(argv)
    try:
        files = collect(args.paths)
    except FileNotFoundError as error:
        print(f"error: not found: {error}", file=sys.stderr)
        return 2
    leads, unreadable = [], []
    for path in files:
        try:
            leads += Scanner(Source(path)).scan()
        except (SyntaxError, ValueError) as error:
            unreadable.append(f"{path}: {error}")
    leads.sort(key=lambda lead: ORDER[lead.severity])

    print(f"# Code scan: {len(files)} file(s), {len(leads)} lead(s)\n")
    for lead in leads:
        print(f"[{lead.severity.upper()}] {lead.rule} at {lead.where}\n    {lead.code}\n    {lead.message}\n    Fix: {lead.fix}\n")
    if not leads and files:
        print("No known pattern matched. Read the code as well; this scan only knows common mistakes.\n")
    for problem in unreadable:
        print(f"[NOT SCANNED] {problem}")
    if args.json:
        payload = {"files": len(files), "leads": [asdict(lead) for lead in leads], "not_scanned": unreadable}
        Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
