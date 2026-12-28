"""Loading tables, working out column types, and building reference models."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api import types as pdt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

from .report import UserError

SEED = 0
SNAKE_ID = re.compile(r"(?:^|[_\s-])(?:id|uuid|guid|key)$|^(?:index|idx|Unnamed: 0)$", re.I)
CAMEL_ID = re.compile(r"[a-z](?:ID|Id)$")
DATE_LIKE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")
TRUTHY = {"1", "1.0", "true", "yes", "y", "t", "positive", "pos"}


def load_table(path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise UserError(f"File not found: {path}")
    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            return pd.read_parquet(path)
        if suffix in (".tsv", ".tab"):
            return pd.read_csv(path, sep="\t", low_memory=False)
        if suffix in (".csv", ".txt", ".gz"):
            return pd.read_csv(path, low_memory=False)
    except ImportError as error:
        raise UserError(f"Reading {path.name} needs another package: {error}") from error
    except (ValueError, UnicodeDecodeError) as error:
        raise UserError(f"Could not read {path.name}: {error}") from error
    raise UserError(f"Unsupported file type '{suffix}'. Use CSV, TSV or Parquet.")


def infer_task(target: pd.Series) -> str:
    values = target.dropna()
    n_unique = values.nunique()
    if n_unique < 2:
        raise UserError(f"Target '{target.name}' has {n_unique} distinct value(s); there is nothing to predict.")
    if pdt.is_bool_dtype(values):
        return "binary"
    if pdt.is_numeric_dtype(values):
        whole = np.allclose(values.astype(float) % 1, 0)
        if n_unique > 20 or (not whole and n_unique > 2):
            return "regression"
    elif n_unique > max(50, 0.2 * len(values)):
        raise UserError(
            f"Target '{target.name}' is text with {n_unique} distinct values, so it looks like an ID or free text."
        )
    return "binary" if n_unique == 2 else "multiclass"


def pick_positive(classes, counts, requested=None):
    """Choose the positive class: what was asked for, else yes/1/true, else the rarer one."""
    if requested is not None:
        for c in classes:
            if str(c) == str(requested):
                return c
        raise UserError(f"Positive class '{requested}' is not in the target. Classes: {list(map(str, classes))}")
    for c in classes:
        if str(c).strip().lower() in TRUTHY:
            return c
    return min(classes, key=lambda c: counts[c])


@dataclass
class Schema:
    """What each feature column is, decided on the training table only."""

    numeric: list = field(default_factory=list)
    datetime: list = field(default_factory=list)
    categorical: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    text: list = field(default_factory=list)
    constant: list = field(default_factory=list)
    repeating_ids: list = field(default_factory=list)  # named like an ID, yet shared by several rows

    @property
    def usable(self) -> list:
        return self.numeric + self.datetime + self.categorical


def looks_like_date(series: pd.Series) -> bool:
    sample = series.dropna().astype(str).head(200)
    if len(sample) == 0 or sample.str.contains(DATE_LIKE).mean() < 0.95:
        return False
    return pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() > 0.95


def build_schema(df: pd.DataFrame, features: list) -> Schema:
    schema = Schema()
    for col in features:
        s = df[col]
        filled = s.dropna()
        n, n_unique = len(filled), filled.nunique()
        named_id = bool(SNAKE_ID.search(str(col)) or CAMEL_ID.search(str(col)))
        # A column called customer_id is still an ID when some customers appear more than once.
        mostly_unique = n >= 50 and n_unique / max(n, 1) >= (0.5 if named_id else 0.98)
        if named_id and 20 <= n_unique < n:
            schema.repeating_ids.append(col)
        if s.nunique(dropna=False) <= 1:
            schema.constant.append(col)
        elif pdt.is_datetime64_any_dtype(s):
            schema.datetime.append(col)
        elif pdt.is_numeric_dtype(s):
            whole = mostly_unique and np.allclose(filled.astype(float) % 1, 0)
            if whole and (named_id or filled.is_monotonic_increasing):
                schema.ids.append(col)
            else:
                schema.numeric.append(col)
        elif looks_like_date(s):
            schema.datetime.append(col)
        elif n_unique > 50 and filled.astype(str).str.len().mean() > 40:
            schema.text.append(col)
        elif mostly_unique:
            schema.ids.append(col)
        else:
            schema.categorical.append(col)
    return schema


def to_time(series: pd.Series) -> pd.Series:
    """A sortable float for a time column, whether it holds dates or numbers such as a year."""
    if pdt.is_numeric_dtype(series) and not pdt.is_bool_dtype(series):
        return series.astype(float)
    parsed = pd.to_datetime(series, errors="coerce", format="mixed", utc=True)
    seconds = (parsed - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    return seconds.astype(float)


def tidy(df: pd.DataFrame, schema: Schema, columns=None) -> pd.DataFrame:
    """Numbers as floats, dates as seconds, categories as strings, missing kept as NaN."""
    out = {}
    for col in columns if columns is not None else schema.usable:
        if col in schema.datetime:
            out[col] = to_time(df[col])
        elif col in schema.categorical:
            as_text = df[col].astype(object)
            out[col] = as_text.where(as_text.isna(), as_text.astype(str)).where(as_text.notna(), np.nan)
        else:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame(out, index=df.index)


def reference_model(task: str, X: pd.DataFrame, schema: Schema):
    """A sensible untuned model, used as a yardstick and never as a recommendation."""
    cats = [c for c in X.columns if c in schema.categorical]
    rest = [c for c in X.columns if c not in schema.categorical]
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)
    columns = ColumnTransformer([("cat", encoder, cats), ("num", "passthrough", rest)])
    kind = HistGradientBoostingRegressor if task == "regression" else HistGradientBoostingClassifier
    return make_pipeline(columns, kind(max_iter=100, random_state=SEED, early_stopping=False))


def folds(task: str, y: np.ndarray, n_splits: int = 5):
    if task == "regression":
        return KFold(n_splits, shuffle=True, random_state=SEED)
    return StratifiedKFold(n_splits, shuffle=True, random_state=SEED)


def score_name(task: str) -> str:
    return {"binary": "ROC AUC", "multiclass": "macro ROC AUC (one-vs-rest)", "regression": "R²"}[task]


def fitted_score(model, task: str, X_train, y_train, X_test, y_test) -> float:
    """Fit on one part and score the other. NaN when the held-out part cannot be scored."""
    if task != "regression" and set(np.unique(y_test)) != set(np.unique(y_train)):
        return float("nan")
    model.fit(X_train, y_train)
    if task == "regression":
        return float(r2_score(y_test, model.predict(X_test)))
    proba = model.predict_proba(X_test)
    if proba.shape[1] == 2:  # also a multiclass target whose other classes were too rare to score
        return float(roc_auc_score(y_test, proba[:, 1]))
    return float(roc_auc_score(y_test, proba, multi_class="ovr", average="macro"))


def cv_score(make_model, task: str, X: pd.DataFrame, y: np.ndarray, splits) -> float:
    scores = [
        fitted_score(make_model(), task, X.iloc[a], y[a], X.iloc[b], y[b]) for a, b in splits
    ]
    scores = [s for s in scores if np.isfinite(s)]
    return float(np.mean(scores)) if scores else float("nan")
