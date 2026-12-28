import json
import textwrap

import pytest

import scan_code


@pytest.fixture
def scan(tmp_path):
    def run(code):
        path = tmp_path / "train.py"
        path.write_text(textwrap.dedent(code))
        return {lead.rule: lead for lead in scan_code.Scanner(scan_code.Source(path)).scan()}

    return run


CLEAN = """
    X = df.drop(columns=["y"])
    y = df["y"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model.fit(X_train, y_train)
    print(accuracy_score(y_test, model.predict(X_test)), f1_score(y_test, model.predict(X_test)))
"""


def test_clean_code_has_no_leads(scan):
    assert scan(CLEAN) == {}


@pytest.mark.parametrize(
    "rule, severity, code",
    [
        ("fit-before-split", "warning", "s = StandardScaler()\nX = s.fit_transform(X)\na, b = train_test_split(X, stratify=y, random_state=0)"),
        ("fit-before-split", "critical", "X = SelectKBest(k=5).fit_transform(X, y)\ncross_val_score(m, X, y)"),
        ("resample-before-split", "critical", "X, y = SMOTE().fit_resample(X, y)\ntrain_test_split(X, y)"),
        ("fill-before-split", "warning", "df['a'] = df['a'].fillna(df['a'].mean())\ntrain_test_split(df)"),
        ("aggregate-before-split", "warning", "df['m'] = df.groupby('c')['y'].transform('mean')\ntrain_test_split(df)"),
        ("fit-on-test", "critical", "X_test = scaler.fit_transform(X_test)"),
        ("tuned-on-test", "warning", "model.fit(X_train, y_train, eval_set=[(X_test, y_test)])"),
        ("target-in-features", "critical", "y = df['churn']\nX = df.drop(columns=['id'])"),
        ("looks-ahead", "warning", "df['next'] = df['price'].shift(-1)"),
        ("random-split-on-dates", "warning", "df['order_date'] = pd.to_datetime(df['order_date'])\ntrain_test_split(df)"),
        ("no-seed", "info", "train_test_split(df, stratify=y)"),
        ("scored-on-train", "critical", "print(accuracy_score(y_train, model.predict(X_train)))"),
        ("accuracy-only", "info", "print(accuracy_score(y_test, p))"),
    ],
)
def test_each_rule(scan, rule, severity, code):
    leads = scan(code)
    assert rule in leads and leads[rule].severity == severity


def test_function_scope_is_separate(scan):
    assert "fit-before-split" not in scan(
        """
        def predict(X):
            return StandardScaler().fit_transform(X)

        def train(df):
            return train_test_split(df, stratify=df.y, random_state=0)
        """
    )


def test_notebook_points_at_the_cell(tmp_path, capsys):
    cells = [
        {"cell_type": "markdown", "source": ["# Title"]},
        {"cell_type": "code", "source": ["%matplotlib inline\n", "!pip install x\n", "df = 1"]},
        {"cell_type": "code", "source": "X, y = SMOTE().fit_resample(X, y)\ntrain_test_split(X, y)"},
    ]
    (tmp_path / "n.ipynb").write_text(json.dumps({"cells": cells}))
    (tmp_path / "broken.py").write_text("def (")
    assert scan_code.main([str(tmp_path), "--json", str(tmp_path / "o.json")]) == 0
    out = capsys.readouterr().out
    assert "n.ipynb cell 3 line 1" in out and "[NOT SCANNED]" in out
    assert json.loads((tmp_path / "o.json").read_text())["files"] == 2
