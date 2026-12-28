"""The same model after treatment: honest data, honest split, honest metrics."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv(Path(__file__).with_name("churn.csv")).drop_duplicates()
y = (df["churned"] == "yes").astype(int)
# closing_bill is written after a customer leaves, so it cannot be known in advance.
X = df.drop(columns=["customer_id", "churned", "closing_bill"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)


def build(estimator):
    categories = ["contract", "region"]
    return make_pipeline(
        make_column_transformer((OneHotEncoder(handle_unknown="ignore"), categories), remainder=StandardScaler()),
        estimator,
    )


candidates = {
    "original forest": build(RandomForestClassifier(random_state=0)),
    "regularised forest": build(RandomForestClassifier(300, min_samples_leaf=20, random_state=0)),
    "logistic regression": build(LogisticRegression(max_iter=1000)),
}
# Choose the model and the threshold on training data only. The test set is used once, at the end.
scores = {name: cross_val_score(m, X_train, y_train, scoring="roc_auc").mean() for name, m in candidates.items()}
for name, score in scores.items():
    print(f"CV ROC AUC, {name}: {score:.3f}")
best = max(scores, key=scores.get)
model = candidates[best]

held_out = cross_val_predict(model, X_train, y_train, method="predict_proba")[:, 1]
cuts = np.linspace(0.05, 0.60, 56)
threshold = max(cuts, key=lambda cut: f1_score(y_train, held_out >= cut))

model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
print(f"\nChosen: {best}, threshold {threshold:.2f}")
print(f"Test ROC AUC {roc_auc_score(y_test, proba):.3f}, PR AUC {average_precision_score(y_test, proba):.3f}")
for label, cut in (("0.50", 0.5), (f"{threshold:.2f}", threshold)):
    pred = proba >= cut
    print(
        f"At {label}: accuracy {accuracy_score(y_test, pred):.3f}, recall {recall_score(y_test, pred):.3f}, "
        f"precision {precision_score(y_test, pred, zero_division=0):.3f}, F1 {f1_score(y_test, pred):.3f}"
    )
