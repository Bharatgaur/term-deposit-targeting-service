from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import load_splits

train, valid, test = load_splits()
X_train, y_train = train.drop(columns="target"), train["target"]
X_valid, y_valid = valid.drop(columns="target"), valid["target"]

cat_cols = X_train.select_dtypes(include="object").columns
num_cols = X_train.select_dtypes(exclude="object").columns

prep = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", StandardScaler(), num_cols),
])
model = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)

scores = model.predict_proba(X_valid)[:, 1]
print("valid ROC-AUC:", round(roc_auc_score(y_valid, scores), 4))

import numpy as np

k = int(len(scores) * 0.2)
top = np.argsort(scores)[::-1][:k]
top_rate = y_valid.iloc[top].mean()
base_rate = y_valid.mean()
print("top 20% yes rate:", round(top_rate, 4))
print("base yes rate:", round(base_rate, 4))
print("lift:", round(top_rate / base_rate, 2))

import mlflow

mlflow.set_experiment("term-deposit")
with mlflow.start_run(run_name="logreg-baseline"):
    mlflow.log_param("model", "logistic_regression")
    mlflow.log_param("features", "all except duration")
    mlflow.log_metric("valid_auc", roc_auc_score(y_valid, scores))
    mlflow.log_metric("valid_lift_top20", top_rate / base_rate)