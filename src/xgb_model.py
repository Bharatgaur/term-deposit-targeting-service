import mlflow
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from data import load_splits

train, valid, test = load_splits()
X_train, y_train = train.drop(columns="target"), train["target"]
X_valid, y_valid = valid.drop(columns="target"), valid["target"]

MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
X_train = X_train.drop(columns=MACRO)
X_valid = X_valid.drop(columns=MACRO)

cat_cols = X_train.select_dtypes(include="object").columns
prep = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
    remainder="passthrough",
)
model = Pipeline([("prep", prep), ("clf", XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, eval_metric="auc"))])
                                   
model.fit(X_train, y_train)

scores = model.predict_proba(X_valid)[:, 1]
auc = roc_auc_score(y_valid, scores)
top = np.argsort(scores)[::-1][: int(len(scores) * 0.2)]
lift = y_valid.iloc[top].mean() / y_valid.mean()
print("valid ROC-AUC:", round(auc, 4))
print("lift top 20%:", round(lift, 2))

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("term-deposit")
with mlflow.start_run(run_name="xgb-shallow-no-macro"):
    mlflow.log_param("model", "xgboost")
    mlflow.log_param("features", "all except duration and macro columns")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 2)
    mlflow.log_metric("valid_auc", auc)
    mlflow.log_metric("valid_lift_top20", lift)