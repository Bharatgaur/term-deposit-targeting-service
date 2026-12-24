import pandas as pd
from sklearn.metrics import roc_auc_score

from data import load_splits
from model import build_model, drop_macro

train, valid, test = load_splits()
Xt = drop_macro(train.drop(columns="target"))
Xv = drop_macro(valid.drop(columns="target"))

m1 = build_model(Xt)
m1.fit(Xt, train["target"])
valid = valid.assign(score=m1.predict_proba(Xv)[:, 1])

Xt2 = Xt.drop(columns="month")
Xv2 = Xv.drop(columns="month")
m2 = build_model(Xt2)
m2.fit(Xt2, train["target"])
valid["score_no_month"] = m2.predict_proba(Xv2)[:, 1]

rows = []
for month, part in valid.groupby("month"):
    if part["target"].nunique() == 2:
        rows.append((
            month,
            len(part),
            roc_auc_score(part["target"], part["score"]),
            roc_auc_score(part["target"], part["score_no_month"]),
        ))

print(pd.DataFrame(rows, columns=["month", "n", "auc_with_month", "auc_no_month"]).round(3))