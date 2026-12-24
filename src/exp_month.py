import numpy as np
from sklearn.metrics import roc_auc_score

from data import load_splits
from model import build_model, drop_macro

train, valid, test = load_splits()
Xt = drop_macro(train.drop(columns="target"))
Xv = drop_macro(valid.drop(columns="target"))
yv = valid["target"]

for label, drop in [("with month", []), ("without month", ["month"])]:
    m = build_model(Xt.drop(columns=drop))
    m.fit(Xt.drop(columns=drop), train["target"])
    s = m.predict_proba(Xv.drop(columns=drop))[:, 1]
    top = np.argsort(s)[::-1][: int(len(s) * 0.2)]
    lift = yv.iloc[top].mean() / yv.mean()
    print(label, "AUC", round(roc_auc_score(yv, s), 4), "lift", round(lift, 2))