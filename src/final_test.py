import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from data import load_splits
from model import drop_macro

train, valid, test = load_splits()
model = joblib.load("models/model.joblib")

X = drop_macro(test.drop(columns="target"))
y = test["target"]
scores = model.predict_proba(X)[:, 1]

auc = roc_auc_score(y, scores)
top = np.argsort(scores)[::-1][: int(len(scores) * 0.2)]
lift = y.iloc[top].mean() / y.mean()

rng = np.random.default_rng(0)
aucs = []
for _ in range(1000):
    idx = rng.integers(0, len(y), len(y))
    if y.iloc[idx].nunique() == 2:
        aucs.append(roc_auc_score(y.iloc[idx], scores[idx]))
low, high = np.percentile(aucs, [2.5, 97.5])

print("test rows:", len(y), "yes rate:", round(y.mean(), 4))
print("avg predicted:", round(scores.mean(), 4))
print("AUC:", round(auc, 4), "95% range:", round(low, 4), "to", round(high, 4))
print("lift top 20%:", round(lift, 2))