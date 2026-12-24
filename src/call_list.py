import numpy as np
import pandas as pd

from data import load_splits
from model import build_model, drop_macro

VALUE_PER_YES = 10  # assumption, not from data
COST_PER_CALL = 1  # assumption, not from data

train, valid, test = load_splits()
X_train = drop_macro(train.drop(columns="target"))
X_valid = drop_macro(valid.drop(columns="target"))
model = build_model(X_train)
model.fit(X_train, train["target"])
scores = model.predict_proba(X_valid)[:, 1]

order = np.argsort(scores)[::-1]
y_sorted = valid["target"].values[order]

rows = []
for pct in [10, 20, 30, 40, 50, 60, 80, 100]:
    k = int(len(scores) * pct / 100)
    yes = y_sorted[:k].sum()
    profit = yes * VALUE_PER_YES - k * COST_PER_CALL
    rows.append((pct, k, yes, profit))

print(pd.DataFrame(rows, columns=["pct_called", "calls", "yes", "net_value"]))