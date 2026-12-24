import os

import joblib
import pandas as pd

from data import load_splits
from model import build_model, drop_macro

train, valid, test = load_splits()
full = pd.concat([train, valid])
X = drop_macro(full.drop(columns="target"))
y = full["target"]

model = build_model(X)
model.fit(X, y)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/model.joblib")
print("saved", X.shape)
print(list(X.columns))