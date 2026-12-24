import pandas as pd

from data import load_splits
from model import build_model, drop_macro

train, valid, test = load_splits()
X_train = drop_macro(train.drop(columns="target"))
X_valid = drop_macro(valid.drop(columns="target"))
y_train, y_valid = train["target"], valid["target"]

model = build_model(X_train)
model.fit(X_train, y_train)
scores = model.predict_proba(X_valid)[:, 1]

print("average predicted:", round(scores.mean(), 4))
print("actual yes rate:", round(y_valid.mean(), 4))

bins = pd.qcut(scores, 10, labels=False, duplicates="drop")
table = pd.DataFrame({"bin": bins, "score": scores, "actual": y_valid.values})
summary = table.groupby("bin").agg(
    avg_score=("score", "mean"),
    yes_rate=("actual", "mean"),
    n=("actual", "size"),
)
print(summary.round(3))


from sklearn.isotonic import IsotonicRegression

half = len(scores) // 2
iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(scores[:half], y_valid.iloc[:half])
fixed = iso.predict(scores[half:])

print("second half, predicted before fix:", round(scores[half:].mean(), 4))
print("second half, predicted after fix:", round(fixed.mean(), 4))
print("second half, actual yes rate:", round(y_valid.iloc[half:].mean(), 4))