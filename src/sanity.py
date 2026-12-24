import numpy as np
import shap

from data import load_splits
from model import build_model, drop_macro

train, valid, test = load_splits()

for name, part in [("train 2008", train), ("valid 2009", valid)]:
    print(name)
    print(part.groupby("month")["target"].agg(["size", "mean"]).round(3))

X_train = drop_macro(train.drop(columns="target"))
X_valid = drop_macro(valid.drop(columns="target"))
model = build_model(X_train)
model.fit(X_train, train["target"])

prep = model.named_steps["prep"]
clf = model.named_steps["clf"]
Xv = prep.transform(X_valid)
if hasattr(Xv, "toarray"):
    Xv = Xv.toarray()

explainer = shap.TreeExplainer(clf)
sv = explainer.shap_values(Xv)
p = clf.predict_proba(Xv)[:, 1]
logit = np.log(p / (1 - p))
rebuilt = sv.sum(axis=1) + explainer.expected_value
print("max gap between model and SHAP:", float(np.abs(rebuilt - logit).max()))