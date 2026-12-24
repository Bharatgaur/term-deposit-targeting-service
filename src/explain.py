import numpy as np
import pandas as pd
import shap

from data import load_splits
from model import build_model, drop_macro

train, valid, test = load_splits()
X_train = drop_macro(train.drop(columns="target"))
X_valid = drop_macro(valid.drop(columns="target"))
model = build_model(X_train)
model.fit(X_train, train["target"])

prep = model.named_steps["prep"]
clf = model.named_steps["clf"]
Xv = prep.transform(X_valid)
if hasattr(Xv, "toarray"):
    Xv = Xv.toarray()
names = prep.get_feature_names_out()

shap_values = shap.TreeExplainer(clf).shap_values(Xv)

importance = pd.Series(np.abs(shap_values).mean(axis=0), index=names)
print(importance.sort_values(ascending=False).head(10).round(4))