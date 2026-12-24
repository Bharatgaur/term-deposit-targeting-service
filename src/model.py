from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]


def drop_macro(X):
    return X.drop(columns=MACRO)


def build_model(X):
    cat_cols = X.select_dtypes(include="object").columns
    prep = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
        remainder="passthrough",
    )
    clf = XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, eval_metric="auc")
    return Pipeline([("prep", prep), ("clf", clf)])


if __name__ == "__main__":
    from data import load_splits

    train, valid, test = load_splits()
    X = drop_macro(train.drop(columns="target"))
    model = build_model(X)
    model.fit(X, train["target"])
    print(X.shape)