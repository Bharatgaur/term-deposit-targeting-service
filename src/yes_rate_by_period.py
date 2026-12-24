import pandas as pd

df = pd.read_csv("data/raw/bank-additional-full.csv", sep=";")
df["target"] = (df["y"] == "yes").astype(int)

df["period"] = pd.cut(
    df.index,
    bins=[-1, 27689, 39129, len(df)],
    labels=["2008", "2009", "2010"],
)

print(df.groupby("period", observed=True)["target"].agg(["size", "mean"]))
print(df.groupby("period", observed=True)[["euribor3m", "nr.employed"]].mean())