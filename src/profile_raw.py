import pandas as pd

df = pd.read_csv("data/raw/bank-additional-full.csv", sep=";")

print(df.shape)
print(df.dtypes)

print(df["y"].value_counts())
print("yes rate:", round((df["y"] == "yes").mean(), 4))

print("unknown per column:")
print((df == "unknown").sum())

runs = (df["month"] != df["month"].shift()).cumsum()
print(df.groupby(runs)["month"].agg(["first", "size"]))