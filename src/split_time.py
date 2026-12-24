import pandas as pd

df = pd.read_csv("data/raw/bank-additional-full.csv", sep=";")

train = df.iloc[:27690]
valid = df.iloc[27690:39130]
test = df.iloc[39130:]

for name, part in [("train", train), ("valid", valid), ("test", test)]:
    print(name, part.shape, round((part["y"] == "yes").mean(), 4))