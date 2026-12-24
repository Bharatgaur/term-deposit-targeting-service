import pandas as pd

RAW = "data/raw/bank-additional-full.csv"
TRAIN_END = 27690
VALID_END = 39130


def load_splits():
    df = pd.read_csv(RAW, sep=";")
    df["target"] = (df["y"] == "yes").astype(int)
    df = df.drop(columns=["y", "duration"])
    train = df.iloc[:TRAIN_END]
    valid = df.iloc[TRAIN_END:VALID_END]
    test = df.iloc[VALID_END:]
    return train, valid, test


if __name__ == "__main__":
    tr, va, te = load_splits()
    print(tr.shape, va.shape, te.shape)
    print("duration" in tr.columns)