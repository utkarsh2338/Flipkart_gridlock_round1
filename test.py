import pandas as pd

train = pd.read_csv("train_step1_processed.csv")

for n in [3,4,5,6]:

    col = f"gh{n}"

    train[col] = train["geohash"].str[:n]

    vals = (
        train.groupby(col)["demand"]
        .mean()
    )

    print(f"\n{col}")
    print("groups:", len(vals))
    print("std of means:", vals.std())