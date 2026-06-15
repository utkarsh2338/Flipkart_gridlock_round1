import pandas as pd

# ==================================
# LOAD DATA
# ==================================
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

best_model = pd.read_csv(
    "submissions/submission_step12_regions.csv"
)

print("Data loaded")

# ==================================
# MEMORY TABLE
# ==================================
pair_mean = (
    train.groupby(
        ["geohash", "timestamp"]
    )["demand"]
    .mean()
    .reset_index()
)

print("Memory table created")

# ==================================
# MATCH TEST ROWS
# ==================================
test_memory = test.merge(
    pair_mean,
    on=["geohash", "timestamp"],
    how="left"
)

coverage = (
    test_memory["demand"]
    .notna()
    .mean()
)

print("Coverage:", coverage)

# ==================================
# CREATE SUBMISSIONS
# ==================================
configs = {
    "memory100": 1.0,
    "memory90": 0.9,
    "memory80": 0.8,
    "memory70": 0.7,
}

for name, memory_weight in configs.items():

    model_weight = 1 - memory_weight

    preds = best_model["demand"].copy()

    mask = test_memory["demand"].notna()

    preds.loc[mask] = (
        memory_weight
        * test_memory.loc[mask, "demand"]
        +
        model_weight
        * best_model.loc[mask, "demand"]
    )

    submission = pd.DataFrame({
        "Index": test["Index"],
        "demand": preds
    })

    save_path = (
        f"submissions/{name}.csv"
    )

    submission.to_csv(
        save_path,
        index=False
    )

    print("Saved:", save_path)

print("\nDONE")