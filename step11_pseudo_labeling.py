# =========================================================
# STEP 11 — ELITE PSEUDO LABELING
# =========================================================

# =========================
# IMPORTS
# =========================
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold

from catboost import CatBoostRegressor

# =========================================================
# LOAD DATA
# =========================================================
train = pd.read_csv("train_step1_processed.csv")
test = pd.read_csv("test_step1_processed.csv")

best_submission = pd.read_csv(
    "submissions/submission_step9_elite_oof.csv"
)

print("=" * 60)
print("DATA LOADED")
print("=" * 60)

# =========================================================
# BASIC CLEANING
# =========================================================
train["Temperature"] = (
    train["Temperature"]
    .fillna(train["Temperature"].median())
)

test["Temperature"] = (
    test["Temperature"]
    .fillna(train["Temperature"].median())
)

train["Weather"] = (
    train["Weather"]
    .fillna("Sunny")
)

test["Weather"] = (
    test["Weather"]
    .fillna("Sunny")
)

train["RoadType"] = (
    train["RoadType"]
    .fillna("Residential")
)

test["RoadType"] = (
    test["RoadType"]
    .fillna("Residential")
)

# =========================================================
# CYCLICAL FEATURES
# =========================================================
for df in [train, test]:

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    df["slot_sin"] = np.sin(
        2 * np.pi * df["time_slot"] / 96
    )

    df["slot_cos"] = np.cos(
        2 * np.pi * df["time_slot"] / 96
    )

# =========================================================
# INTERACTION FEATURES
# =========================================================
for df in [train, test]:

    df["road_lane"] = (
        df["RoadType"].astype(str)
        + "_"
        + df["NumberofLanes"].astype(str)
    )

    df["vehicle_road"] = (
        df["LargeVehicles"].astype(str)
        + "_"
        + df["RoadType"].astype(str)
    )

# =========================================================
# OOF TARGET ENCODING
# =========================================================
def create_oof_target_encoding(
    train_df,
    test_df,
    col,
    target,
    n_splits=5
):

    train_encoded = np.zeros(len(train_df))
    test_encoded = np.zeros(len(test_df))

    kf = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    global_mean = train_df[target].mean()

    for train_idx, valid_idx in kf.split(train_df):

        X_train = train_df.iloc[train_idx]
        X_valid = train_df.iloc[valid_idx]

        means = (
            X_train.groupby(col)[target]
            .mean()
        )

        train_encoded[valid_idx] = (
            X_valid[col]
            .map(means)
            .fillna(global_mean)
        )

    full_means = (
        train_df.groupby(col)[target]
        .mean()
    )

    test_encoded = (
        test_df[col]
        .map(full_means)
        .fillna(global_mean)
    )

    return train_encoded, test_encoded

print("\nCreating OOF target encodings...")

te_cols = [
    "geohash",
    "gh5",
    "gh6",
    "road_lane"
]

for col in te_cols:

    train_te, test_te = create_oof_target_encoding(
        train,
        test,
        col,
        "demand"
    )

    train[f"{col}_te"] = train_te
    test[f"{col}_te"] = test_te

# =========================================================
# GEO-HOUR FEATURE
# =========================================================
geo_hour = (
    train.groupby(
        ["geohash", "hour"]
    )["demand"]
    .mean()
    .reset_index()
)

geo_hour.columns = [
    "geohash",
    "hour",
    "geo_hour_mean"
]

train = train.merge(
    geo_hour,
    on=["geohash", "hour"],
    how="left"
)

test = test.merge(
    geo_hour,
    on=["geohash", "hour"],
    how="left"
)

global_mean = train["demand"].mean()

train["geo_hour_mean"] = (
    train["geo_hour_mean"]
    .fillna(global_mean)
)

test["geo_hour_mean"] = (
    test["geo_hour_mean"]
    .fillna(global_mean)
)

# =========================================================
# LABEL ENCODING
# =========================================================
categorical_cols = [
    "geohash",
    "RoadType",
    "LargeVehicles",
    "Landmarks",
    "Weather",
    "gh5",
    "gh6",
    "road_lane",
    "vehicle_road"
]

for col in categorical_cols:

    le = LabelEncoder()

    combined = pd.concat([
        train[col],
        test[col]
    ]).astype(str)

    le.fit(combined)

    train[col] = le.transform(
        train[col].astype(str)
    )

    test[col] = le.transform(
        test[col].astype(str)
    )

# =========================================================
# FEATURES
# =========================================================
TARGET = "demand"

drop_cols = [
    "Index",
    "timestamp",
    "demand"
]

FEATURES = [
    col for col in train.columns
    if col not in drop_cols
]

# =========================================================
# PSEUDO LABEL SELECTION
# =========================================================
print("\nSelecting high-confidence pseudo labels...")

test["pseudo_target"] = (
    best_submission["demand"]
)

# TOP/BOTTOM 15%
high_threshold = test["pseudo_target"].quantile(0.85)
low_threshold = test["pseudo_target"].quantile(0.15)

pseudo_df = test[
    (test["pseudo_target"] >= high_threshold)
    |
    (test["pseudo_target"] <= low_threshold)
].copy()

pseudo_df["demand"] = (
    pseudo_df["pseudo_target"]
)

print(f"Pseudo labeled rows: {len(pseudo_df)}")

# =========================================================
# COMBINE TRAIN + PSEUDO
# =========================================================
combined_train = pd.concat([
    train,
    pseudo_df
], ignore_index=True)

print(f"\nOriginal train: {len(train)}")
print(f"Combined train: {len(combined_train)}")

# =========================================================
# TRAIN FINAL MODEL
# =========================================================
X = combined_train[FEATURES]

y = np.log1p(
    combined_train["demand"]
)

X_test = test[FEATURES]

# =========================================================
# TEST PREDICTIONS
# =========================================================
test_preds = np.zeros(len(test))

# =========================================================
# 5-FOLD TRAINING
# =========================================================
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nStarting pseudo-label training...")

for fold, (train_idx, valid_idx) in enumerate(kf.split(X)):

    print("\n" + "=" * 60)
    print(f"FOLD {fold + 1}")
    print("=" * 60)

    X_train = X.iloc[train_idx]
    X_valid = X.iloc[valid_idx]

    y_train = y.iloc[train_idx]
    y_valid = y.iloc[valid_idx]

    model = CatBoostRegressor(

        iterations=1200,
        learning_rate=0.03,
        depth=6,

        l2_leaf_reg=3,

        bagging_temperature=2,

        random_strength=3,

        border_count=128,

        loss_function="RMSE",
        eval_metric="RMSE",

        verbose=200,

        random_seed=42
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_valid, y_valid),
        use_best_model=True
    )

    fold_test_preds = np.expm1(
        model.predict(X_test)
    )

    test_preds += fold_test_preds / 5

# =========================================================
# FINAL SUBMISSION
# =========================================================
submission = pd.DataFrame({
    "Index": test["Index"],
    "demand": test_preds
})

submission.to_csv(
    "submissions/submission_step11_pseudo.csv",
    index=False
)

print("\nSubmission saved:")
print("submissions/submission_step11_pseudo.csv")

print("\nSTEP 11 COMPLETE")