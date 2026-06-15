# =========================================================
# STEP 9 — ELITE 5-FOLD OOF CATBOOST SYSTEM
# =========================================================

# =========================
# IMPORTS
# =========================
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from catboost import CatBoostRegressor

# =========================================================
# LOAD DATA
# =========================================================
train = pd.read_csv("train_step1_processed.csv")
test = pd.read_csv("test_step1_processed.csv")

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
train["hour_sin"] = np.sin(
    2 * np.pi * train["hour"] / 24
)

train["hour_cos"] = np.cos(
    2 * np.pi * train["hour"] / 24
)

test["hour_sin"] = np.sin(
    2 * np.pi * test["hour"] / 24
)

test["hour_cos"] = np.cos(
    2 * np.pi * test["hour"] / 24
)

train["slot_sin"] = np.sin(
    2 * np.pi * train["time_slot"] / 96
)

train["slot_cos"] = np.cos(
    2 * np.pi * train["time_slot"] / 96
)

test["slot_sin"] = np.sin(
    2 * np.pi * test["time_slot"] / 96
)

test["slot_cos"] = np.cos(
    2 * np.pi * test["time_slot"] / 96
)

# =========================================================
# INTERACTION FEATURES
# =========================================================
train["road_lane"] = (
    train["RoadType"].astype(str)
    + "_"
    + train["NumberofLanes"].astype(str)
)

test["road_lane"] = (
    test["RoadType"].astype(str)
    + "_"
    + test["NumberofLanes"].astype(str)
)

train["vehicle_road"] = (
    train["LargeVehicles"].astype(str)
    + "_"
    + train["RoadType"].astype(str)
)

test["vehicle_road"] = (
    test["LargeVehicles"].astype(str)
    + "_"
    + test["RoadType"].astype(str)
)

# =========================================================
# TRUE OOF TARGET ENCODING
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

print("\nCreating OOF encodings...")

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

print("\nTotal Features:", len(FEATURES))

# =========================================================
# FULL OOF TRAINING
# =========================================================
X = train[FEATURES]
y = np.log1p(train[TARGET])

X_test = test[FEATURES]

# =========================================================
# OOF ARRAYS
# =========================================================
oof_preds = np.zeros(len(train))

test_preds = np.zeros(len(test))

# =========================================================
# 5-FOLD TRAINING
# =========================================================
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nStarting 5-Fold CatBoost Training...")

for fold, (train_idx, valid_idx) in enumerate(kf.split(X)):

    print("\n" + "=" * 60)
    print(f"FOLD {fold + 1}")
    print("=" * 60)

    X_train = X.iloc[train_idx]
    X_valid = X.iloc[valid_idx]

    y_train = y.iloc[train_idx]
    y_valid = y.iloc[valid_idx]

    # =====================================================
    # CATBOOST MODEL
    # =====================================================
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

    # =====================================================
    # VALID PREDICTIONS
    # =====================================================
    valid_preds = np.expm1(
        model.predict(X_valid)
    )

    oof_preds[valid_idx] = valid_preds

    # =====================================================
    # TEST PREDICTIONS
    # =====================================================
    fold_test_preds = np.expm1(
        model.predict(X_test)
    )

    test_preds += fold_test_preds / 5

# =========================================================
# FINAL EVALUATION
# =========================================================
r2 = r2_score(
    train[TARGET],
    oof_preds
)

competition_score = max(
    0,
    100 * r2
)

print("\n" + "=" * 60)
print("FINAL OOF RESULTS")
print("=" * 60)

print(f"R² Score: {r2:.6f}")
print(f"Competition Score: {competition_score:.4f}")

# =========================================================
# SAVE OOF
# =========================================================
oof_df = pd.DataFrame({
    "Index": train["Index"],
    "actual": train[TARGET],
    "prediction": oof_preds
})

oof_df.to_csv(
    "tuning_results/oof_predictions.csv",
    index=False
)

# =========================================================
# FINAL SUBMISSION
# =========================================================
submission = pd.DataFrame({
    "Index": test["Index"],
    "demand": test_preds
})

submission.to_csv(
    "submissions/submission_step9_elite_oof.csv",
    index=False
)

print("\nSubmission saved:")
print("submissions/submission_step9_elite_oof.csv")

print("\nOOF predictions saved:")
print("tuning_results/oof_predictions.csv")

print("\nSTEP 9 COMPLETE")