# =========================================================
# STEP 6 — TRUE OOF TARGET ENCODING
# Leakage-Free CatBoost + LightGBM Blend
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

import lightgbm as lgb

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
# MISSING FLAGS
# =========================================================
train["is_temp_missing"] = train["Temperature"].isnull().astype(int)
test["is_temp_missing"] = test["Temperature"].isnull().astype(int)

train["is_weather_missing"] = train["Weather"].isnull().astype(int)
test["is_weather_missing"] = test["Weather"].isnull().astype(int)

# =========================================================
# IMPUTATION
# =========================================================
global_temp = train["Temperature"].median()

train["Temperature"] = (
    train["Temperature"]
    .fillna(global_temp)
)

test["Temperature"] = (
    test["Temperature"]
    .fillna(global_temp)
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
# RUSH FEATURES
# =========================================================
train["is_morning_rush"] = (
    train["hour"].between(7, 10)
).astype(int)

test["is_morning_rush"] = (
    test["hour"].between(7, 10)
).astype(int)

train["is_evening_rush"] = (
    train["hour"].between(17, 21)
).astype(int)

test["is_evening_rush"] = (
    test["hour"].between(17, 21)
).astype(int)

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

    for fold, (train_idx, valid_idx) in enumerate(kf.split(train_df)):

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

print("\nCreating TRUE OOF target encoding...")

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

    print(f"Created: {col}_te")

# =========================================================
# GEO HOUR FEATURE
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
    "road_lane"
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
# TEMPORAL SPLIT
# =========================================================
train_df = train[
    train["day"] == 48
].copy()

valid_df = train[
    train["day"] == 49
].copy()

X_train = train_df[FEATURES]
X_valid = valid_df[FEATURES]

y_train = np.log1p(
    train_df[TARGET]
)

y_valid = np.log1p(
    valid_df[TARGET]
)

X_test = test[FEATURES]

# =========================================================
# LIGHTGBM
# =========================================================
print("\nTraining LightGBM...")

lgb_model = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=3000,
    learning_rate=0.02,
    num_leaves=127,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

lgb_model.fit(
    X_train,
    y_train,
    eval_set=[(X_valid, y_valid)],
    eval_metric="rmse",
    callbacks=[
        lgb.early_stopping(200),
        lgb.log_evaluation(200)
    ]
)

# =========================================================
# CATBOOST
# =========================================================
print("\nTraining CatBoost...")

cat_model = CatBoostRegressor(
    iterations=3000,
    learning_rate=0.02,
    depth=8,
    loss_function="RMSE",
    eval_metric="RMSE",
    verbose=200,
    random_seed=42
)

cat_model.fit(
    X_train,
    y_train,
    eval_set=(X_valid, y_valid),
    use_best_model=True
)

# =========================================================
# PREDICTIONS
# =========================================================
lgb_valid = np.expm1(
    lgb_model.predict(X_valid)
)

cat_valid = np.expm1(
    cat_model.predict(X_valid)
)

# =========================================================
# CATBOOST-HEAVY BLEND
# =========================================================
ensemble_valid = (
    0.3 * lgb_valid
    + 0.7 * cat_valid
)

ensemble_valid = np.clip(
    ensemble_valid,
    0,
    None
)

# =========================================================
# EVALUATION
# =========================================================
r2 = r2_score(
    valid_df[TARGET],
    ensemble_valid
)

competition_score = max(
    0,
    100 * r2
)

print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print(f"R² Score: {r2:.6f}")
print(f"Competition Score: {competition_score:.4f}")

# =========================================================
# TEST PREDICTIONS
# =========================================================
lgb_test = np.expm1(
    lgb_model.predict(X_test)
)

cat_test = np.expm1(
    cat_model.predict(X_test)
)

ensemble_test = (
    0.3 * lgb_test
    + 0.7 * cat_test
)

ensemble_test = np.clip(
    ensemble_test,
    0,
    None
)

# =========================================================
# SUBMISSION
# =========================================================
submission = pd.DataFrame({
    "Index": test["Index"],
    "demand": ensemble_test
})

submission.to_csv(
    "submissions/submission_step6_true_oof.csv",
    index=False
)

print("\nSubmission saved:")
print("submissions/submission_step6_true_oof.csv")

print("\nSTEP 6 COMPLETE")