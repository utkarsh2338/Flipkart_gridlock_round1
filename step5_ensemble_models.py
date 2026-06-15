# =========================================================
# STEP 5: ELITE ENSEMBLE PIPELINE
# LightGBM + XGBoost + CatBoost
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

import lightgbm as lgb
import xgboost as xgb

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
# BASIC MISSING FLAGS
# =========================================================
train["is_temp_missing"] = train["Temperature"].isnull().astype(int)
test["is_temp_missing"] = test["Temperature"].isnull().astype(int)

train["is_weather_missing"] = train["Weather"].isnull().astype(int)
test["is_weather_missing"] = test["Weather"].isnull().astype(int)

train["is_roadtype_missing"] = train["RoadType"].isnull().astype(int)
test["is_roadtype_missing"] = test["RoadType"].isnull().astype(int)

# =========================================================
# IMPUTATIONS
# =========================================================
geo_temp = (
    train.groupby("geohash")["Temperature"]
    .median()
)

global_temp = train["Temperature"].median()

train["Temperature"] = train.apply(
    lambda row: geo_temp[row["geohash"]]
    if pd.isnull(row["Temperature"]) and row["geohash"] in geo_temp
    else row["Temperature"],
    axis=1
)

test["Temperature"] = test.apply(
    lambda row: geo_temp[row["geohash"]]
    if pd.isnull(row["Temperature"]) and row["geohash"] in geo_temp
    else row["Temperature"],
    axis=1
)

train["Temperature"] = train["Temperature"].fillna(global_temp)
test["Temperature"] = test["Temperature"].fillna(global_temp)

# =========================================================
# WEATHER IMPUTATION
# =========================================================
weather_mode = (
    train.groupby("time_slot")["Weather"]
    .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "Sunny")
)

train["Weather"] = train.apply(
    lambda row: weather_mode[row["time_slot"]]
    if pd.isnull(row["Weather"])
    else row["Weather"],
    axis=1
)

test["Weather"] = test.apply(
    lambda row: weather_mode[row["time_slot"]]
    if pd.isnull(row["Weather"])
    else row["Weather"],
    axis=1
)

# =========================================================
# ROADTYPE IMPUTATION
# =========================================================
road_mode = (
    train.groupby("geohash")["RoadType"]
    .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "Residential")
)

train["RoadType"] = train.apply(
    lambda row: road_mode[row["geohash"]]
    if pd.isnull(row["RoadType"])
    else row["RoadType"],
    axis=1
)

test["RoadType"] = test.apply(
    lambda row: road_mode[row["geohash"]]
    if pd.isnull(row["RoadType"])
    else row["RoadType"],
    axis=1
)

# =========================================================
# CYCLICAL FEATURES
# =========================================================
train["hour_sin"] = np.sin(2 * np.pi * train["hour"] / 24)
train["hour_cos"] = np.cos(2 * np.pi * train["hour"] / 24)

test["hour_sin"] = np.sin(2 * np.pi * test["hour"] / 24)
test["hour_cos"] = np.cos(2 * np.pi * test["hour"] / 24)

train["slot_sin"] = np.sin(2 * np.pi * train["time_slot"] / 96)
train["slot_cos"] = np.cos(2 * np.pi * train["time_slot"] / 96)

test["slot_sin"] = np.sin(2 * np.pi * test["time_slot"] / 96)
test["slot_cos"] = np.cos(2 * np.pi * test["time_slot"] / 96)

# =========================================================
# RUSH HOUR FEATURES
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

train["is_deep_night"] = (
    train["hour"].between(0, 4)
).astype(int)

test["is_deep_night"] = (
    test["hour"].between(0, 4)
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
# TARGET ENCODING
# =========================================================
target_means = (
    train.groupby("geohash")["demand"]
    .mean()
)

global_mean = train["demand"].mean()

train["geohash_te"] = (
    train["geohash"]
    .map(target_means)
)

test["geohash_te"] = (
    test["geohash"]
    .map(target_means)
)

test["geohash_te"] = (
    test["geohash_te"]
    .fillna(global_mean)
)

# =========================================================
# GEOHASH × HOUR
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

    train[col] = le.transform(train[col].astype(str))
    test[col] = le.transform(test[col].astype(str))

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
train_df = train[train["day"] == 48].copy()
valid_df = train[train["day"] == 49].copy()

X_train = train_df[FEATURES]
X_valid = valid_df[FEATURES]

y_train = np.log1p(train_df[TARGET])
y_valid = np.log1p(valid_df[TARGET])

X_test = test[FEATURES]

# =========================================================
# LIGHTGBM
# =========================================================
print("\nTraining LightGBM...")

lgb_model = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=2500,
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
# XGBOOST
# =========================================================
print("\nTraining XGBoost...")

xgb_model = xgb.XGBRegressor(
    objective="reg:squarederror",
    n_estimators=2500,
    learning_rate=0.02,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    tree_method="hist"
)

xgb_model.fit(
    X_train,
    y_train,
    eval_set=[(X_valid, y_valid)],
    verbose=200
)

# =========================================================
# CATBOOST
# =========================================================
print("\nTraining CatBoost...")

cat_model = CatBoostRegressor(
    iterations=2500,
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
# VALIDATION PREDICTIONS
# =========================================================
lgb_valid = np.expm1(
    lgb_model.predict(X_valid)
)

xgb_valid = np.expm1(
    xgb_model.predict(X_valid)
)

cat_valid = np.expm1(
    cat_model.predict(X_valid)
)

# =========================================================
# BLEND
# =========================================================
ensemble_valid = (
    0.4 * lgb_valid
    + 0.35 * xgb_valid
    + 0.25 * cat_valid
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

competition_score = max(0, 100 * r2)

print("\n" + "=" * 60)
print("ENSEMBLE RESULTS")
print("=" * 60)

print(f"R² Score: {r2:.6f}")
print(f"Competition Score: {competition_score:.4f}")

# =========================================================
# TEST PREDICTIONS
# =========================================================
lgb_test = np.expm1(
    lgb_model.predict(X_test)
)

xgb_test = np.expm1(
    xgb_model.predict(X_test)
)

cat_test = np.expm1(
    cat_model.predict(X_test)
)

ensemble_test = (
    0.4 * lgb_test
    + 0.35 * xgb_test
    + 0.25 * cat_test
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
    "submissions/submission_step5_ensemble.csv",
    index=False
)

print("\nSubmission saved:")
print("submissions/submission_step5_ensemble.csv")

print("\nSTEP 5 COMPLETE")