# =========================================================
# STEP 4: TEMPORAL + INTERACTION FEATURES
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
# SMART TEMPERATURE IMPUTATION
# geohash median -> global median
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
# time_slot mode
# =========================================================
weather_mode = (
    train.groupby("time_slot")["Weather"]
    .agg(lambda x: x.mode()[0] if not x.mode().empty else "Sunny")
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
# geohash mode
# =========================================================
road_mode = (
    train.groupby("geohash")["RoadType"]
    .agg(lambda x: x.mode()[0] if not x.mode().empty else "Residential")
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

train["RoadType"] = train["RoadType"].fillna("Residential")
test["RoadType"] = test["RoadType"].fillna("Residential")

# =========================================================
# CYCLICAL ENCODING
# =========================================================
print("\nCreating cyclical features...")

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
print("Creating rush-hour features...")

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
# QUARTER OF DAY
# =========================================================
train["quarter_of_day"] = train["hour"] // 6
test["quarter_of_day"] = test["hour"] // 6

# =========================================================
# TEMPERATURE BINS
# =========================================================
print("Creating temperature bins...")

def temp_bin(x):
    if x < 10:
        return "cold"
    elif x < 25:
        return "mild"
    else:
        return "hot"

train["temp_bin"] = train["Temperature"].apply(temp_bin)
test["temp_bin"] = test["Temperature"].apply(temp_bin)

# =========================================================
# INTERACTION FEATURES
# =========================================================
print("Creating interaction features...")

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

train["weather_temp"] = (
    train["Weather"].astype(str)
    + "_"
    + train["temp_bin"].astype(str)
)

test["weather_temp"] = (
    test["Weather"].astype(str)
    + "_"
    + test["temp_bin"].astype(str)
)

# =========================================================
# TARGET ENCODING FUNCTION
# =========================================================
def target_encode_oof(
    train_df,
    test_df,
    col,
    target,
    n_splits=5
):

    oof_train = np.zeros(len(train_df))
    oof_test = np.zeros(len(test_df))

    kf = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    for train_idx, valid_idx in kf.split(train_df):

        X_train = train_df.iloc[train_idx]
        X_valid = train_df.iloc[valid_idx]

        means = (
            X_train.groupby(col)[target]
            .mean()
        )

        oof_train[valid_idx] = (
            X_valid[col]
            .map(means)
        )

    global_mean = train_df[target].mean()

    oof_train = np.where(
        pd.isnull(oof_train),
        global_mean,
        oof_train
    )

    final_means = (
        train_df.groupby(col)[target]
        .mean()
    )

    oof_test = (
        test_df[col]
        .map(final_means)
    )

    oof_test = oof_test.fillna(global_mean)

    return oof_train, oof_test

# =========================================================
# TARGET ENCODING
# =========================================================
print("Creating target encoding...")

te_cols = [
    "geohash",
    "gh5",
    "gh6"
]

for col in te_cols:

    train_te, test_te = target_encode_oof(
        train,
        test,
        col,
        "demand"
    )

    train[f"{col}_te"] = train_te
    test[f"{col}_te"] = test_te

# =========================================================
# GEOHASH STATISTICS
# =========================================================
geo_stats = (
    train.groupby("geohash")["demand"]
    .agg([
        "mean",
        "std",
        "median",
        "count"
    ])
    .reset_index()
)

geo_stats.columns = [
    "geohash",
    "geo_mean",
    "geo_std",
    "geo_median",
    "geo_count"
]

train = train.merge(
    geo_stats,
    on="geohash",
    how="left"
)

test = test.merge(
    geo_stats,
    on="geohash",
    how="left"
)

# =========================================================
# GEOHASH × HOUR FEATURE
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
    "temp_bin",
    "road_lane",
    "vehicle_road",
    "weather_temp"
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

print("\nEncoding complete.")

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
# MODEL
# =========================================================
model = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=4000,
    learning_rate=0.02,
    num_leaves=127,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# =========================================================
# TRAIN
# =========================================================
print("\nTraining advanced LightGBM...")

model.fit(
    X_train,
    y_train,
    eval_set=[(X_valid, y_valid)],
    eval_metric="rmse",
    callbacks=[
        lgb.early_stopping(200),
        lgb.log_evaluation(100)
    ]
)

# =========================================================
# VALIDATION
# =========================================================
valid_preds_log = model.predict(X_valid)

valid_preds = np.expm1(valid_preds_log)

valid_preds = np.clip(valid_preds, 0, None)

r2 = r2_score(
    valid_df[TARGET],
    valid_preds
)

competition_score = max(0, 100 * r2)

print("\n" + "=" * 60)
print("VALIDATION RESULTS")
print("=" * 60)

print(f"R² Score: {r2:.6f}")
print(f"Competition Score: {competition_score:.4f}")

# =========================================================
# FEATURE IMPORTANCE
# =========================================================
importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 25 Features:")
print(importance_df.head(25))

# save importance
# importance_df.to_csv(
#     "feature_versions/step4_feature_importance.csv",
#     index=False
# )

# =========================================================
# TEST PREDICTIONS
# =========================================================
test_preds_log = model.predict(X_test)

test_preds = np.expm1(test_preds_log)

test_preds = np.clip(test_preds, 0, None)

# =========================================================
# SUBMISSION
# =========================================================
submission = pd.DataFrame({
    "Index": test["Index"],
    "demand": test_preds
})

submission.to_csv(
    "submissions/submission_step4_temporal.csv",
    index=False
)

print("\nSubmission saved:")
print("submissions/submission_step4_temporal.csv")

print("\nSTEP 4 COMPLETE")