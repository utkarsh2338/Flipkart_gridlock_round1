# =========================================================
# STEP 3: GEOHASH FEATURE ENGINEERING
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

print(train.shape)
print(test.shape)

# =========================================================
# HANDLE DUPLICATES
# =========================================================
print("\nHandling duplicate geohash+timestamp rows...")

agg_cols = [
    "demand"
]

group_cols = [
    "geohash",
    "day",
    "timestamp",
    "RoadType",
    "NumberofLanes",
    "LargeVehicles",
    "Landmarks",
    "Temperature",
    "Weather",
    "hour",
    "minute",
    "time_slot",
    "gh5",
    "gh6"
]

train = (
    train.groupby(group_cols, dropna=False)[agg_cols]
    .mean()
    .reset_index()
)

print("Train shape after aggregation:", train.shape)

# =========================================================
# MISSING VALUE HANDLING
# =========================================================

cat_fill_cols = [
    "RoadType",
    "Weather"
]

for col in cat_fill_cols:
    train[col] = train[col].fillna("Missing")
    test[col] = test[col].fillna("Missing")

temp_median = train["Temperature"].median()

train["Temperature"] = train["Temperature"].fillna(temp_median)
test["Temperature"] = test["Temperature"].fillna(temp_median)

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
    """
    Leakage-safe target encoding using KFold
    """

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
print("\nCreating target encoding features...")

target_encode_cols = [
    "geohash",
    "gh5",
    "gh6"
]

for col in target_encode_cols:

    train_te, test_te = target_encode_oof(
        train,
        test,
        col,
        "demand"
    )

    train[f"{col}_te"] = train_te
    test[f"{col}_te"] = test_te

    print(f"Created: {col}_te")

# =========================================================
# GEOHASH STATISTICS
# =========================================================
print("\nCreating geohash statistical features...")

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
# GEOHASH × HOUR FEATURES
# =========================================================
print("\nCreating geohash-hour features...")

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

# fill missing geo-hour combos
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
    "gh6"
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

print("\nLabel encoding complete.")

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
# LIGHTGBM MODEL
# =========================================================
model = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=63,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# =========================================================
# TRAIN
# =========================================================
print("\nTraining improved LightGBM...")

model.fit(
    X_train,
    y_train,
    eval_set=[(X_valid, y_valid)],
    eval_metric="rmse",
    callbacks=[
        lgb.early_stopping(150),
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

print("\nTop 20 Features:")
print(importance_df.head(20))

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
    "submissions/submission_step3_geohash.csv",
    index=False
)

print("\nSubmission saved:")
print("submissions/submission_step3_geohash.csv")

print("\nSTEP 3 COMPLETE")