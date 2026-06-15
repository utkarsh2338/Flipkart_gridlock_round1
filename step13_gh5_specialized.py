# =========================================================
# STEP 13 — GH5 SPECIALIZED CATBOOST SYSTEM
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

print("=" * 60)
print("DATA LOADED")
print("=" * 60)

# =========================================================
# BASIC CLEANING
# =========================================================
for df in [train, test]:

    df["Temperature"] = (
        df["Temperature"]
        .fillna(train["Temperature"].median())
    )

    df["Weather"] = (
        df["Weather"]
        .fillna("Sunny")
    )

    df["RoadType"] = (
        df["RoadType"]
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
# GLOBAL MODEL FIRST
# =========================================================
print("\nTraining GLOBAL fallback model...")

X_global = train[FEATURES]
y_global = np.log1p(train[TARGET])

X_test_global = test[FEATURES]

global_preds = np.zeros(len(test))

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

for fold, (train_idx, valid_idx) in enumerate(kf.split(X_global)):

    print(f"Global Fold {fold+1}")

    X_train = X_global.iloc[train_idx]
    X_valid = X_global.iloc[valid_idx]

    y_train = y_global.iloc[train_idx]
    y_valid = y_global.iloc[valid_idx]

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

        verbose=0,

        random_seed=42
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_valid, y_valid),
        use_best_model=True
    )

    preds = np.expm1(
        model.predict(X_test_global)
    )

    global_preds += preds / 5

# =========================================================
# START WITH GLOBAL PREDS
# =========================================================
final_preds = global_preds.copy()

# =========================================================
# GH5 SPECIALIZATION
# =========================================================
print("\nStarting GH5 specialization...")

gh5_counts = (
    train["gh5"]
    .value_counts()
)

# only big regions
large_gh5 = gh5_counts[
    gh5_counts >= 1500
].index.tolist()

print(f"Large GH5 regions: {len(large_gh5)}")

# =========================================================
# SPECIALIZED MODELS
# =========================================================
for gh5_region in large_gh5:

    print("\n" + "=" * 60)
    print(f"GH5 REGION: {gh5_region}")
    print("=" * 60)

    train_region = train[
        train["gh5"] == gh5_region
    ]

    test_region = test[
        test["gh5"] == gh5_region
    ]

    print(f"Train rows: {len(train_region)}")
    print(f"Test rows: {len(test_region)}")

    if len(test_region) == 0:
        continue

    X = train_region[FEATURES]

    y = np.log1p(
        train_region[TARGET]
    )

    X_test = test_region[FEATURES]

    region_preds = np.zeros(
        len(test_region)
    )

    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    for fold, (train_idx, valid_idx) in enumerate(kf.split(X)):

        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]

        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        model = CatBoostRegressor(

            iterations=1000,
            learning_rate=0.03,
            depth=6,

            l2_leaf_reg=3,

            bagging_temperature=2,

            random_strength=3,

            border_count=128,

            loss_function="RMSE",
            eval_metric="RMSE",

            verbose=0,

            random_seed=42
        )

        model.fit(
            X_train,
            y_train,
            eval_set=(X_valid, y_valid),
            use_best_model=True
        )

        fold_preds = np.expm1(
            model.predict(X_test)
        )

        region_preds += (
            fold_preds / 5
        )

    # =========================================
    # HYBRID BLEND
    # =========================================
    global_region_preds = (
        global_preds[test_region.index]
    )

    hybrid_preds = (
        0.7 * region_preds
        + 0.3 * global_region_preds
    )

    final_preds[
        test_region.index
    ] = hybrid_preds

# =========================================================
# FINAL SUBMISSION
# =========================================================
submission = pd.DataFrame({
    "Index": test["Index"],
    "demand": final_preds
})

submission.to_csv(
    "submissions/submission_step13_gh5.csv",
    index=False
)

print("\nSubmission saved:")
print("submissions/submission_step13_gh5.csv")

print("\nSTEP 13 COMPLETE")