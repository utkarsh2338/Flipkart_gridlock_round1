# =========================================================
# STEP 12 — REGION SPECIALIZED MODELS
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
# GEOHASH DEMAND CLUSTERS
# =========================================================
print("\nCreating traffic clusters...")

geo_means = (
    train.groupby("geohash")["demand"]
    .mean()
)

q1 = geo_means.quantile(0.33)
q2 = geo_means.quantile(0.66)

def assign_cluster(x):

    if x <= q1:
        return "low"

    elif x <= q2:
        return "medium"

    return "high"

geo_cluster_map = (
    geo_means.apply(assign_cluster)
)

train["traffic_cluster"] = (
    train["geohash"]
    .map(geo_cluster_map)
)

test["traffic_cluster"] = (
    test["geohash"]
    .map(geo_cluster_map)
)

# unseen safety
test["traffic_cluster"] = (
    test["traffic_cluster"]
    .fillna("medium")
)

print(train["traffic_cluster"].value_counts())

# =========================================================
# TARGET ENCODING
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
    "road_lane",
    "traffic_cluster"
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
# SPATIAL AGGREGATION FEATURES
# =========================================================

print("\nCreating spatial aggregation features...")

# -------------------------------------------------
# GH5 STATS
# -------------------------------------------------
gh5_stats = (
    train.groupby("gh5")["demand"]
    .agg(["mean", "std", "median", "count"])
    .reset_index()
)

gh5_stats.columns = [
    "gh5",
    "gh5_mean",
    "gh5_std",
    "gh5_median",
    "gh5_count"
]

train = train.merge(
    gh5_stats,
    on="gh5",
    how="left"
)

test = test.merge(
    gh5_stats,
    on="gh5",
    how="left"
)

# -------------------------------------------------
# GH6 STATS
# -------------------------------------------------
gh6_stats = (
    train.groupby("gh6")["demand"]
    .agg(["mean", "std", "median", "count"])
    .reset_index()
)

gh6_stats.columns = [
    "gh6",
    "gh6_mean",
    "gh6_std",
    "gh6_median",
    "gh6_count"
]

train = train.merge(
    gh6_stats,
    on="gh6",
    how="left"
)

test = test.merge(
    gh6_stats,
    on="gh6",
    how="left"
)

# -------------------------------------------------
# GH5 + HOUR
# -------------------------------------------------
gh5_hour = (
    train.groupby(
        ["gh5", "hour"]
    )["demand"]
    .agg(["mean", "std"])
    .reset_index()
)

gh5_hour.columns = [
    "gh5",
    "hour",
    "gh5_hour_mean",
    "gh5_hour_std"
]

train = train.merge(
    gh5_hour,
    on=["gh5", "hour"],
    how="left"
)

test = test.merge(
    gh5_hour,
    on=["gh5", "hour"],
    how="left"
)

# -------------------------------------------------
# GH5 + ROADTYPE
# -------------------------------------------------
gh5_road = (
    train.groupby(
        ["gh5", "RoadType"]
    )["demand"]
    .agg(["mean", "std"])
    .reset_index()
)

gh5_road.columns = [
    "gh5",
    "RoadType",
    "gh5_road_mean",
    "gh5_road_std"
]

train = train.merge(
    gh5_road,
    on=["gh5", "RoadType"],
    how="left"
)

test = test.merge(
    gh5_road,
    on=["gh5", "RoadType"],
    how="left"
)

# -------------------------------------------------
# GH5 + LANES
# -------------------------------------------------
gh5_lane = (
    train.groupby(
        ["gh5", "NumberofLanes"]
    )["demand"]
    .mean()
    .reset_index()
)

gh5_lane.columns = [
    "gh5",
    "NumberofLanes",
    "gh5_lane_mean"
]

train = train.merge(
    gh5_lane,
    on=["gh5", "NumberofLanes"],
    how="left"
)

test = test.merge(
    gh5_lane,
    on=["gh5", "NumberofLanes"],
    how="left"
)

# -------------------------------------------------
# FILL MISSING
# -------------------------------------------------
agg_cols = [
    "gh5_mean",
    "gh5_std",
    "gh5_median",
    "gh5_count",

    "gh6_mean",
    "gh6_std",
    "gh6_median",
    "gh6_count",

    "gh5_hour_mean",
    "gh5_hour_std",

    "gh5_road_mean",
    "gh5_road_std",

    "gh5_lane_mean"
]

for col in agg_cols:

    train[col] = (
        train[col]
        .fillna(train[col].median())
    )

    test[col] = (
        test[col]
        .fillna(train[col].median())
    )

print("Spatial aggregation features added.")
# =========================================================
# ROAD × LANE MASTER FEATURES
# =========================================================

print("\nCreating road-lane master features...")

train["road_lane_group"] = (
    train["RoadType"].astype(str)
    + "_"
    + train["NumberofLanes"].astype(str)
)

test["road_lane_group"] = (
    test["RoadType"].astype(str)
    + "_"
    + test["NumberofLanes"].astype(str)
)

road_lane_stats = (
    train.groupby(
        "road_lane_group"
    )["demand"]
    .agg(
        ["mean", "std", "median", "count"]
    )
    .reset_index()
)

road_lane_stats.columns = [
    "road_lane_group",
    "road_lane_mean",
    "road_lane_std",
    "road_lane_median",
    "road_lane_count"
]

train = train.merge(
    road_lane_stats,
    on="road_lane_group",
    how="left"
)

test = test.merge(
    road_lane_stats,
    on="road_lane_group",
    how="left"
)

for col in [
    "road_lane_mean",
    "road_lane_std",
    "road_lane_median",
    "road_lane_count"
]:

    train[col] = train[col].fillna(
        train[col].median()
    )

    test[col] = test[col].fillna(
        train[col].median()
    )

print("Road-lane features added.")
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
# FINAL TEST PREDS
# =========================================================
final_test_preds = np.zeros(len(test))

# =========================================================
# TRAIN SEPARATE MODELS
# =========================================================
clusters = {
    "low": 0,
    "medium": 1,
    "high": 2
}

print("\nTraining specialized regional models...")

for cluster_name in clusters:

    print("\n" + "=" * 60)
    print(f"CLUSTER: {cluster_name.upper()}")
    print("=" * 60)

    # -----------------------------------------
    # SUBSET
    # -----------------------------------------
    cluster_encoded = clusters[cluster_name]

    train_cluster = train[
        train["traffic_cluster"]
        == cluster_encoded
    ]

    test_cluster = test[
        test["traffic_cluster"]
        == cluster_encoded
    ]

    print(f"Train rows: {len(train_cluster)}")
    print(f"Test rows: {len(test_cluster)}")

    if len(train_cluster) < 1000:
        print("Skipping small cluster...")
        continue

    X = train_cluster[FEATURES]

    y = np.log1p(
        train_cluster[TARGET]
    )

    X_test = test_cluster[FEATURES]

    # -----------------------------------------
    # TEST PREDS
    # -----------------------------------------
    cluster_test_preds = np.zeros(
        len(test_cluster)
    )

    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # -----------------------------------------
    # 5-FOLD TRAINING
    # -----------------------------------------
    for fold, (train_idx, valid_idx) in enumerate(kf.split(X)):

        print(f"Fold {fold+1}")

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

        cluster_test_preds += (
            fold_preds / 5
        )

    # -----------------------------------------
    # ASSIGN BACK
    # -----------------------------------------
    final_test_preds[
        test_cluster.index
    ] = cluster_test_preds
missing_mask = (
    final_test_preds == 0
)

if missing_mask.sum() > 0:

    print(
        f"\nFixing {missing_mask.sum()} missing predictions..."
    )

    fallback = pd.read_csv(
        "submissions/submission_step9_elite_oof.csv"
    )

    final_test_preds[missing_mask] = (
        fallback.loc[
            missing_mask,
            "demand"
        ]
    )

# =========================================================
# SAVE SUBMISSION
# =========================================================
submission = pd.DataFrame({
    "Index": test["Index"],
    "demand": final_test_preds
})

submission.to_csv(
    "submissions/submission_step16_road_lane.csv",
    index=False
)

print("\nSubmission saved:")
print("submissions/submission_step12_regions.csv")

print("\nSTEP 12 COMPLETE")