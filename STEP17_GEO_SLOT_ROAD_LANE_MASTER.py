# =========================================================
# STEP17_GEO_SLOT_ROAD_LANE_MASTER.py
# Flipkart GRiD Traffic Demand Prediction
# =========================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score

# ---------------------------------------------------------
# LOAD
# ---------------------------------------------------------
train = pd.read_csv("train_step1_processed.csv")
test = pd.read_csv("test_step1_processed.csv")

TARGET = "demand"
ID_COL = "Index" if "Index" in test.columns else test.columns[0]

# ---------------------------------------------------------
# CLEANING
# ---------------------------------------------------------
for df in [train, test]:
    if "Temperature" in df.columns:
        df["Temperature"] = df["Temperature"].fillna(train["Temperature"].median())

    if "Weather" in df.columns:
        df["Weather"] = df["Weather"].fillna("Sunny")

    if "RoadType" in df.columns:
        df["RoadType"] = df["RoadType"].fillna("Residential")

global_mean = train[TARGET].mean()

# ---------------------------------------------------------
# CYCLICAL FEATURES
# ---------------------------------------------------------
for df in [train, test]:

    if "hour" in df.columns:
        df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24)
        df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)

    if "time_slot" in df.columns:
        df["slot_sin"] = np.sin(2*np.pi*df["time_slot"]/96)
        df["slot_cos"] = np.cos(2*np.pi*df["time_slot"]/96)

# ---------------------------------------------------------
# INTERACTIONS
# ---------------------------------------------------------
for df in [train, test]:
    df["road_lane"] = (
        df["RoadType"].astype(str) + "_" +
        df["NumberofLanes"].astype(str)
    )

# ---------------------------------------------------------
# NEW FEATURE #1
# geo + slot + road
# ---------------------------------------------------------
lookup1 = train.groupby(
    ["geohash","time_slot","RoadType"]
)[TARGET].mean()

train["geo_slot_road_mean"] = (
    train.set_index(
        ["geohash","time_slot","RoadType"]
    ).index.map(lookup1)
)

test["geo_slot_road_mean"] = (
    test.set_index(
        ["geohash","time_slot","RoadType"]
    ).index.map(lookup1)
)

train["geo_slot_road_mean"] = train["geo_slot_road_mean"].fillna(global_mean)
test["geo_slot_road_mean"] = test["geo_slot_road_mean"].fillna(global_mean)

# ---------------------------------------------------------
# NEW FEATURE #2
# geo + slot + lane
# ---------------------------------------------------------
lookup2 = train.groupby(
    ["geohash","time_slot","NumberofLanes"]
)[TARGET].mean()

train["geo_slot_lane_mean"] = (
    train.set_index(
        ["geohash","time_slot","NumberofLanes"]
    ).index.map(lookup2)
)

test["geo_slot_lane_mean"] = (
    test.set_index(
        ["geohash","time_slot","NumberofLanes"]
    ).index.map(lookup2)
)

train["geo_slot_lane_mean"] = train["geo_slot_lane_mean"].fillna(global_mean)
test["geo_slot_lane_mean"] = test["geo_slot_lane_mean"].fillna(global_mean)

# ---------------------------------------------------------
# GEO CLUSTER
# ---------------------------------------------------------
geo_mean = train.groupby("geohash")[TARGET].mean()

q1 = geo_mean.quantile(0.33)
q2 = geo_mean.quantile(0.66)

def cluster(x):
    if x <= q1:
        return "low"
    elif x <= q2:
        return "medium"
    return "high"

cluster_map = geo_mean.apply(cluster)

train["traffic_cluster"] = train["geohash"].map(cluster_map)
test["traffic_cluster"] = test["geohash"].map(cluster_map).fillna("medium")

# ---------------------------------------------------------
# LABEL ENCODING
# ---------------------------------------------------------
cat_cols = []

for col in train.columns:
    if col == TARGET:
        continue

    if train[col].dtype == "object":
        cat_cols.append(col)

for col in cat_cols:
    le = LabelEncoder()

    combined = pd.concat([
        train[col].astype(str),
        test[col].astype(str)
    ])

    le.fit(combined)

    train[col] = le.transform(train[col].astype(str))
    test[col] = le.transform(test[col].astype(str))

# ---------------------------------------------------------
# FEATURES
# ---------------------------------------------------------
drop_cols = [
    TARGET,
    "Index",
    "index"
]

FEATURES = [
    c for c in train.columns
    if c not in drop_cols
]

# ---------------------------------------------------------
# GROUP K FOLD
# ---------------------------------------------------------
gkf = GroupKFold(n_splits=5)

oof = np.zeros(len(train))
test_pred = np.zeros(len(test))

for fold, (tr_idx, val_idx) in enumerate(
    gkf.split(
        train,
        groups=train["geohash"]
    )
):

    X_train = train.iloc[tr_idx][FEATURES]
    y_train = train.iloc[tr_idx][TARGET]

    X_val = train.iloc[val_idx][FEATURES]
    y_val = train.iloc[val_idx][TARGET]

    model = CatBoostRegressor(
        iterations=2000,
        depth=7,
        learning_rate=0.02,
        loss_function="RMSE",
        random_seed=42,
        verbose=False
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        use_best_model=True
    )

    oof[val_idx] = model.predict(X_val)

    test_pred += (
        model.predict(test[FEATURES]) / 5
    )

    score = r2_score(y_val, oof[val_idx])
    print(f"Fold {fold+1} R2 = {score:.5f}")

print()
print("Overall CV R2:", r2_score(train[TARGET], oof))

# ---------------------------------------------------------
# SMART MEMORY HYBRID
# ---------------------------------------------------------
memory = train.groupby(
    [
        "geohash",
        "time_slot",
        "RoadType",
        "NumberofLanes"
    ]
)[TARGET].mean()

road_rev = {}
lane_rev = {}

# only needed if encoded
# create reverse maps not required for train
# rebuild from original values if available

# safest approach:
orig_train = pd.read_csv("train_step1_processed.csv")
orig_test = pd.read_csv("test_step1_processed.csv")

memory = orig_train.groupby(
    [
        "geohash",
        "time_slot",
        "RoadType",
        "NumberofLanes"
    ]
)["demand"].mean()

mem_pred = (
    orig_test.set_index(
        [
            "geohash",
            "time_slot",
            "RoadType",
            "NumberofLanes"
        ]
    ).index.map(memory)
)

final_pred = test_pred.copy()

mask = pd.Series(mem_pred).notna().values

final_pred[mask] = (
    0.85 * np.array(mem_pred[mask])
    + 0.15 * test_pred[mask]
)

# ---------------------------------------------------------
# SAVE
# ---------------------------------------------------------
submission = pd.DataFrame({
    ID_COL: test[ID_COL] if ID_COL in test.columns else pd.read_csv("test_step1_processed.csv")[ID_COL],
    "demand": final_pred
})

submission.to_csv(
    "submissions/submission_step17_93plus.csv",
    index=False
)

print("Saved: submission_step17_93plus.csv")
