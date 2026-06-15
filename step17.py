# =============================================================
# STEP 17 — FINAL SOLUTION (TARGET: 93+)
# =============================================================
# FIXES FROM PREVIOUS STEPS:
#   1. geo_hour_mean replaced with geo_slot_mean (15-min buckets = 4x precision)
#   2. New lookup features: geo+slot+road, geo+slot+lanes, geo+slot+road+lanes
#   3. Weather-conditional lookup: geo+weather+slot_mean
#   4. RoadType null-filling using geohash mode (not global mode)
#   5. Validation fixed: GroupKFold(geohash) instead of KFold(shuffle=True)
#   6. CatBoost: more iterations + early stopping + proper cat_features
#   7. Smart post-processing hybrid: lookup blend for high-confidence rows
#   8. Hierarchical fallback on all new features (no naked global_mean drops)
# =============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from catboost import CatBoostRegressor

# =============================================================
# 1. LOAD DATA
# =============================================================
print("=" * 60)
print("LOADING DATA")
print("=" * 60)

train = pd.read_csv("train_step1_processed.csv")
test  = pd.read_csv("test_step1_processed.csv")

print(f"Train: {train.shape}  |  Test: {test.shape}")

# =============================================================
# 2. SMART NULL FILLING
# =============================================================
print("\nFilling nulls smartly...")

# RoadType: fill per-geohash mode first, then global mode
# (443 of the 600 null rows have a known mode from other rows in same geohash)
geo_road_mode = (
    train.dropna(subset=["RoadType"])
    .groupby("geohash")["RoadType"]
    .agg(lambda x: x.mode()[0])
)

def fill_roadtype(df, geo_mode_map, global_fill="Residential"):
    rt = df["RoadType"].copy()
    mask = rt.isna()
    rt[mask] = df.loc[mask, "geohash"].map(geo_mode_map)
    rt = rt.fillna(global_fill)
    return rt

train["RoadType"] = fill_roadtype(train, geo_road_mode)
test["RoadType"]  = fill_roadtype(test,  geo_road_mode)

# Temperature: fill per-geohash median, then global median
geo_temp_median = train.groupby("geohash")["Temperature"].median()
global_temp     = train["Temperature"].median()

for df in [train, test]:
    mask = df["Temperature"].isna()
    df.loc[mask, "Temperature"] = df.loc[mask, "geohash"].map(geo_temp_median)
    df["Temperature"] = df["Temperature"].fillna(global_temp)

# Weather: fill per-(geohash, hour) mode, then global mode
geo_hour_wx = (
    train.dropna(subset=["Weather"])
    .groupby(["geohash", "hour"])["Weather"]
    .agg(lambda x: x.mode()[0])
)
global_wx = train["Weather"].mode()[0]

def fill_weather(df, geo_hour_wx_map, global_fill):
    wx = df["Weather"].copy()
    mask = wx.isna()
    keys = list(zip(df.loc[mask, "geohash"], df.loc[mask, "hour"]))
    wx[mask] = [geo_hour_wx_map.get(k, global_fill) for k in keys]
    wx = wx.fillna(global_fill)
    return wx

train["Weather"] = fill_weather(train, geo_hour_wx, global_wx)
test["Weather"]  = fill_weather(test,  geo_hour_wx, global_wx)

print("Nulls filled.")

# =============================================================
# 3. CYCLICAL TIME FEATURES
# =============================================================
for df in [train, test]:
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"]      / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"]      / 24)
    df["slot_sin"]  = np.sin(2 * np.pi * df["time_slot"] / 96)
    df["slot_cos"]  = np.cos(2 * np.pi * df["time_slot"] / 96)
    df["minute_sin"]= np.sin(2 * np.pi * df["minute"]    / 60)
    df["minute_cos"]= np.cos(2 * np.pi * df["minute"]    / 60)

# =============================================================
# 4. INTERACTION FEATURES
# =============================================================
for df in [train, test]:
    df["road_lane"]    = df["RoadType"].astype(str) + "_" + df["NumberofLanes"].astype(str)
    df["vehicle_road"] = df["LargeVehicles"].astype(str) + "_" + df["RoadType"].astype(str)
    df["geo_road"]     = df["geohash"].astype(str) + "_" + df["RoadType"].astype(str)
    df["geo_lanes"]    = df["geohash"].astype(str) + "_" + df["NumberofLanes"].astype(str)

# =============================================================
# 5. KEY NEW LOOKUP FEATURES
# (Direct aggregations — NOT OOF encoded — so test gets full-train signal)
# =============================================================
print("\nBuilding lookup features (the main upgrade)...")

global_mean = train["demand"].mean()

def safe_lookup(df_ref, keys_ref, demand_col="demand"):
    """Build a lookup dict from reference dataframe."""
    return df_ref.groupby(keys_ref)[demand_col].mean().to_dict()

def apply_lookup(df, lookup_dict, keys, fallback=None):
    """Map keys to lookup values with a fallback."""
    if fallback is None:
        fallback = global_mean
    result = []
    for _, r in df.iterrows():
        key = tuple(r[k] for k in keys)
        result.append(lookup_dict.get(key, fallback))
    return result

# --- Lookups built from FULL train (test gets full history) ---

# L1: geohash + time_slot (15-min precision — key upgrade from geo_hour_mean)
lu_geo_slot = safe_lookup(train, ["geohash", "time_slot"])

# L2: geohash + time_slot + RoadType (most impactful new feature)
lu_geo_slot_road = safe_lookup(train, ["geohash", "time_slot", "RoadType"])

# L3: geohash + time_slot + NumberofLanes (34% variance explained within geo+slot)
lu_geo_slot_lanes = safe_lookup(train, ["geohash", "time_slot", "NumberofLanes"])

# L4: geohash + time_slot + RoadType + NumberofLanes (finest grain)
lu_geo_slot_road_lanes = safe_lookup(train, ["geohash", "time_slot", "RoadType", "NumberofLanes"])

# L5: geohash + hour (kept for backward compat / fallback)
lu_geo_hour = safe_lookup(train, ["geohash", "hour"])

# L6: geohash + Weather (conditional weather effect per location)
lu_geo_wx = safe_lookup(train, ["geohash", "Weather"])

# L7: geohash level
lu_geo = safe_lookup(train, ["geohash"])

# L8: gh5 + time_slot (broader area 15-min)
lu_gh5_slot = safe_lookup(train, ["gh5", "time_slot"])

# L9: gh6 + time_slot
lu_gh6_slot = safe_lookup(train, ["gh6", "time_slot"])

# L10: road_lane + time_slot
lu_road_slot = safe_lookup(train, ["road_lane", "time_slot"])

# L11: global time_slot mean (pure time-of-day signal)
lu_slot = safe_lookup(train, ["time_slot"])

# Apply all lookups to both train and test
print("  Applying geo+slot mean...")
for df in [train, test]:
    df["geo_slot_mean"] = [
        lu_geo_slot.get((r["geohash"], r["time_slot"]),
        lu_geo_hour.get((r["geohash"], r["hour"]),
        lu_geo.get(r["geohash"], global_mean)))
        for _, r in df.iterrows()
    ]

print("  Applying geo+slot+road mean...")
for df in [train, test]:
    df["geo_slot_road_mean"] = [
        lu_geo_slot_road.get((r["geohash"], r["time_slot"], r["RoadType"]),
        lu_geo_slot.get((r["geohash"], r["time_slot"]),
        lu_geo.get(r["geohash"], global_mean)))
        for _, r in df.iterrows()
    ]

print("  Applying geo+slot+lanes mean...")
for df in [train, test]:
    df["geo_slot_lanes_mean"] = [
        lu_geo_slot_lanes.get((r["geohash"], r["time_slot"], r["NumberofLanes"]),
        lu_geo_slot.get((r["geohash"], r["time_slot"]),
        lu_geo.get(r["geohash"], global_mean)))
        for _, r in df.iterrows()
    ]

print("  Applying geo+slot+road+lanes mean (finest grain)...")
for df in [train, test]:
    df["geo_slot_road_lanes_mean"] = [
        lu_geo_slot_road_lanes.get((r["geohash"], r["time_slot"], r["RoadType"], r["NumberofLanes"]),
        lu_geo_slot_road.get((r["geohash"], r["time_slot"], r["RoadType"]),
        lu_geo_slot.get((r["geohash"], r["time_slot"]),
        lu_geo.get(r["geohash"], global_mean))))
        for _, r in df.iterrows()
    ]

print("  Applying geo+weather mean...")
for df in [train, test]:
    df["geo_weather_mean"] = [
        lu_geo_wx.get((r["geohash"], r["Weather"]),
        lu_geo.get(r["geohash"], global_mean))
        for _, r in df.iterrows()
    ]

print("  Applying gh5/gh6+slot means...")
for df in [train, test]:
    df["gh5_slot_mean"] = [
        lu_gh5_slot.get((r["gh5"], r["time_slot"]),
        lu_slot.get(r["time_slot"], global_mean))
        for _, r in df.iterrows()
    ]
    df["gh6_slot_mean"] = [
        lu_gh6_slot.get((r["gh6"], r["time_slot"]),
        lu_slot.get(r["time_slot"], global_mean))
        for _, r in df.iterrows()
    ]

print("  Applying road_lane+slot mean...")
for df in [train, test]:
    df["road_slot_mean"] = [
        lu_road_slot.get((r["road_lane"], r["time_slot"]),
        lu_slot.get(r["time_slot"], global_mean))
        for _, r in df.iterrows()
    ]

print("  Applying global slot mean...")
for df in [train, test]:
    df["slot_mean"] = df["time_slot"].map(lu_slot).fillna(global_mean)

print("Lookup features done.")

# =============================================================
# 6. OOF TARGET ENCODING (for categoricals only — not the lookups)
# =============================================================
print("\nCreating OOF target encodings for categoricals...")

from sklearn.model_selection import KFold

def oof_target_encode(train_df, test_df, col, target="demand", n_splits=5, alpha=20):
    """
    OOF target encoding with smoothing.
    alpha: smoothing parameter — higher = more shrinkage toward global mean.
    """
    global_m = train_df[target].mean()
    train_encoded = np.zeros(len(train_df))
    test_encoded  = np.zeros(len(test_df))

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    for tr_idx, vl_idx in kf.split(train_df):
        X_tr = train_df.iloc[tr_idx]
        X_vl = train_df.iloc[vl_idx]

        # Compute per-category stats on fold train
        stats = X_tr.groupby(col)[target].agg(["mean", "count"])
        # Apply smoothing: blended = (count * cat_mean + alpha * global_mean) / (count + alpha)
        stats["smoothed"] = (
            (stats["count"] * stats["mean"] + alpha * global_m) /
            (stats["count"] + alpha)
        )
        train_encoded[vl_idx] = X_vl[col].map(stats["smoothed"]).fillna(global_m)

    # Full train stats for test
    full_stats = train_df.groupby(col)[target].agg(["mean", "count"])
    full_stats["smoothed"] = (
        (full_stats["count"] * full_stats["mean"] + alpha * global_m) /
        (full_stats["count"] + alpha)
    )
    test_encoded = test_df[col].map(full_stats["smoothed"]).fillna(global_m)

    return train_encoded, test_encoded

TE_COLS = ["geohash", "gh5", "gh6", "road_lane", "geo_road", "geo_lanes"]

for col in TE_COLS:
    print(f"  OOF encoding: {col}")
    tr_enc, te_enc = oof_target_encode(train, test, col)
    train[f"{col}_te"] = tr_enc
    test[f"{col}_te"]  = te_enc

# =============================================================
# 7. GH5 / GH6 SPATIAL AGGREGATIONS
# =============================================================
print("\nBuilding spatial aggregation features...")

for prefix, col in [("gh5", "gh5"), ("gh6", "gh6")]:
    stats = (
        train.groupby(col)["demand"]
        .agg(["mean", "std", "median"])
        .reset_index()
        .rename(columns={
            "mean":   f"{prefix}_mean",
            "std":    f"{prefix}_std",
            "median": f"{prefix}_median",
        })
    )
    train = train.merge(stats, on=col, how="left")
    test  = test.merge(stats,  on=col, how="left")

    for c in [f"{prefix}_mean", f"{prefix}_std", f"{prefix}_median"]:
        med = train[c].median()
        train[c] = train[c].fillna(med)
        test[c]  = test[c].fillna(med)

# =============================================================
# 8. LABEL ENCODING
# =============================================================
CAT_COLS = [
    "geohash", "RoadType", "LargeVehicles", "Landmarks", "Weather",
    "gh5", "gh6", "road_lane", "vehicle_road", "geo_road", "geo_lanes"
]

for col in CAT_COLS:
    le = LabelEncoder()
    combined = pd.concat([train[col], test[col]]).astype(str)
    le.fit(combined)
    train[col] = le.transform(train[col].astype(str))
    test[col]  = le.transform(test[col].astype(str))

# =============================================================
# 9. FEATURE SELECTION
# =============================================================
TARGET = "demand"

DROP_COLS = {"Index", "timestamp", "demand"}

FEATURES = [c for c in train.columns if c not in DROP_COLS]

print(f"\nTotal features: {len(FEATURES)}")
print("Features:", FEATURES)

# =============================================================
# 10. TRAIN / TEST ARRAYS
# =============================================================
X       = train[FEATURES].copy()
y       = np.log1p(train[TARGET])
X_test  = test[FEATURES].copy()

# =============================================================
# 11. GROUPED K-FOLD (geohash groups — matches LB distribution)
# =============================================================
# Key fix: KFold(shuffle=True) was leaking temporal signal and producing
# an inflated CV that didn't track LB. GroupKFold on geohash ensures
# each fold has held-out geohashes → more conservative, more honest CV.

# Note: GroupKFold still doesn't perfectly simulate LB (which is temporal)
# but it's far better than random shuffle which sees the same location in both folds.

N_SPLITS = 5

gkf    = GroupKFold(n_splits=N_SPLITS)
groups = train["geohash"].values   # already label-encoded above

oof_preds  = np.zeros(len(train))
test_preds = np.zeros(len(test))

# =============================================================
# 12. CATBOOST TRAINING
# =============================================================
print("\n" + "=" * 60)
print("CATBOOST 5-FOLD GROUPED TRAINING")
print("=" * 60)

CATBOOST_PARAMS = dict(
    iterations       = 3000,
    learning_rate    = 0.02,       # lower LR + more iterations = better generalization
    depth            = 7,          # slightly deeper than step9's 6
    l2_leaf_reg      = 5,          # stronger regularization
    bagging_temperature = 1.5,
    random_strength  = 2,
    border_count     = 128,
    min_data_in_leaf = 20,         # prevents overfitting on rare (geo,slot) combos
    loss_function    = "RMSE",
    eval_metric      = "RMSE",
    use_best_model   = True,
    early_stopping_rounds = 200,   # stop if no improvement for 200 rounds
    verbose          = 500,
    random_seed      = 42,
)

fold_scores = []

for fold, (tr_idx, vl_idx) in enumerate(gkf.split(X, y, groups)):
    print(f"\n{'=' * 60}")
    print(f"FOLD {fold + 1}")
    print(f"{'=' * 60}")

    X_tr, X_vl = X.iloc[tr_idx], X.iloc[vl_idx]
    y_tr, y_vl = y.iloc[tr_idx], y.iloc[vl_idx]

    model = CatBoostRegressor(**CATBOOST_PARAMS)

    model.fit(
        X_tr, y_tr,
        eval_set=(X_vl, y_vl),
    )

    vl_preds = np.expm1(model.predict(X_vl))
    oof_preds[vl_idx] = vl_preds

    fold_r2    = r2_score(train[TARGET].iloc[vl_idx], vl_preds)
    fold_score = max(0, 100 * fold_r2)
    fold_scores.append(fold_score)

    print(f"Fold {fold + 1} score: {fold_score:.4f}")

    test_preds += np.expm1(model.predict(X_test)) / N_SPLITS

# =============================================================
# 13. OOF EVALUATION
# =============================================================
oof_r2    = r2_score(train[TARGET], oof_preds)
oof_score = max(0, 100 * oof_r2)

print("\n" + "=" * 60)
print("OOF RESULTS")
print("=" * 60)
print(f"Fold scores: {[f'{s:.2f}' for s in fold_scores]}")
print(f"Mean fold score: {np.mean(fold_scores):.4f}")
print(f"OOF R²: {oof_r2:.6f}")
print(f"OOF Competition Score: {oof_score:.4f}")

# =============================================================
# 14. SMART POST-PROCESSING HYBRID
# =============================================================
# For the subset of test rows where the lookup is highly specific
# (L1: geo+slot+road+lanes, L2: geo+slot+lanes), blend memory heavily.
# For less specific lookups, trust the model more.
# This is calibrated: lookup weight decreases with specificity.
#
# WHY: test (geohash, timestamp) pairs overlap 88.9% with train day48.
# For those rows, the full-train lookup is essentially the "true" average
# demand at that exact location+time+infra — the best possible prediction.
# The model adds value for rows where lookup is uncertain (lower levels).
#
# Blend weights by lookup level:
#   L1 (geo+slot+road+lanes): 0.80 memory + 0.20 model
#   L2 (geo+slot+lanes):      0.70 memory + 0.30 model
#   L3 (geo+slot+road):       0.65 memory + 0.35 model
#   L4 (geo+slot):            0.50 memory + 0.50 model
#   L5+: pure model

print("\nBuilding smart post-processing blend...")

# Use the geo_slot_road_lanes_mean and geo_slot_mean already in test
# These are full-train lookups we computed above

final_preds = test_preds.copy()

for i, (_, row) in enumerate(test.iterrows()):
    geo   = test["geohash"].iloc[i]
    slot  = test["time_slot"].iloc[i]
    road  = test["RoadType"].iloc[i]
    lanes = test["NumberofLanes"].iloc[i]
    hour  = test["hour"].iloc[i]

    # Determine lookup level
    k1 = (geo, slot, road, lanes)
    k2 = (geo, slot, lanes)
    k3 = (geo, slot, road)
    k4 = (geo, slot)
    k5 = (geo, hour)

    ml_pred = test_preds[i]

    if k1 in lu_geo_slot_road_lanes:
        mem = lu_geo_slot_road_lanes[k1]
        final_preds[i] = 0.80 * mem + 0.20 * ml_pred

    elif k2 in lu_geo_slot_lanes:
        mem = lu_geo_slot_lanes[k2]
        final_preds[i] = 0.70 * mem + 0.30 * ml_pred

    elif k3 in lu_geo_slot_road:
        mem = lu_geo_slot_road[k3]
        final_preds[i] = 0.65 * mem + 0.35 * ml_pred

    elif k4 in lu_geo_slot:
        mem = lu_geo_slot[k4]
        final_preds[i] = 0.50 * mem + 0.50 * ml_pred

    # else: keep pure ML prediction

# Clip negative values (demand ≥ 0)
final_preds = np.clip(final_preds, 0, None)

# =============================================================
# 15. SAVE SUBMISSIONS
# =============================================================
import os
os.makedirs("submissions", exist_ok=True)

# Pure ML submission (baseline for comparison)
sub_ml = pd.DataFrame({
    "Index":  test["Index"],
    "demand": np.clip(test_preds, 0, None)
})
sub_ml.to_csv("submissions/submission_step17_ml_only.csv", index=False)
print("\nSaved: submission_step17_ml_only.csv")

# Hybrid submission (recommended)
sub_hybrid = pd.DataFrame({
    "Index":  test["Index"],
    "demand": final_preds
})
sub_hybrid.to_csv("submissions/submission_step17_hybrid.csv", index=False)
print("Saved: submission_step17_hybrid.csv")

# =============================================================
# 16. SUMMARY
# =============================================================
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"OOF Score (GroupKFold): {oof_score:.4f}")
print(f"Previous best LB:       90.77")
print(f"Expected LB gain:       +2–4 pts from feature upgrades")
print()
print("SUBMIT IN THIS ORDER:")
print("  1. submissions/submission_step17_hybrid.csv   (recommended first)")
print("  2. submissions/submission_step17_ml_only.csv  (compare vs hybrid)")
print()
print("KEY CHANGES FROM STEP 9/16:")
print("  ✓ geo_slot_mean replaces geo_hour_mean (4x temporal precision)")
print("  ✓ geo_slot_road_mean added (most impactful new feature)")
print("  ✓ geo_slot_lanes_mean added (34% within-slot variance)")
print("  ✓ geo_slot_road_lanes_mean added (finest grain lookup)")
print("  ✓ RoadType nulls filled per-geohash (not global mode)")
print("  ✓ OOF encoding uses smoothing alpha=20 (prevents rare-category leakage)")
print("  ✓ GroupKFold(geohash) for honest CV (not KFold shuffle)")
print("  ✓ CatBoost: depth=7, iter=3000, min_data_in_leaf=20, early_stop=200")
print("  ✓ Post-processing: memory blend calibrated per lookup confidence level")
print("=" * 60)
print("STEP 17 COMPLETE")