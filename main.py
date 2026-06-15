import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

# =====================================================
# LOAD DATA
# =====================================================

print("Loading data...")

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

print("Train Shape:", train.shape)
print("Test Shape :", test.shape)

# =====================================================
# TIME FEATURES
# =====================================================

def add_time_features(df):

    # convert to string just in case
    df["timestamp"] = df["timestamp"].astype(str)

    # split timestamp
    parts = df["timestamp"].str.split(":", expand=True)

    print(parts.head())

    df["hour"] = pd.to_numeric(
        parts[0],
        errors="coerce"
    )

    df["minute"] = pd.to_numeric(
        parts[1],
        errors="coerce"
    )

    print("Missing hours:", df["hour"].isna().sum())
    print("Missing minutes:", df["minute"].isna().sum())

    df["hour"] = df["hour"].fillna(0)
    df["minute"] = df["minute"].fillna(0)

    df["minutes_of_day"] = (
        df["hour"] * 60 +
        df["minute"]
    )

    df["sin_time"] = np.sin(
        2 * np.pi * df["minutes_of_day"] / 1440
    )

    df["cos_time"] = np.cos(
        2 * np.pi * df["minutes_of_day"] / 1440
    )

    return df


train = add_time_features(train)
test = add_time_features(test)

# =====================================================
# GEOHASH STATS
# =====================================================

print("Creating geohash statistics...")

geo_stats = train.groupby("geohash")["demand"].agg(
    ["mean", "median", "std", "max", "min"]
).reset_index()

geo_stats.columns = [
    "geohash",
    "geo_mean",
    "geo_median",
    "geo_std",
    "geo_max",
    "geo_min"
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

# =====================================================
# WEATHER STATS
# =====================================================

weather_mean = train.groupby(
    "Weather"
)["demand"].mean()

train["weather_mean"] = train["Weather"].map(
    weather_mean
)

test["weather_mean"] = test["Weather"].map(
    weather_mean
)

# =====================================================
# ROAD STATS
# =====================================================

road_mean = train.groupby(
    "RoadType"
)["demand"].mean()

train["road_mean"] = train["RoadType"].map(
    road_mean
)

test["road_mean"] = test["RoadType"].map(
    road_mean
)

# =====================================================
# DAY 48 SAME-TIME FEATURE
# =====================================================

print("Creating same-time Day48 feature...")

day48 = train[
    train["day"] == 48
][
    ["geohash", "timestamp", "demand"]
].copy()

day48.rename(
    columns={
        "demand": "same_time_day48"
    },
    inplace=True
)

train = train.merge(
    day48,
    on=["geohash", "timestamp"],
    how="left"
)

test = test.merge(
    day48,
    on=["geohash", "timestamp"],
    how="left"
)

# =====================================================
# GEOHASH + TIMESTAMP MEAN
# =====================================================

print("Creating geohash-time statistics...")

geo_time = train.groupby(
    ["geohash", "timestamp"]
)["demand"].mean().reset_index()

geo_time.rename(
    columns={
        "demand": "geo_time_mean"
    },
    inplace=True
)

train = train.merge(
    geo_time,
    on=["geohash", "timestamp"],
    how="left"
)

test = test.merge(
    geo_time,
    on=["geohash", "timestamp"],
    how="left"
)

# =====================================================
# FILL MISSING VALUES
# =====================================================

for df in [train, test]:

    for col in df.columns:

        if pd.api.types.is_numeric_dtype(df[col]):

            df[col] = df[col].fillna(
                df[col].median()
            )

        else:

            df[col] = df[col].fillna(
                "Unknown"
            )

# =====================================================
# FEATURES
# =====================================================

FEATURES = [

    "geohash",

    "RoadType",

    "NumberofLanes",

    "LargeVehicles",

    "Landmarks",

    "Temperature",

    "Weather",

    "hour",
    "minute",
    "minutes_of_day",

    "sin_time",
    "cos_time",

    "geo_mean",
    "geo_median",
    "geo_std",
    "geo_max",
    "geo_min",

    "weather_mean",
    "road_mean",

    "same_time_day48",

    "geo_time_mean"
]

TARGET = "demand"

# =====================================================
# CATEGORICAL FEATURES
# =====================================================

cat_cols = [
    "geohash",
    "RoadType",
    "LargeVehicles",
    "Landmarks",
    "Weather"
]

for col in cat_cols:

    train[col] = train[col].astype(str)

    test[col] = test[col].astype(str)

# =====================================================
# TRAIN CATBOOST
# =====================================================

print("\nTraining CatBoost...\n")

cat_features = [
    FEATURES.index(col)
    for col in cat_cols
]

cat_model = CatBoostRegressor(
    iterations=3000,
    depth=10,
    learning_rate=0.03,
    loss_function="RMSE",
    random_seed=42,
    verbose=200
)

cat_model.fit(
    train[FEATURES],
    train[TARGET],
    cat_features=cat_features
)

cat_pred = cat_model.predict(
    test[FEATURES]
)

# =====================================================
# TRAIN LIGHTGBM
# =====================================================

print("\nTraining LightGBM...\n")

train_lgb = train.copy()
test_lgb = test.copy()

for col in cat_cols:

    train_lgb[col] = (
        train_lgb[col]
        .astype("category")
    )

    test_lgb[col] = (
        test_lgb[col]
        .astype("category")
    )

lgb_model = LGBMRegressor(
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=255,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

lgb_model.fit(
    train_lgb[FEATURES],
    train_lgb[TARGET]
)

lgb_pred = lgb_model.predict(
    test_lgb[FEATURES]
)

# =====================================================
# BLEND
# =====================================================

print("Blending predictions...")

pred = (
    0.6 * cat_pred +
    0.4 * lgb_pred
)

pred = np.maximum(pred, 0)

# =====================================================
# SAVE SUBMISSION
# =====================================================

submission = pd.DataFrame({
    "Index": test["Index"],
    "demand": pred
})

submission.to_csv(
    "submission.csv",
    index=False
)

print("\nSUCCESS!")
print("submission.csv created")
print(submission.head())

print(train["timestamp"].head(10).tolist())