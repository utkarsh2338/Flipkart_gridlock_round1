# =========================================================
# STEP 1: ENVIRONMENT SETUP + DATA LOADING + BASIC EDA
# Flipkart GRiD 2.0 - Traffic Demand Prediction
# =========================================================

# =========================
# IMPORTS
# =========================
import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# =========================
# DISPLAY SETTINGS
# =========================
pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 1000)

# =========================
# FILE PATHS
# =========================
TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"

# =========================
# LOAD DATA
# =========================
print("=" * 60)
print("LOADING DATA")
print("=" * 60)

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

print(f"Train Shape: {train.shape}")
print(f"Test Shape : {test.shape}")

# =========================
# PREVIEW DATA
# =========================
print("\nTRAIN HEAD")
print(train.head())

print("\nTEST HEAD")
print(test.head())

# =========================
# COLUMN INFO
# =========================
print("\n" + "=" * 60)
print("COLUMN INFO")
print("=" * 60)

print("\nTrain dtypes:")
print(train.dtypes)

# =========================
# MISSING VALUES
# =========================
print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

train_nulls = train.isnull().sum()
test_nulls = test.isnull().sum()

missing_df = pd.DataFrame({
    "train_missing": train_nulls,
    "test_missing": test_nulls
})

missing_df["train_missing_pct"] = (
    missing_df["train_missing"] / len(train)
) * 100

missing_df["test_missing_pct"] = (
    missing_df["test_missing"] / len(test)
) * 100

print(missing_df[missing_df["train_missing"] > 0])

# =========================
# UNIQUE VALUES
# =========================
print("\n" + "=" * 60)
print("UNIQUE VALUES")
print("=" * 60)

for col in train.columns:
    print(f"\n{col}")
    print(f"Unique Count: {train[col].nunique()}")

    if train[col].nunique() <= 10:
        print(train[col].value_counts(dropna=False))

# =========================
# TARGET ANALYSIS
# =========================
print("\n" + "=" * 60)
print("TARGET ANALYSIS")
print("=" * 60)

print(train["demand"].describe())

skewness = train["demand"].skew()
print(f"\nDemand Skewness: {skewness:.4f}")

# =========================
# TARGET DISTRIBUTION
# =========================
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.histplot(train["demand"], bins=50)
plt.title("Original Demand Distribution")

plt.subplot(1, 2, 2)
sns.histplot(np.log1p(train["demand"]), bins=50)
plt.title("Log1p Demand Distribution")

plt.tight_layout()
plt.show()

# =========================
# ROADTYPE VS DEMAND
# =========================
print("\n" + "=" * 60)
print("ROADTYPE VS DEMAND")
print("=" * 60)

road_stats = train.groupby("RoadType")["demand"].agg(
    ["mean", "median", "count"]
)

print(road_stats)

plt.figure(figsize=(8, 5))
sns.boxplot(data=train, x="RoadType", y="demand")
plt.title("Demand by RoadType")
plt.show()

# =========================
# LANES VS DEMAND
# =========================
print("\n" + "=" * 60)
print("NUMBER OF LANES VS DEMAND")
print("=" * 60)

lane_stats = train.groupby("NumberofLanes")["demand"].mean()

print(lane_stats)

plt.figure(figsize=(8, 5))
sns.barplot(
    x=lane_stats.index,
    y=lane_stats.values
)

plt.title("Average Demand by Number of Lanes")
plt.xlabel("Number of Lanes")
plt.ylabel("Mean Demand")

plt.show()

# =========================
# WEATHER VS DEMAND
# =========================
print("\n" + "=" * 60)
print("WEATHER VS DEMAND")
print("=" * 60)

weather_stats = train.groupby("Weather")["demand"].mean()

print(weather_stats)

# =========================
# TIMESTAMP PROCESSING
# =========================
print("\n" + "=" * 60)
print("TIMESTAMP FEATURE EXTRACTION")
print("=" * 60)

def process_timestamp(df):
    split_time = df["timestamp"].str.split(":", expand=True)

    df["hour"] = split_time[0].astype(int)
    df["minute"] = split_time[1].astype(int)

    # 96 total 15-min slots in a day
    df["time_slot"] = (
        df["hour"] * 4
        + (df["minute"] // 15)
    )

    return df

train = process_timestamp(train)
test = process_timestamp(test)

print(train[["timestamp", "hour", "minute", "time_slot"]].head())

print("\nUnique Time Slots:")
print(train["time_slot"].nunique())

# =========================
# DUPLICATE CHECK
# =========================
print("\n" + "=" * 60)
print("DUPLICATE CHECK")
print("=" * 60)

dup_count = train.duplicated(
    subset=["geohash", "timestamp"]
).sum()

print(f"Duplicate geohash+timestamp rows: {dup_count}")

# =========================
# GEOHASH ANALYSIS
# =========================
print("\n" + "=" * 60)
print("GEOHASH ANALYSIS")
print("=" * 60)

print(f"Unique geohashes: {train['geohash'].nunique()}")

# train geohash prefixes
train["gh5"] = train["geohash"].str[:5]
train["gh6"] = train["geohash"].str[:6]

# test geohash prefixes
test["gh5"] = test["geohash"].str[:5]
test["gh6"] = test["geohash"].str[:6]

print(f"Unique gh5 zones: {train['gh5'].nunique()}")
print(f"Unique gh6 zones: {train['gh6'].nunique()}")

# =========================
# SAVE CLEAN INTERMEDIATE FILES
# =========================
train.to_csv("train_step1_processed.csv", index=False)
test.to_csv("test_step1_processed.csv", index=False)

print("\nSaved:")
print(" - train_step1_processed.csv")
print(" - test_step1_processed.csv")

# =========================
# FINAL SUMMARY
# =========================
print("\n" + "=" * 60)
print("STEP 1 COMPLETE")
print("=" * 60)

print("""
Key findings you should observe:

1. demand is heavily right-skewed
   -> we will use log1p(target)

2. RoadType is extremely predictive
   -> Highway demand much higher

3. NumberofLanes strongly affects demand
   -> 4-5 lanes much higher

4. Weather is weak
   -> likely low importance later

5. geohash is high-cardinality
   -> target encoding needed later

6. duplicates exist
   -> we will aggregate them in Step 3
""")