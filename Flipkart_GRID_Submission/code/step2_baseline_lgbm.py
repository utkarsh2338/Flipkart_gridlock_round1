# =========================================================
# STEP 2: BASELINE LIGHTGBM
# Proper Temporal Validation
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

# =========================
# LOAD DATA
# =========================
train = pd.read_csv("train_step1_processed.csv")
test = pd.read_csv("test_step1_processed.csv")

print("=" * 60)
print("DATA LOADED")
print("=" * 60)

print(train.shape)
print(test.shape)

# =========================
# MISSING VALUE HANDLING
# Simple baseline filling
# =========================

# categorical fills
cat_fill_cols = [
    "RoadType",
    "Weather"
]

for col in cat_fill_cols:
    train[col] = train[col].fillna("Missing")
    test[col] = test[col].fillna("Missing")

# temperature fill
temp_median = train["Temperature"].median()

train["Temperature"] = train["Temperature"].fillna(temp_median)
test["Temperature"] = test["Temperature"].fillna(temp_median)

# =========================
# LABEL ENCODING
# =========================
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

    train[col] = le.transform(train[col].astype(str))
    test[col] = le.transform(test[col].astype(str))

print("\nCategorical encoding complete.")

# =========================
# FEATURES
# =========================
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

print("\nFeatures Used:")
print(FEATURES)

# =========================
# TEMPORAL SPLIT
# =========================

train_df = train[train["day"] == 48].copy()
valid_df = train[train["day"] == 49].copy()

print("\nTrain Split Shape:", train_df.shape)
print("Valid Split Shape:", valid_df.shape)

# =========================
# LOG TRANSFORM TARGET
# =========================
y_train = np.log1p(train_df[TARGET])
y_valid = np.log1p(valid_df[TARGET])

X_train = train_df[FEATURES]
X_valid = valid_df[FEATURES]

X_test = test[FEATURES]

# =========================
# LIGHTGBM MODEL
# =========================
model = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=2000,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# =========================
# TRAIN
# =========================
print("\nTraining LightGBM...")

model.fit(
    X_train,
    y_train,
    eval_set=[(X_valid, y_valid)],
    eval_metric="rmse",
    callbacks=[
        lgb.early_stopping(100),
        lgb.log_evaluation(100)
    ]
)

# =========================
# VALIDATION PREDICTIONS
# =========================
valid_preds_log = model.predict(X_valid)

valid_preds = np.expm1(valid_preds_log)

# avoid negatives
valid_preds = np.clip(valid_preds, 0, None)

# =========================
# EVALUATION
# =========================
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

# =========================
# FEATURE IMPORTANCE
# =========================
importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTop Features:")
print(importance_df.head(15))

# =========================
# TEST PREDICTIONS
# =========================
test_preds_log = model.predict(X_test)

test_preds = np.expm1(test_preds_log)

test_preds = np.clip(test_preds, 0, None)

# =========================
# SUBMISSION FILE
# =========================
submission = pd.DataFrame({
    "Index": test["Index"],
    "demand": test_preds
})

submission.to_csv(
    "submission_step2_baseline.csv",
    index=False
)

print("\nSubmission saved:")
print("submission_step2_baseline.csv")

print("\nSubmission Shape:")
print(submission.shape)

print("\nFirst 5 Predictions:")
print(submission.head())

print("\nSTEP 2 COMPLETE")