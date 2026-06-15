# Flipkart GRiD 2.0 - Traffic Demand Prediction

## Team Name
BugHunters

## Problem Statement

Predict traffic demand for unseen geohash and timestamp combinations.

Evaluation Metric:

Score = max(0, 100 × R²)

---

## Solution Overview

The final solution uses:

1. Spatial aggregation features
2. Geohash-based target encoding
3. Region-specific CatBoost models
4. Cross-validated out-of-fold encodings

The model predicts traffic demand using location, temporal, and road-network information.

---

## Key Features

### Spatial Features

- gh5_mean
- gh5_std
- gh5_median
- gh5_count

- gh6_mean
- gh6_std
- gh6_median
- gh6_count

- gh5_hour_mean
- gh5_hour_std

- gh5_road_mean
- gh5_road_std

- gh5_lane_mean

---

### Temporal Features

- hour
- minute
- time_slot

---

### Encodings

- geohash target encoding
- gh5 target encoding
- gh6 target encoding

---

## Final Leaderboard Score

90.77291

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- CatBoost
- LightGBM