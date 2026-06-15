# Flipkart GRiD 2.0 — Traffic Demand Prediction

## Problem
Predict traffic demand for geohash + timestamp combinations.

## Our Approach
- LightGBM baseline
- Geohash target encoding
- Temporal feature engineering
- Ensemble learning
- Leakage-safe validation

## Key Features
- geo_hour_mean
- cyclical time encoding
- interaction features
- target encoding

## Validation Strategy
Temporal split:
Train = day 48
Validation = day 49

## Final Score
Public LB: XX.XX

## Dashboard
[Live Vercel Link]

## Tech Stack
Python, LightGBM, XGBoost, CatBoost, Next.js, Recharts