# Model Card

## Model

CatBoost Regressor

## Objective

Predict traffic demand.

## Inputs

- geohash
- timestamp
- RoadType
- NumberofLanes
- LargeVehicles
- Landmarks
- Temperature
- Weather

## Feature Engineering

Spatial aggregation and target encoding.

## Output

Predicted demand value.

## Final Score

90.77291

## Limitations

Performance depends heavily on geospatial consistency between train and test regions.