# Model Notes

## Default algorithm

The application uses a local scikit-learn pipeline:

- StandardScaler
- RandomForestClassifier
- 280 trees
- Maximum depth: 9
- Minimum leaf size: 3
- Balanced class weights
- Fixed random state for reproducibility

## Output

The model produces a probability for the high-risk class. The dashboard converts that probability into a 0–100 risk score.

Risk bands:

- Critical: 80–100
- High: 60–79
- Moderate: 35–59
- Low: 0–34

These thresholds are operational screening conventions. Real deployments should calibrate them using validated local historical outcomes and professional fire-safety review.

## Limitations

The model does not predict the exact time, location, cause, severity, or legal responsibility of a fire. It is intended only to prioritize human review.
