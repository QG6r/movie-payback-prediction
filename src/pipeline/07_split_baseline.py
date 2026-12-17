"""6. Train / test split and baseline

## 6. Train / test split and baseline
- **80% train / 20% test**, stratified so both parts have the same share of hits.
- **Baseline:** always answer "not a hit". Any useful model must beat it.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
X, y = df[FEATURES], df["hit"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
baseline_acc = (y_test == 0).mean()
print(f"Train: {len(X_train)} films | Test: {len(X_test)} films | share of hits: {y.mean():.3f}")
print(f"Baseline accuracy (always 'not hit'): {baseline_acc:.3f}")
