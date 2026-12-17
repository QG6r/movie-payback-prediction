"""15. Improved feature set

## 15. Improved feature set
**Question:** does the model get better with the new release/team features and without the useless ones?
**How:** compare three feature sets with Logistic Regression.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
rows = []
for name, Xs in [("Part 1 core set", X[FEATURES]), ("all 57 candidates", X_all), ("improved set (core + 7 new)", X_best)]:
    rows.append({"feature set": name, "features": Xs.shape[1], **cv_eval(LR(), Xs)})
print("Logistic Regression, 15 runs, baseline accuracy 0.602")
print(pd.DataFrame(rows).set_index("feature set").round(3).to_string())
