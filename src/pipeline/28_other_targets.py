"""27. Other definitions of success

## 27. Other definitions of success
**Question:** how much does the result depend on how we define "success"?
Rows with a **payback** threshold are our question with a different multiplier; rows with a **box office** threshold are a *different, easier* question (how big the film is, not whether it made money). Compare the gain over the baseline, not the accuracy itself.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
rows = []
for name, t in {"payback ≥ 1.5×": df["ratio"] >= 1.5, "payback ≥ 2.0×": df["ratio"] >= 2.0,
                "payback ≥ 2.5× (our task)": df["ratio"] >= 2.5, "payback ≥ 3.0×": df["ratio"] >= 3.0,
                "box office ≥ $10M": df["revenue"] >= 1e7, "box office ≥ $50M": df["revenue"] >= 5e7,
                "box office ≥ $100M": df["revenue"] >= 1e8}.items():
    t = t.astype(int).values
    r = cross_validate(LR(C_best), X_best, t, cv=CV15, scoring=["accuracy", "roc_auc"], n_jobs=-1)
    base = max(t.mean(), 1 - t.mean())
    rows.append({"success means": name, "baseline": base, "accuracy": r["test_accuracy"].mean(),
                 "gain over baseline": r["test_accuracy"].mean() - base, "ROC AUC": r["test_roc_auc"].mean()})
print(pd.DataFrame(rows).set_index("success means").round(3).to_string())
