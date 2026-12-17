"""11. Confident predictions

## 11. Confident predictions
The model gives a **probability** of a hit. When the probability is close to 0 or 1, the model is confident; around 0.5 it is unsure. If we only trust the confident answers, accuracy goes up, but we answer for fewer films.

For a fair comparison, the table also shows the baseline ("always not hit") **on the same films**.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
rows = []
for c in [0.5, 0.6, 0.65, 0.7, 0.75]:
    sure = (proba >= c) | (proba <= 1 - c)          # confident answers only
    yy = y_test[sure].values
    rows.append({"confidence ≥": c, "films answered": f"{sure.mean():.0%}",
                 "accuracy": accuracy_score(yy, proba[sure] >= 0.5),
                 "baseline on same films": max(yy.mean(), 1 - yy.mean())})
print(pd.DataFrame(rows).round(3).to_string(index=False))
