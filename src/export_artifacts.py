"""Export the final tables, the feature table and the model for the interactive demo.

Runs as the last step of src/run_pipeline.py and uses the objects the earlier steps made:
df (cleaned films with features), X_all (57 candidate features), X_best (37 final features),
best (final Logistic Regression, C chosen by GridSearchCV), tr_idx / te_idx (the 80/20 split),
p_te (test probabilities), p_future (2023–2026 probabilities), algo_table, tw and results.
"""
import json
import re
from sklearn.metrics import confusion_matrix

# 1. Final feature table (one row per film)
meta = ["title", "url", "release_date", "release_year", "budget", "revenue", "ratio", "hit", "verified"]
table = pd.concat([df[meta], X_all], axis=1)
table.to_csv("data/processed/films_features.csv", index=False)
print("data/processed/films_features.csv:", table.shape)

# 2. Result tables as CSV
results.round(4).to_csv("results/part1_model_comparison.csv")
algo_table.round(4).to_csv("results/part2_algorithms.csv")
tw.round(4).to_csv("results/part2_time_windows.csv")
pd.DataFrame(funnel, columns=["step", "films_left"]).to_csv("results/cleaning_funnel.csv", index=False)

# 3. The final model, exported as plain numbers for the browser
scaler, clf = best[0], best[-1]
feats = list(X_best.columns)
pred_te = (p_te >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(yte, pred_te).ravel()
past_mask = (df["release_date"] < "2023-01-01").values
y_future = y_arr[~past_mask]

def metrics(y_true, p):
    pr = (p >= 0.5).astype(int)
    return {"accuracy": round(float(accuracy_score(y_true, pr)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
            "precision": round(float(precision_score(y_true, pr)), 4),
            "recall": round(float(recall_score(y_true, pr)), 4),
            "f1": round(float(f1_score(y_true, pr)), 4),
            "baseline": round(float(max(y_true.mean(), 1 - y_true.mean())), 4),
            "n": int(len(y_true))}

thresholds = []
for t in [0.29, 0.39, 0.5, 0.69]:
    pr = (p_te >= t).astype(int)
    thresholds.append({"threshold": t, "accuracy": round(float(accuracy_score(yte, pr)), 3),
                       "precision": round(float(precision_score(yte, pr, zero_division=0)), 3),
                       "recall": round(float(recall_score(yte, pr)), 3)})

confidence = []
for c in [0.5, 0.6, 0.65, 0.7, 0.75, 0.8]:
    sure = (p_te >= c) | (p_te <= 1 - c)
    yy = yte[sure]
    confidence.append({"confidence": c, "share_answered": round(float(sure.mean()), 3),
                       "accuracy": round(float(accuracy_score(yy, p_te[sure] >= 0.5)), 3),
                       "baseline_same_films": round(float(max(yy.mean(), 1 - yy.mean())), 3)})

def film_row(i):
    r = df.iloc[i]
    return {"title": str(r["title"]), "year": int(r["release_year"]), "budget": float(r["budget"]),
            "revenue": float(r["revenue"]), "ratio": round(float(r["ratio"]), 2), "hit": int(r["hit"]),
            "x": {f: float(X_best.iloc[i][f]) for f in feats}}

example_titles = ["Lucy (2014 film)", "Madame Web (film)", "Doctor Sleep (2019 film)", "I, Tonya",
                  "The Beekeeper (2024 film)"]
examples = [film_row(int(df.index[df["title"] == t][0])) for t in example_titles if (df["title"] == t).any()]
te_df = df.iloc[te_idx].assign(p=p_te, y=yte)
for idx in list(te_df[te_df["y"] == 1].nlargest(3, "p").index) + list(te_df[te_df["y"] == 0].nsmallest(3, "p").index):
    examples.append(film_row(int(df.index.get_loc(idx))))

model = {
    "features": feats,
    "mean": [round(float(v), 6) for v in scaler.mean_],
    "scale": [round(float(v), 6) for v in scaler.scale_],
    "coef": [round(float(v), 6) for v in clf.coef_[0]],
    "intercept": round(float(clf.intercept_[0]), 6),
    "C": float(C_best),
    "medians": {f: float(X_best[f].median()) for f in feats},
    "quantiles": {f: [float(q) for q in X_best[f].quantile([0.1, 0.25, 0.5, 0.75, 0.9])] for f in feats},
    "metrics": {"random_test": metrics(yte, p_te), "future_2023_2026": metrics(y_future, p_future)},
    "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    "thresholds": thresholds,
    "confidence": confidence,
    "funnel": [[s, int(n)] for s, n in funnel],
    "cv_auc_part1": {k: round(float(v), 3) for k, v in results["CV AUC"].items()},
    "auc_part2": {k: round(float(v), 3) for k, v in algo_table["ROC AUC"].items()},
    "time_windows": tw.reset_index().round(3).to_dict("records"),
    "examples": examples,
    "hit_share": round(float(y_arr.mean()), 4),
    "n_films": int(len(df)),
}
json.dump(model, open("web/model.json", "w"), indent=1)
print("web/model.json:", len(feats), "features,", len(examples), "example films")
print("Random test:", model["metrics"]["random_test"])
print("Future test:", model["metrics"]["future_2023_2026"])

# Test-set films for the "check a real film" search in the web demo
films = []
for i, p in zip(te_idx, p_te):
    r = df.iloc[i]
    films.append({"t": re.sub(r" \((\d{4} )?(American )?film\)$", "", r["title"]), "y": int(r["release_year"]),
                  "b": float(r["budget"]), "r": float(r["revenue"]), "h": int(r["hit"]),
                  "x": [round(float(v), 4) for v in X_best.iloc[i].values]})
films.sort(key=lambda f: f["t"].lower())
json.dump(films, open("web/films.json", "w"), separators=(",", ":"))
print("web/films.json:", len(films), "test films")
