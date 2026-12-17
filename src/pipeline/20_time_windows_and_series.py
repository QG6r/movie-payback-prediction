"""19. Does the model work in every period? (validation over time)

## 19. Does the model work in every period? (validation over time)
**Question:** is the model stable over the years, and does it work for new film series?
**How 1 — expanding window:** train on all films before year Y, test on the next two years; repeat for 2010–2026.
**How 2 — grouped by series:** films of the same series are always kept together (all in train or all in test).

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
from sklearn.model_selection import StratifiedGroupKFold
years = df["release_date"].dt.year.values
rows = []
for a, b in [(2010, 2011), (2012, 2013), (2014, 2015), (2016, 2017), (2018, 2019), (2020, 2021), (2022, 2023), (2024, 2026)]:
    tr, te = years < a, (years >= a) & (years <= b)
    p = LR().fit(X_best[tr], y_arr[tr]).predict_proba(X_best[te])[:, 1]
    rows.append({"test years": f"{a}–{b}", "films": te.sum(), "baseline": max(y_arr[te].mean(), 1 - y_arr[te].mean()),
                 "accuracy": accuracy_score(y_arr[te], p >= 0.5), "ROC AUC": roc_auc_score(y_arr[te], p)})
tw = pd.DataFrame(rows).set_index("test years")
print(tw.round(3).to_string())
print("Average:", tw[["baseline", "accuracy", "ROC AUC"]].mean().round(3).to_dict())

groups_series = [series_categories(s)[0] if series_categories(s) else f"film_{i}"
                 for i, s in enumerate(df["categories"].fillna(""))]
r = cross_validate(LR(), X_best, y_arr, cv=StratifiedGroupKFold(5, shuffle=True, random_state=42),
                   groups=groups_series, scoring=["accuracy", "roc_auc"])
print(f"\nGrouped by series: accuracy {r['test_accuracy'].mean():.3f}, ROC AUC {r['test_roc_auc'].mean():.3f}")
