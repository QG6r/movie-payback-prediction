"""14. Which features really help? (feature ablation)

## 14. Which features really help? (feature ablation)
**Question:** which groups of features does the model actually use?
**How:** remove one group at a time and see how much ROC AUC drops. A big drop = the group is important; no drop = the group is useless. We test all 57 candidate features.

⏱ ≈ 1 min

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
from sklearn.metrics import roc_auc_score as _auc
groups = {
    "money and date": ["log_budget", "runtime", "release_year", "month", "is_summer", "is_holiday", "covid_period",
                       "budget_per_minute", "budget_vs_year"],
    "genre": [c for c in X_all if c.startswith("genre_")],
    "type of film (sequel, book…)": ["is_sequel", "based_on_book", "based_on_comic", "based_on_game", "true_story", "is_remake"],
    "history (director, studio, cast)": ["director_hit_rate", "studio_prior_n", "studio_hit_rate", "cast_max_prior_n",
                                         "cast_hit_rate", "cast_prior_n", "director_prior_n"],
    "production (studios, countries, language)": ["n_companies", "n_countries", "is_english", "major_studio"],
    "competition (films released same week)": ["competitors"],
    "NEW: release info (festival, gap, dates)": ["festival_premiere", "premiere_gap", "n_release_dates", "limited"],
    "NEW: team (producers, writers, crew)": ["n_producers", "n_writers", "n_stars", "composer_prior_n", "dop_prior_n",
                                            "editor_prior_n", "producer_prior_n"],
}
allc = list(X_all.columns)
aucs = lambda cols: cross_val_score(LR(), X_all[cols], y_arr, cv=CV15, scoring="roc_auc", n_jobs=-1)
full = aucs(allc)
rows = [{"group": g, "features": len(c), "AUC drop without it": (full - aucs([x for x in allc if x not in c])).mean()}
        for g, c in groups.items()]
print(f"All {len(allc)} features: ROC AUC {full.mean():.3f}\n")
print(pd.DataFrame(rows).set_index("group").sort_values("AUC drop without it", ascending=False).round(4).to_string())

print("\nDuplicates (correlation > 0.7):")
cm = X_all.corr()
for i, a in enumerate(allc):
    for b in allc[i + 1:]:
        if abs(cm.loc[a, b]) > 0.7:
            print(f"  {a} — {b}: {cm.loc[a, b]:+.2f}")

single = pd.Series({c: (full - aucs([x for x in allc if x != c])).mean() for c in allc}).sort_values(ascending=False)
print("\nMost useful single features:", single.head(8).round(4).to_dict())
removed = [c for c in allc if c not in X_best.columns]
print(f"Removed for the improved set ({len(removed)}): duplicates, the production and competition groups, "
      f"and features with ~zero contribution:\n{removed}")
