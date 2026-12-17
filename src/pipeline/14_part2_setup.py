"""Part 2. Experiments to improve the model

# Part 2. Experiments to improve the model
Part 1 built a working model. In Part 2 we test **everything that could make it better or show that it is reliable**. Each section answers one question.

To compare ideas fairly, every experiment uses **cross-validation repeated 15 times** (5 folds × 3 repeats) and reports the average. Differences smaller than about **0.01** are just noise.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, cross_val_predict
CV15 = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)   # 15 runs
y_arr = df["hit"].values

def LR(C=0.03, **kw):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, **kw))

def cv_eval(model, X_, y_=None):
    """Average accuracy, ROC AUC, PR AUC and Brier score over the 15 runs."""
    y_ = y_arr if y_ is None else y_
    r = cross_validate(model, X_, y_, cv=CV15, n_jobs=-1, scoring={"accuracy": "accuracy", "roc_auc": "roc_auc",
                       "pr_auc": "average_precision", "brier": "neg_brier_score"})
    return {"accuracy": r["test_accuracy"].mean(), "± acc": r["test_accuracy"].std(),
            "ROC AUC": r["test_roc_auc"].mean(), "PR AUC": r["test_pr_auc"].mean(), "Brier": -r["test_brier"].mean()}

def count_items(v):
    return len([x for x in v.split("|") if x.strip()]) if isinstance(v, str) else 0

def col(*names):                       # first non-empty value among several infobox fields
    out = pd.Series(np.nan, index=df.index, dtype=object)
    for n in names:
        if n in df:
            out = out.where(out.notna(), df[n])
    return out

ext = pd.DataFrame(index=df.index)
# (a) other candidate features we also tried
ext["budget_per_minute"] = np.log10(df["budget"] / df["runtime"])
ext["budget_vs_year"] = np.log10(df["budget"] / df.groupby("release_year")["budget"].transform("median"))
ext["cast_prior_n"] = np.log1p(long.groupby(level=0)["n"].mean().reindex(df.index).fillna(0))
ext["director_prior_n"] = np.log1p(history(df["Directed by"].apply(first_item))[0])
ext["n_companies"] = np.log1p(col("Production company", "Production companies").apply(count_items))
ext["n_countries"] = col("Country", "Countries").apply(count_items)
ext["is_english"] = col("Language", "Languages").fillna("").str.lower().str.contains("english").astype(int)
MAJORS = ["warner", "universal", "paramount", "disney", "sony", "columbia", "20th century", "fox", "lionsgate",
          "mgm", "metro-goldwyn", "dreamworks", "new line", "focus features", "miramax", "tristar", "touchstone", "searchlight"]
ext["major_studio"] = df["Distributed by"].apply(first_item).fillna("").str.lower().apply(lambda s: int(any(m in s for m in MAJORS)))
dates_all = np.sort(pd.to_datetime(raw.loc[raw["categories"].fillna("").str.contains("film", case=False), "release_date"],
                                   errors="coerce").dropna().values.astype("datetime64[D]"))
d = df["release_date"].values.astype("datetime64[D]")
ext["competitors"] = np.log1p(np.maximum(np.searchsorted(dates_all, d + np.timedelta64(3, "D"), side="right")
                                         - np.searchsorted(dates_all, d - np.timedelta64(3, "D"), side="left") - 1, 0))
ext["is_remake"] = cats.str.contains("remake|reboot").astype(int)
for name, pattern in {"comedy": "comedy", "biographical": "biographical|biopic", "mystery": "mystery",
                      "documentary": "documentary", "musical": "musical", "fantasy": "fantasy"}.items():
    ext[f"genre_{name}"] = text.str.contains(pattern).astype(int)

# (b) NEW features: release information and the film's team (all known before release)
rel = col("Release dates", "Release date").fillna("").astype(str)
ext["festival_premiere"] = rel.str.lower().str.contains(
    r"sundance|tiff|toronto|cannes|venice|berlin|sxsw|tribeca|telluride|festival|fantastic fest|premiere").astype(int)
def release_gap(s):
    dd = pd.to_datetime(re.findall(r"\d{4}-\d{2}-\d{2}", s), errors="coerce").dropna()
    return (dd.max() - dd.min()).days if len(dd) > 1 else 0
ext["premiere_gap"] = np.log1p(rel.apply(release_gap).clip(0, 1500))     # days from premiere to release
ext["n_release_dates"] = rel.str.count(r"\d{4}-\d{2}-\d{2}")
ext["limited"] = rel.str.lower().str.contains("limited").astype(int)
ext["n_producers"] = df["Produced by"].apply(count_items)
ext["n_writers"] = col("Written by", "Screenplay by").apply(count_items)
ext["n_stars"] = df["Starring"].apply(count_items)
for column, name in [("Music by", "composer"), ("Cinematography", "dop"), ("Edited by", "editor"), ("Produced by", "producer")]:
    key = df[column].apply(first_item) if column in df else pd.Series(None, index=df.index)
    ext[f"{name}_prior_n"] = np.log1p(key.to_frame("k").dropna().groupby("k").cumcount().reindex(df.index).fillna(0))

X_all = pd.concat([df[FEATURES], ext], axis=1)
NEW_KEPT = ["premiere_gap", "n_release_dates", "limited", "n_producers", "n_writers", "composer_prior_n", "producer_prior_n"]
X_best = X_all[FEATURES + NEW_KEPT]
print(f"Core features (Part 1): {len(FEATURES)} | all candidate features: {X_all.shape[1]} | improved set: {X_best.shape[1]}")
