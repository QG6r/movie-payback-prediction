"""20. History features: a check for hidden leakage

## 20. History features: a check for hidden leakage
**Question:** history features use the result of earlier films. But a film released one week earlier is still in cinemas — its final box office is not known yet. Does that give the model unfair information?
**How:** recompute the history features using only films released at least **180** or **365** days earlier.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
dates = df["release_date"].values.astype("datetime64[D]")
def hist_long(films, keys, lag, prior=0.4, a=2):
    t = pd.DataFrame({"film": films, "key": keys}).dropna()
    n = np.zeros(len(t)); rate = np.full(len(t), prior)
    for _, idx in t.groupby("key").indices.items():
        f = t["film"].values[idx]; order = np.argsort(f, kind="stable"); idx, f = idx[order], f[order]
        h = np.concatenate([[0], np.cumsum(y_arr[f])])
        cut = np.arange(len(f)) if lag == 0 else np.searchsorted(dates[f], dates[f] - np.timedelta64(lag, "D"), side="right")
        n[idx], rate[idx] = cut, (h[cut] + a * prior) / (cut + a)
    t["n"], t["rate"] = n, rate
    return t

def history_with_lag(lag):
    out = pd.DataFrame(index=df.index)
    dd = hist_long(df.index.values, df["Directed by"].apply(first_item).values, lag).set_index("film")
    out["director_hit_rate"] = dd["rate"].reindex(df.index).fillna(0.4)
    ss = hist_long(df.index.values, df["Distributed by"].apply(first_item).values, lag).set_index("film")
    out["studio_prior_n"] = np.log1p(ss["n"].reindex(df.index).fillna(0))
    out["studio_hit_rate"] = ss["rate"].reindex(df.index).fillna(0.4)
    cc = cast.explode().dropna()
    cc = hist_long(cc.index.values, cc.values, lag).groupby("film").agg(n=("n", "max"), rate=("rate", "mean"))
    out["cast_max_prior_n"] = np.log1p(cc["n"].reindex(df.index).fillna(0))
    out["cast_hit_rate"] = cc["rate"].reindex(df.index).fillna(0.4)
    return out

rows = []
for lag in [0, 180, 365]:
    X_lag = X_best.copy(); X_lag[history_with_lag(0).columns] = history_with_lag(lag).values
    rows.append({"only films released at least … days earlier": lag, **cv_eval(LR(), X_lag)})
print(pd.DataFrame(rows).set_index("only films released at least … days earlier").round(3).to_string())
