"""24. Confident predictions — checked on 20 different splits

## 24. Confident predictions — checked on 20 different splits
Same idea as section 11, but done properly: the confidence level is chosen on the training part (so that accuracy there reaches 80%), then checked on the test part, and everything is repeated on **20 random splits**.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
def pick_c(p, yy, target):
    for c in np.arange(0.50, 0.95, 0.01):
        m = (p >= c) | (p <= 1 - c)
        if m.sum() < 100:
            break
        if accuracy_score(yy[m], p[m] >= 0.5) >= target:
            return float(c)
    return None
rows = []
for seed in range(20):
    a, b = train_test_split(idx, test_size=0.2, stratify=y_arr, random_state=seed)
    po = cross_val_predict(LR(C_best), X_best.iloc[a], y_arr[a], cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                           method="predict_proba")[:, 1]
    pt = LR(C_best).fit(X_best.iloc[a], y_arr[a]).predict_proba(X_best.iloc[b])[:, 1]
    rows.append({"target": "all films", "answered": 1.0, "accuracy": accuracy_score(y_arr[b], pt >= 0.5),
                 "baseline on same films": max(y_arr[b].mean(), 1 - y_arr[b].mean())})
    for target in [0.75, 0.80, 0.85]:
        c = pick_c(po, y_arr[a], target)
        if c is None:
            continue
        m = (pt >= c) | (pt <= 1 - c); yy = y_arr[b][m]
        rows.append({"target": target, "answered": m.mean(), "accuracy": accuracy_score(yy, pt[m] >= 0.5),
                     "baseline on same films": max(yy.mean(), 1 - yy.mean())})
print(pd.DataFrame(rows).groupby("target", sort=False).mean().round(3).to_string())
