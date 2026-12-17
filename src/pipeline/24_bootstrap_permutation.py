"""23. How sure are we about the numbers? (confidence intervals and permutation test)

## 23. How sure are we about the numbers? (confidence intervals and permutation test)
- **Bootstrap 95% interval:** resample the test films 1,000 times and see how much the score moves — the real score is very likely inside this range.
- **Permutation test:** shuffle the labels 200 times and train again. If the model were only finding noise, it would score as well on shuffled labels.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
from sklearn.model_selection import permutation_test_score
def boot_ci(yy, pp, n=1000, seed=0):
    rng = np.random.default_rng(seed); acc, auc = [], []
    for _ in range(n):
        i = rng.integers(0, len(yy), len(yy))
        acc.append(accuracy_score(yy[i], pp[i] >= 0.5)); auc.append(roc_auc_score(yy[i], pp[i]))
    return np.percentile(acc, [2.5, 97.5]), np.percentile(auc, [2.5, 97.5])

past = (df["release_date"] < "2023-01-01").values
p_future = LR(C_best).fit(X_best[past], y_arr[past]).predict_proba(X_best[~past])[:, 1]
for name, yy, pp in [("random test (831 films)", yte, p_te), ("future test 2023–2026 (439 films)", y_arr[~past], p_future)]:
    (a_lo, a_hi), (u_lo, u_hi) = boot_ci(yy, pp)
    print(f"{name:34s} accuracy {accuracy_score(yy, pp >= 0.5):.3f} [{a_lo:.3f}–{a_hi:.3f}]   "
          f"ROC AUC {roc_auc_score(yy, pp):.3f} [{u_lo:.3f}–{u_hi:.3f}]   baseline {max(yy.mean(), 1 - yy.mean()):.3f}")
score, perm, pval = permutation_test_score(LR(C_best), X_best, y_arr, cv=skf, scoring="roc_auc",
                                           n_permutations=200, n_jobs=-1, random_state=0)
print(f"\nPermutation test: real AUC {score:.3f} vs shuffled labels {perm.mean():.3f} ± {perm.std():.3f}, p-value = {pval:.3f}")
