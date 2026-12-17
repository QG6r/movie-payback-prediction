"""26. Would more data help? (learning curve)

## 26. Would more data help? (learning curve)
Train on 10%, 20%, … 100% of the training films and see how the test score grows. If the curve is still rising fast, more data would help; if it is flat, it would not.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
from sklearn.model_selection import learning_curve
sizes, tr_sc, te_sc = learning_curve(LR(C_best), X_best, y_arr, train_sizes=np.linspace(0.1, 1.0, 8), scoring="roc_auc",
                                     cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=1), n_jobs=-1)
plt.figure(figsize=(7, 4.5))
plt.plot(sizes, tr_sc.mean(1), "o-", label="train AUC"); plt.plot(sizes, te_sc.mean(1), "o-", label="test AUC")
plt.xlabel("films used for training"); plt.ylabel("ROC AUC"); plt.title("Learning curve")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()
print(pd.DataFrame({"training films": sizes, "test AUC": te_sc.mean(1)}).round(3).to_string(index=False))
