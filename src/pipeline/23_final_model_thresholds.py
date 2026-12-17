"""22. Final improved model and the decision threshold

## 22. Final improved model and the decision threshold
**Final model:** Logistic Regression on the improved feature set; `C` chosen by GridSearch on the training part; same 80/20 split as in Part 1.

By default the model says "hit" when the probability is ≥ 0.5. Moving this **threshold** changes the balance: a lower threshold finds more hits (recall ↑) but makes more false alarms (precision ↓). Each threshold is chosen on the training part and checked on the test part.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
from sklearn.metrics import balanced_accuracy_score, average_precision_score
idx = np.arange(len(y_arr))
tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y_arr, random_state=42)
Xtr, Xte, ytr, yte = X_best.iloc[tr_idx], X_best.iloc[te_idx], y_arr[tr_idx], y_arr[te_idx]
gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                  {"logisticregression__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1]}, cv=skf, scoring="roc_auc").fit(Xtr, ytr)
C_best, best = gs.best_params_["logisticregression__C"], gs.best_estimator_
p_te = best.predict_proba(Xte)[:, 1]
oof = cross_val_predict(LR(C_best), Xtr, ytr, cv=skf, method="predict_proba")[:, 1]
grid = np.arange(0.15, 0.81, 0.01)
cost = lambda yy, pr: (2 * ((pr == 1) & (yy == 0)).sum() + ((pr == 0) & (yy == 1)).sum()) / len(yy)
strategies = {"0.5 (default)": 0.5,
              "best accuracy": grid[np.argmax([accuracy_score(ytr, oof >= t) for t in grid])],
              "best F1": grid[np.argmax([f1_score(ytr, oof >= t) for t in grid])],
              "best balanced accuracy": grid[np.argmax([balanced_accuracy_score(ytr, oof >= t) for t in grid])],
              "lowest cost (false hit costs 2×)": grid[np.argmin([cost(ytr, (oof >= t).astype(int)) for t in grid])]}
print(f"Chosen C = {C_best}\n")
print(pd.DataFrame([{"strategy": n, "threshold": round(float(t), 2), "accuracy": accuracy_score(yte, p_te >= t),
                     "precision": precision_score(yte, p_te >= t, zero_division=0), "recall": recall_score(yte, p_te >= t),
                     "F1": f1_score(yte, p_te >= t)} for n, t in strategies.items()]).set_index("strategy").round(3).to_string())
