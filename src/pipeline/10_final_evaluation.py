"""9. Final model evaluation

## 9. Final model evaluation
1. Metrics on the test set and the **confusion matrix** (which mistakes the model makes).
2. **ROC curve.**
3. **Time-based test:** train only on films released **before 2023** and test on **2023–2026** — this is how the model would really be used (predicting future films).

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
proba = final_model.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
print(f"Test accuracy {accuracy_score(y_test, pred):.3f} (baseline {baseline_acc:.3f}) | ROC AUC {roc_auc_score(y_test, proba):.3f}\n")
print(classification_report(y_test, pred, target_names=["not hit", "hit"], digits=3))

# Time-based test: past -> future
past = df["release_date"] < "2023-01-01"
from sklearn.base import clone
future_model = clone(final_model)
future_model.fit(X[past], y[past])
p_future = future_model.predict_proba(X[~past])[:, 1]
print(f"Time-based test (train before 2023 → test 2023–2026, {(~past).sum()} films): "
      f"accuracy {accuracy_score(y[~past], p_future >= 0.5):.3f} (baseline {(y[~past] == 0).mean():.3f}), "
      f"ROC AUC {roc_auc_score(y[~past], p_future):.3f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["not hit", "hit"], cmap="Blues", ax=ax[0])
ax[0].set_title("Confusion matrix (random test)")
RocCurveDisplay.from_predictions(y_test, proba, name="random test", ax=ax[1])
RocCurveDisplay.from_predictions(y[~past], p_future, name="2023–2026 test", ax=ax[1])
ax[1].plot([0, 1], [0, 1], "k--", lw=1); ax[1].set_title("ROC curve")
plt.tight_layout(); plt.show()
