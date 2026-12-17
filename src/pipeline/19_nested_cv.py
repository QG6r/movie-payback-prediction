"""18. Nested cross-validation (an honest check of tuning)

## 18. Nested cross-validation (an honest check of tuning)
**Question:** GridSearch picks the best settings on the same folds it is scored on — is that score too optimistic?
**How:** nested CV — an **inner** loop chooses the settings, an **outer** loop scores the model on data the inner loop never saw.

⏱ ≈ 45 s

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
outer, inner = StratifiedKFold(5, shuffle=True, random_state=7), StratifiedKFold(5, shuffle=True, random_state=11)
for name, (model, grid) in {
        "Logistic Regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                                {"logisticregression__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1]}),
        "LightGBM": (make_lgb(), {"n_estimators": [200, 400], "learning_rate": [0.02, 0.05],
                                  "num_leaves": [7, 15], "min_child_samples": [30, 60]})}.items():
    gs = GridSearchCV(model, grid, cv=inner, scoring="roc_auc", n_jobs=-1)
    nested = cross_validate(gs, X_best, y_arr, cv=outer, scoring=["roc_auc", "accuracy"])
    normal = GridSearchCV(model, grid, cv=outer, scoring="roc_auc", n_jobs=-1).fit(X_best, y_arr).best_score_
    print(f"{name:20s} nested CV: AUC {nested['test_roc_auc'].mean():.3f}, accuracy {nested['test_accuracy'].mean():.3f}"
          f"   |   normal GridSearch: AUC {normal:.3f}")
