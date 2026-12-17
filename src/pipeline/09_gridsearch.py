"""8. Hyperparameter tuning (GridSearchCV)

## 8. Hyperparameter tuning (GridSearchCV)
GridSearchCV tries every combination of settings with 5-fold cross-validation on the **training set only** and keeps the best one (by ROC AUC). We tune the three best models. The final model is the one with the best cross-validation score — the test set is not used for choosing.

⏱ ≈ 1–2 min

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
search_space = {
    "Logistic Regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                            {"logisticregression__C": [0.001, 0.01, 0.03, 0.1, 0.3, 1]}),
    "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
                      {"max_depth": [None, 8, 12], "min_samples_leaf": [1, 3, 5]}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=42),
                          {"learning_rate": [0.05, 0.1], "max_depth": [2, 3], "n_estimators": [100, 200]}),
}
tuned = {}
for name, (model, grid) in search_space.items():
    gs = GridSearchCV(model, grid, cv=cv, scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)
    tuned[name] = gs
    print(f"{name:20s} best CV AUC {gs.best_score_:.3f}   best settings {gs.best_params_}")

best_name = max(tuned, key=lambda n: tuned[n].best_score_)
final_model = tuned[best_name].best_estimator_
print(f"\nFinal model: {best_name}")
