"""7. Comparing 7 classification models

## 7. Comparing 7 classification models
Models from the course: Logistic Regression, KNN, Naive Bayes, Decision Tree, Random Forest, Gradient Boosting, SVM.

**Metrics**
- **Accuracy** — share of correct answers.
- **Precision** — when the model says "hit", how often it is right.
- **Recall** — what share of real hits the model finds.
- **F1** — balance of precision and recall.
- **ROC AUC** — how well the model ranks hits above non-hits (0.5 = random, 1 = perfect). Not affected by class imbalance, so it is the **main metric**.
- **CV AUC** — ROC AUC from 5-fold cross-validation on the training set (more stable than one test split).

⏱ ≈ 30–60 s

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
models = {
    "Baseline (always 'not hit')": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "KNN (k=15)":          make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    "Naive Bayes":         GaussianNB(),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(random_state=42),
    "SVM":                 make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
rows = []
for name, model in models.items():
    cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc").mean()
    model.fit(X_train, y_train)
    pred, proba = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    rows.append({"model": name, "accuracy": accuracy_score(y_test, pred),
                 "precision": precision_score(y_test, pred, zero_division=0),
                 "recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
                 "ROC AUC": roc_auc_score(y_test, proba), "CV AUC": cv_auc})
results = pd.DataFrame(rows).set_index("model").sort_values("CV AUC", ascending=False)
print(results.round(3).to_string())

results["ROC AUC"].sort_values().plot.barh(figsize=(8, 4), color="tab:blue")
plt.axvline(0.5, color="red", ls="--", label="random guess"); plt.legend()
plt.title("ROC AUC on the test set"); plt.tight_layout(); plt.show()
