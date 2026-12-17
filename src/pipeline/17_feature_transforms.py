"""16. Transforming features (log, 0–1, sigmoid, ranks)

## 16. Transforming features (log, 0–1, sigmoid, ranks)
**Question:** would rescaling the features in another way help? Models like Logistic Regression, KNN and SVM depend on the scale of the features (tree models do not).
**How:** try five ways of scaling.

⏱ ≈ 45 s

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, QuantileTransformer, FunctionTransformer
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
transforms = {"StandardScaler (current)": lambda: [StandardScaler()],
              "MinMax → 0–1": lambda: [MinMaxScaler()],
              "Yeo-Johnson (like log)": lambda: [PowerTransformer()],
              "Ranks → 0–1 (Quantile)": lambda: [QuantileTransformer(output_distribution="uniform", random_state=42)],
              "Standard + sigmoid → 0–1": lambda: [StandardScaler(), FunctionTransformer(sigmoid)]}
clfs = {"LogReg": lambda: LogisticRegression(C=0.03, max_iter=2000),
        "KNN": lambda: KNeighborsClassifier(n_neighbors=15), "SVM": lambda: SVC()}
auc_table = pd.DataFrame({cn: [cross_val_score(make_pipeline(*t(), c()), X_best, y_arr, cv=CV15, scoring="roc_auc",
                                               n_jobs=-1).mean() for t in transforms.values()]
                          for cn, c in clfs.items()}, index=list(transforms))
print("ROC AUC:"); print(auc_table.round(3).to_string())
