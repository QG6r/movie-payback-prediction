"""17. Trying 14 algorithms

## 17. Trying 14 algorithms
**Question:** would a more powerful algorithm (boosting libraries, a neural network, ensembles) do better?
**New algorithms:** XGBoost, LightGBM, CatBoost (modern boosting), a neural network (MLP), **Voting** (average of several models) and **Stacking** (a model that combines other models). Also Logistic Regression with balanced class weights.

⏱ ≈ 1.5–2 min

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

def make_lgb(**kw):
    p = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=42, n_jobs=1); p.update(kw)
    return LGBMClassifier(**p)
make_gb = lambda: GradientBoostingClassifier(learning_rate=0.1, max_depth=2, n_estimators=100, subsample=0.8, random_state=42)
make_rf = lambda: RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=1)

algos = {
    "Baseline (always 'not hit')": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LR(),
    "Logistic Regression (balanced)": LR(class_weight="balanced"),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    "Naive Bayes": GaussianNB(),
    "SVM": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": make_rf(),
    "Gradient Boosting": make_gb(),
    "LightGBM": make_lgb(),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=5, eval_metric="logloss", random_state=42, n_jobs=1),
    "CatBoost": CatBoostClassifier(iterations=600, depth=4, learning_rate=0.03, l2_leaf_reg=5, verbose=0,
                                   random_seed=42, thread_count=1),
    "Neural network (MLP 32-16)": make_pipeline(StandardScaler(), MLPClassifier((32, 16), alpha=1.0, max_iter=1000,
                                                                               early_stopping=True, random_state=42)),
    "Voting (LR + GB + LightGBM)": VotingClassifier([("lr", LR()), ("gb", make_gb()), ("lgb", make_lgb())], voting="soft"),
    "Stacking (LR, GB, RF, LightGBM → LR)": StackingClassifier([("lr", LR()), ("gb", make_gb()), ("rf", make_rf()),
                                                                ("lgb", make_lgb())], final_estimator=LogisticRegression(), cv=5),
}
algo_table = pd.DataFrame({name: cv_eval(m, X_best) for name, m in algos.items()}).T.sort_values("ROC AUC", ascending=False)
print(algo_table.round(3).to_string())
