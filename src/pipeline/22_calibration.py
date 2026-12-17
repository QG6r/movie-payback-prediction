"""21. Are the probabilities reliable? (calibration)

## 21. Are the probabilities reliable? (calibration)
**Question:** when the model says "70% chance of a hit", do about 70% of such films really pay back?
**How:** a calibration curve — predicted probability vs real share of hits. A perfect model lies on the diagonal. Brier score = average squared error of the probabilities (lower is better).

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
skf = StratifiedKFold(5, shuffle=True, random_state=42)
plt.figure(figsize=(6.5, 5.5)); plt.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
for name, m in {"Logistic Regression": LR(), "LightGBM": make_lgb(),
                "LightGBM + isotonic calibration": CalibratedClassifierCV(make_lgb(), method="isotonic", cv=5)}.items():
    p = cross_val_predict(m, X_best, y_arr, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
    fr, mp = calibration_curve(y_arr, p, n_bins=10, strategy="quantile")
    plt.plot(mp, fr, "o-", label=f"{name} (Brier {brier_score_loss(y_arr, p):.3f})")
plt.xlabel("predicted probability of a hit"); plt.ylabel("real share of hits")
plt.title("Calibration"); plt.legend(fontsize=8); plt.tight_layout(); plt.show()
