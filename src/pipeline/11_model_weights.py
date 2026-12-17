"""10. What drives the prediction

## 10. What drives the prediction
Logistic Regression gives every feature a **weight**. Features are standardized, so the weights can be compared: a **positive** weight pushes towards "hit", a **negative** weight towards "not hit".

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
lr = tuned["Logistic Regression"].best_estimator_
weights = pd.Series(lr[-1].coef_[0], index=FEATURES).sort_values(key=abs).tail(15)
weights.plot.barh(figsize=(8, 6), color=["tab:red" if w < 0 else "tab:blue" for w in weights])
plt.title("Logistic Regression weights (top 15)"); plt.axvline(0, color="black", lw=0.8)
plt.tight_layout(); plt.show()
print(weights.sort_values(ascending=False).round(3).to_string())
