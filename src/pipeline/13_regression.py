"""12. Bonus: regression — predicting the box office

## 12. Bonus: regression — predicting the box office
Instead of "hit / not hit", predict the box office itself. Box office ranges from thousands to billions of dollars, so we predict **log10(box office)**. Same features, same split.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
y_reg = np.log10(df["revenue"])
r_train, r_test = y_reg.loc[X_train.index], y_reg.loc[X_test.index]
reg_models = {"Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
              "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1),
              "Gradient Boosting": GradientBoostingRegressor(learning_rate=0.05, max_depth=3, n_estimators=200, random_state=42)}
rows, reg_pred = [], {}
for name, m in reg_models.items():
    p = m.fit(X_train, r_train).predict(X_test); reg_pred[name] = p
    rows.append({"model": name, "R²": r2_score(r_test, p),
                 "typical error (×)": 10 ** np.median(np.abs(p - r_test))})
reg = pd.DataFrame(rows).set_index("model").sort_values("R²", ascending=False)
print(reg.round(3).to_string())

best_reg = reg.index[0]
plt.figure(figsize=(6, 6))
plt.scatter(r_test, reg_pred[best_reg], s=6, alpha=0.4)
lim = [r_test.min(), r_test.max()]; plt.plot(lim, lim, "r--")
plt.xlabel("real box office (log10 $)"); plt.ylabel("predicted (log10 $)")
plt.title(f"{best_reg}: predicted vs real"); plt.tight_layout(); plt.show()
