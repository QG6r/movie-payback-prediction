"""Data-leak check: the "sequel" feature

### Data-leak check: the "sequel" feature
Wikipedia puts a film into a series category (e.g. *"The Hunger Games (film series)"*) also when it is the **first** film — but only **after** sequels were made, and sequels are made mostly for successful films. A naive "is in a series category" feature therefore contains **information from the future**.

Our `is_sequel` counts a film as a sequel only if it is in the *"sequel films"* category or an **earlier** film of the same series exists. The cell below compares it with the naive definition.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
naive = cats.str.contains("sequel|film series|franchise|universe films").astype(int)
wrong = (naive == 1) & (df["is_sequel"] == 0)
print(f"Naive definition:   {naive.sum()} 'sequels'")
print(f"Correct definition: {df['is_sequel'].sum()} sequels")
print(f"First films wrongly marked as sequels: {wrong.sum()} (share of hits among them: {df.loc[wrong, 'hit'].mean():.2f})")
print("Examples:", df.loc[wrong, "title"].sample(8, random_state=1).tolist())

# How much does the leak change the result? (Logistic Regression, 5-fold cross-validation)
X_naive = df[FEATURES].copy(); X_naive["is_sequel"] = naive
for name, Xs in [("with the leaky 'sequel'", X_naive), ("with the correct 'sequel'", df[FEATURES])]:
    acc = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=2000)), Xs, df["hit"],
                          cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="accuracy").mean()
    print(f"Accuracy {name}: {acc:.3f}")
