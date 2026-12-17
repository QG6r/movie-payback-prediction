"""25. Where does the model make mistakes? (error analysis)

## 25. Where does the model make mistakes? (error analysis)
Accuracy of the final model on the test films, split by budget, sequel/not sequel and genre. **FP** = predicted hit but the film flopped; **FN** = a real hit the model missed.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
te = df.iloc[te_idx].copy()
te["y"], te["p"] = yte, p_te
te["pred"] = (te["p"] >= 0.5).astype(int)
te["FP"] = ((te["pred"] == 1) & (te["y"] == 0)).astype(int)
te["FN"] = ((te["pred"] == 0) & (te["y"] == 1)).astype(int)
te["budget group"] = pd.qcut(te["budget"], 5, labels=["very low", "low", "medium", "high", "very high"])
te["sequel"] = np.where(te["is_sequel"] == 1, "sequel", "not sequel")
te["genre"] = np.select([te["genre_horror"] == 1, te["genre_animation"] == 1, te["genre_drama"] == 1],
                        ["horror", "animation", "drama"], "other")
for c in ["budget group", "sequel", "genre"]:
    g = te.groupby(c, observed=True)
    print(pd.DataFrame({"films": g.size(), "share of hits": g["y"].mean(),
                        "accuracy": 1 - (g["FP"].sum() + g["FN"].sum()) / g.size(),
                        "FP (false hit)": g["FP"].sum(), "FN (missed hit)": g["FN"].sum()}).round(3).to_string(), "\n")
show = ["title", "budget", "revenue", "p"]
print("Model was sure it is a hit, but it flopped:\n", te[te["FP"] == 1].nlargest(5, "p")[show].round(2).to_string(index=False))
print("\nModel was sure it is a flop, but it was a hit:\n", te[te["FN"] == 1].nsmallest(5, "p")[show].round(2).to_string(index=False))
