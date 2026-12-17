"""4. Exploratory data analysis (EDA)

## 4. Exploratory data analysis (EDA)
Before building models, look at the data: how budgets and payback are distributed and how the share of hits changes with year, month and budget.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
df["month"] = df["release_date"].dt.month
fig, ax = plt.subplots(2, 3, figsize=(18, 9))

ax[0, 0].hist(np.log10(df["budget"]), bins=40, color="tab:blue")
ax[0, 0].set_title("Budget (log10 $)")

ax[0, 1].hist(np.log10(df["ratio"].clip(lower=0.001)), bins=50, color="tab:green")
ax[0, 1].axvline(np.log10(2.5), color="red", ls="--", label="hit threshold 2.5×")
ax[0, 1].set_title("Box office / budget (log10)"); ax[0, 1].legend()

df.groupby("release_year")["hit"].mean().plot(ax=ax[0, 2], marker="o")
ax[0, 2].set_title("Share of hits by year")

df.groupby("month")["hit"].mean().plot.bar(ax=ax[1, 0], color="tab:orange")
ax[1, 0].set_title("Share of hits by release month")

groups = pd.qcut(df["budget"], 5, labels=["very low", "low", "medium", "high", "very high"])
df.groupby(groups, observed=True)["hit"].mean().plot.bar(ax=ax[1, 1], color="tab:purple")
ax[1, 1].set_title("Share of hits by budget group")

for h, color, name in [(0, "tab:red", "not hit"), (1, "tab:blue", "hit")]:
    part = df[df["hit"] == h]
    ax[1, 2].scatter(np.log10(part["budget"]), np.log10(part["revenue"]), s=5, alpha=0.4, c=color, label=name)
ax[1, 2].set_xlabel("budget (log10)"); ax[1, 2].set_ylabel("box office (log10)")
ax[1, 2].set_title("Budget vs box office"); ax[1, 2].legend()

plt.tight_layout(); plt.show()
print("Share of hits — verified:", round(df.loc[df["verified"], "hit"].mean(), 3),
      "| not verified:", round(df.loc[~df["verified"], "hit"].mean(), 3))
