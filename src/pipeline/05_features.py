"""5. Feature engineering

## 5. Feature engineering
Every feature must be **known before the film is released** — otherwise the model would "cheat". So box office, ratings, reviews and awards are **not** used.

| Group | Features |
|---|---|
| Money and date | budget (log), runtime, year, month, summer, holidays, COVID period |
| Genre | 13 genre flags found in the first paragraph (horror, animation, drama…) |
| Type of film | sequel, based on a book / comic / video game / true story |
| History | how many films the studio released before, and the share of hits of the director, studio and main actors **in earlier films only** |

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
df = df.sort_values("release_date").reset_index(drop=True)      # history must use only earlier films
cats = df["categories"].fillna("").str.lower()
genre_text = df["Genre"].fillna("") if "Genre" in df else ""
text = (df["first_paragraph"].fillna("") + " " + genre_text).str.lower()

def first_item(v):
    return v.split("|")[0].strip() if isinstance(v, str) and v.strip() else None

# --- Money and date
df["log_budget"] = np.log10(df["budget"])
df["runtime"] = df["runtime"].fillna(df["runtime"].median())
df["is_summer"] = df["month"].isin([5, 6, 7]).astype(int)
df["is_holiday"] = df["month"].isin([11, 12]).astype(int)
df["covid_period"] = df["release_date"].between("2020-03-01", "2021-12-31").astype(int)

# --- Genre flags
genres = {"action": "action", "drama": "drama", "horror": "horror", "thriller": "thriller",
          "romance": "romance|romantic", "scifi": "science fiction|sci-fi", "animation": "animated|animation",
          "adventure": "adventure", "crime": "crime", "family": "family", "war": "war film|war drama",
          "western": "western", "superhero": "superhero"}
for name, pattern in genres.items():
    df[f"genre_{name}"] = text.str.contains(pattern).astype(int)

# --- Type of film. Sequel = "sequel films" category OR an EARLIER film of the same series is in the data
def series_categories(s):
    return [c for c in s.split("|") if not c.lower().endswith("franchises") and
            ("(film series)" in c.lower() or "(franchise)" in c.lower() or c.lower().endswith(" universe")
             or "universe films" in c.lower())]
seen, has_earlier = set(), []
for cs in df["categories"].fillna("").apply(series_categories):
    has_earlier.append(any(c in seen for c in cs))
    seen.update(cs)
df["is_sequel"] = (cats.str.contains("sequel films|prequel films") | pd.Series(has_earlier)).astype(int)
df["based_on_book"]  = cats.str.contains(r"based on[^|]*(?:novel|book|short stor|play)").astype(int)
df["based_on_comic"] = cats.str.contains(r"based on[^|]*(?:comic|manga)").astype(int)
df["based_on_game"]  = cats.str.contains(r"based on[^|]*video game").astype(int)
df["true_story"]     = cats.str.contains(r"based on[^|]*(?:true|real|actual)").astype(int)

# --- History: only films released EARLIER count (smoothed towards the average hit share 0.4)
def history(keys, prior=0.4, a=2):
    g = pd.DataFrame({"key": keys, "hit": df["hit"]}).dropna(subset=["key"])
    n_before = g.groupby("key").cumcount()
    hits_before = g.groupby("key")["hit"].cumsum() - g["hit"]
    rate = (hits_before + a * prior) / (n_before + a)
    return n_before.reindex(df.index).fillna(0), rate.reindex(df.index).fillna(prior)

_, df["director_hit_rate"] = history(df["Directed by"].apply(first_item))
df["studio_prior_n"], df["studio_hit_rate"] = history(df["Distributed by"].apply(first_item))
df["studio_prior_n"] = np.log1p(df["studio_prior_n"])

cast = df["Starring"].fillna("").apply(lambda s: [x.strip() for x in s.split("|") if x.strip()][:3])
long = df[["hit"]].assign(actor=cast).explode("actor").dropna(subset=["actor"])
long["n"] = long.groupby("actor").cumcount().values
long["rate"] = ((long.groupby("actor")["hit"].cumsum() - long["hit"] + 0.8) / (long["n"] + 2)).values
by_film = long.groupby(level=0).agg(cast_max_prior_n=("n", "max"), cast_hit_rate=("rate", "mean"))
df = df.join(by_film)
df["cast_max_prior_n"] = np.log1p(df["cast_max_prior_n"].fillna(0))
df["cast_hit_rate"] = df["cast_hit_rate"].fillna(0.4)

FEATURES = (["log_budget", "runtime", "release_year", "month", "is_summer", "is_holiday", "covid_period"]
            + [f"genre_{g}" for g in genres]
            + ["is_sequel", "based_on_book", "based_on_comic", "based_on_game", "true_story",
               "director_hit_rate", "studio_prior_n", "studio_hit_rate", "cast_max_prior_n", "cast_hit_rate"])
print(f"{len(FEATURES)} features for {len(df)} films; missing values: {int(df[FEATURES].isna().sum().sum())}")
