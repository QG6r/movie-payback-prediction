# Data

All data comes from English Wikipedia and is shared under **CC BY-SA 4.0** (see `../LICENSE`).
It was collected by `src/pipeline/01_scraping_functions.py` and `02_scraping_run.py`. Those scripts follow
Wikipedia's robots.txt and bot policy: they send an identifying User-Agent and pause 0.5 s between requests.

| File | Rows | What it is |
|---|---|---|
| `raw/films_raw.csv` | 7,177 | Every film article linked from "List of American films of 2000 … 2026": one row per article, 134 columns |
| `processed/films_clean.csv` | 4,153 | Films kept after cleaning, with numeric budget and box office, the `verified` flag and the target `hit` |
| `processed/films_features.csv` | 4,153 | The final modelling table: film metadata, the target and all 57 candidate features |

## How the data was cleaned (7,177 → 4,153)

| Step | Films left | Rule |
|---|---|---|
| Scraped pages | 7,177 | |
| Without duplicates | 7,177 | one row per article URL |
| Has release date | 7,085 | infobox release date could be parsed |
| No re-releases | 6,943 | release year within one year of the list year |
| Cinema run finished | 6,844 | released before 2026-09-01, so box office is final |
| Is a film | 6,838 | article categories contain "film" (removes TV series) |
| Has budget and box office | 4,161 | both could be parsed as US dollars |
| Realistic values | 4,153 | budget between $10,000 and $600M, box office > 0 |

Money parsing rules: a range ("$42–54.7 million") becomes its middle value. If gross and net are both given, net is used.
Amounts in other currencies (£, €, ¥, ₹, A$, C$ …) are dropped, because converting old amounts is unreliable.
Ambiguous ranges ("$350,000–1.2 million") are dropped as well.

**Source verification.** `verified = True` when budget and box office are **both** cited to a trusted outlet:
Box Office Mojo, The Numbers, Variety, Deadline, The Hollywood Reporter, Forbes, Bloomberg, Reuters, NYT, LA Times,
WSJ, TheWrap, Screen Daily, Boxoffice Pro or IMDb. This holds for 2,952 of 4,153 films (71%).

## Raw columns (`raw/films_raw.csv`)

| Column | Meaning |
|---|---|
| `url`, `title`, `list_year` | article URL, article title, year of the list page it came from |
| `release_date` | first release date from the infobox (`.bday`) |
| `first_paragraph` | first paragraph of the article (used to detect genres) |
| `categories` | article categories joined with ` \| ` |
| `Budget`, `Box office` | infobox text as written on Wikipedia |
| `Budget sources`, `Box office sources` | domains of the references cited next to these numbers |
| `Directed by`, `Starring`, `Produced by`, `Written by`, `Music by`, `Cinematography`, `Edited by`, `Production company`, `Distributed by`, `Release dates`, `Running time`, `Country`, `Language`, … | other infobox rows; lists are joined with ` \| ` |

## Modelling table (`processed/films_features.csv`)

**Metadata and target:** `title`, `url`, `release_date`, `release_year`, `budget` (USD), `revenue` (worldwide box office, USD),
`ratio` = revenue / budget, `hit` = 1 if ratio ≥ 2.5 (39.8% of films), `verified`.

**Core features (30, Part 1).** Every feature is known **before** release. History features use only films released earlier.

| Group | Features |
|---|---|
| Money and date (7) | `log_budget` (log10 USD), `runtime` (min, median-filled), `release_year`, `month`, `is_summer` (May–Jul), `is_holiday` (Nov–Dec), `covid_period` (Mar 2020–Dec 2021) |
| Genres (13) | `genre_action`, `genre_drama`, `genre_horror`, `genre_thriller`, `genre_romance`, `genre_scifi`, `genre_animation`, `genre_adventure`, `genre_crime`, `genre_family`, `genre_war`, `genre_western`, `genre_superhero`: 1 if the genre appears in the first paragraph or Genre field |
| Film type (5) | `is_sequel` (strict rule, see below), `based_on_book`, `based_on_comic`, `based_on_game`, `true_story` (from categories) |
| History (5) | `director_hit_rate`, `studio_hit_rate`: smoothed share of earlier hits, (hits + 2·0.4)/(films + 2); `studio_prior_n`, `cast_max_prior_n`: log1p of the number of earlier films; `cast_hit_rate`: mean smoothed hit rate of the top-3 actors |

**Strict sequel rule (data-leak fix).** Wikipedia adds a "film series" category to the *first* film only after a sequel exists.
Sequels are made only after hits, so the naive flag leaks the future. Among the 236 first films it wrongly marks, 63% are hits.
`is_sequel` = 1 only if the film is in a "sequel/prequel films" category **or** an earlier film of the same series is already in the data.

**Extra candidates (27, Part 2).** The 7 kept in the final 37-feature model are marked ✓.

| Feature | Meaning |
|---|---|
| `budget_per_minute`, `budget_vs_year` | log budget per minute; log budget relative to that year's median (duplicates of `log_budget`, r ≈ 0.99) |
| `cast_prior_n`, `director_prior_n` | mean earlier films of the cast; earlier films of the director (log1p) |
| `n_companies`, `n_countries`, `is_english`, `major_studio` | production companies, countries, English language, distributor is a major studio |
| `competitors` | other films released within ±3 days (log1p) |
| `is_remake`, `genre_comedy`, `genre_biographical`, `genre_mystery`, `genre_documentary`, `genre_musical`, `genre_fantasy` | more type and genre flags |
| `festival_premiere` | premiered at a festival (Sundance, TIFF, Cannes …) |
| `premiere_gap` ✓ | days from first premiere to release (log1p, capped at 1,500) |
| `n_release_dates` ✓ | number of release dates listed |
| `limited` ✓ | limited release mentioned |
| `n_producers` ✓, `n_writers` ✓, `n_stars` | team size |
| `composer_prior_n` ✓, `producer_prior_n` ✓, `dop_prior_n`, `editor_prior_n` | earlier films of the composer, producer, cinematographer, editor (log1p) |
