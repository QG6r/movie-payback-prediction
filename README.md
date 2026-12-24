# Movie Payback Prediction 🎬

**Can we predict, before a film is released, whether it will pay back its budget?**

This is a machine-learning project on **4,153 American films (2000–2026)**. The data was scraped from Wikipedia and cleaned by hand-written rules.
The project compares 14 algorithms and runs the results through a set of reliability checks: time-based tests, nested cross-validation,
confidence intervals, a permutation test and leak checks.

| | |
|---|---|
| **Author** | Robert ([@QG6r](https://github.com/QG6r)) |
| **Supervisor** | **Varazdat Avetisyan** |
| **Course** | Machine Learning, Université française en Arménie (UFAR), December 2026 |
| **Main notebook** | [`notebooks/Movie_Payback_Prediction.ipynb`](notebooks/Movie_Payback_Prediction.ipynb) |
| **Interactive demo** | [movie-payback-prediction.vercel.app](https://movie-payback-prediction.vercel.app) ([`web/index.html`](web/index.html)): describe a film, see its chance to pay back, why, and how to raise it |

---

## Contents

1. [Key results](#1-key-results)
2. [The task](#2-the-task)
3. [Data collection](#3-data-collection)
4. [Cleaning and source verification](#4-cleaning-and-source-verification)
5. [Exploratory data analysis](#5-exploratory-data-analysis)
6. [Features and the data leak we fixed](#6-features-and-the-data-leak-we-fixed)
7. [Models](#7-models)
8. [Final results](#8-final-results)
9. [Can it be improved? (Part 2)](#9-can-it-be-improved-part-2)
10. [Can we trust it? (robustness checks)](#10-can-we-trust-it-robustness-checks)
11. [Errors, limitations and next steps](#11-errors-limitations-and-next-steps)
12. [Repository structure](#12-repository-structure)
13. [How to run](#13-how-to-run)
14. [Interactive demo](#14-interactive-demo)
15. [Licence and acknowledgements](#15-licence-and-acknowledgements)

---

## 1. Key results

| Question | Answer |
|---|---|
| How well does it predict payback? | **Accuracy 0.676** on 831 held-out films vs. **0.602** for always answering "not a hit"; ROC AUC 0.711 |
| Does it work on future films? | Trained on films before 2023, tested on 439 films from 2023–2026: **accuracy 0.718** vs. baseline 0.633, **ROC AUC 0.767** |
| Can it reach 80%? | Only on the films it is confident about: **0.804 accuracy on 44%** of films (baseline on those films 0.681), averaged over 20 splits |
| Which model? | **Logistic regression** (37 features, C = 0.3). It is as good as XGBoost, LightGBM, CatBoost, a neural network and ensembles, and it is interpretable |
| What drives payback? | Being a **sequel**, the **studio's experience**, **runtime**, **animation** and **horror** raise the odds. **COVID** and a **bigger budget, other things equal**, lower them |
| Is the result real? | Permutation test **p = 0.005**; 95% bootstrap intervals lie entirely above the baseline |
| Regression (box office) | Gradient boosting **R² = 0.60**; typical error about ×2 |

**Bottom line:** payback is only **partly** predictable before release. Every strong algorithm stops near **ROC AUC 0.73**.
The limit comes from the information available before release, not from the algorithm: nobody knows yet how audiences will receive the film.

---

## 2. The task

- **Target.** A film is a **hit** (`hit = 1`) when worldwide box office ≥ **2.5 × budget**. Cinemas keep roughly half of the
  box office, and marketing is usually not part of the published budget. So 2.5× is a common industry rule of thumb for breaking even.
- **Type.** Binary classification (hit / not a hit) with a probability. A regression on the box office itself is added as a bonus.
- **Constraint.** Every feature must be **known before release**. Anything that uses the future is a data leak.
- **Share of hits.** 39.8%. The baseline "always not a hit" is therefore right 60.2% of the time, and every model is compared with that.

---

## 3. Data collection

Data was **scraped from Wikipedia** (`src/pipeline/01_scraping_functions.py`, `02_scraping_run.py`):

1. For every year 2000–2026, open *"List of American films of YEAR"* and collect the links to film articles.
2. For every film, read the **infobox** (budget, box office, release date, runtime, director, cast, studio, producers, writers, composer …),
   the **article categories** and the **first paragraph**.
3. For budget and box office, also store **which websites the numbers are cited from**. This is used later for source verification.

**Why Wikipedia?** Its robots.txt and bot policy allow scraping with an identifying User-Agent and pauses. The Numbers,
Box Office Mojo and IMDb forbid scraping in their terms, and TMDB forbids using its data for machine learning.

Result: **7,177 pages × 134 columns**. A full scrape takes 2–3 hours. It is off by default and can be turned on with `RUN_SCRAPING=1`.

---

## 4. Cleaning and source verification

`src/pipeline/03_cleaning.py` turns Wikipedia text into numbers and removes rows that do not fit the task:

- **Money parsing.** A range is replaced by its middle value; net is used when gross and net are both given. Other currencies are dropped,
  and so are ambiguous ranges such as "$350,000–1.2 million", which an earlier version wrongly read as $350 billion.
- **Filters.** The pipeline removes films without a release date, re-releases, films still in cinemas (released after 2026-09-01),
  TV series, films without a budget or box office, and implausible values.

| Step | Films left |
|---|---|
| Scraped pages | 7,177 |
| Has release date | 7,085 |
| No re-releases | 6,943 |
| Cinema run finished | 6,844 |
| Is a film | 6,838 |
| Has budget and box office | 4,161 |
| Realistic values | **4,153** |

**Source verification.** For 2,952 films (**71%**), both the budget and the box office are cited to trusted trade or financial press
(Variety, Deadline, Box Office Mojo, The Numbers, The Hollywood Reporter, Reuters …). Details are in [`data/README.md`](data/README.md).

---

## 5. Exploratory data analysis

![EDA](figures/04_eda.png)

- **COVID.** The share of hits rose to about 0.5 by 2019, then fell to **0.14 in 2020** and 0.20 in 2021.
- **Budget has a U-shape.** By budget fifth, the share of hits is 0.42 for the cheapest films, 0.33 in the middle and 0.48 for the most expensive.
  Cheap horror easily makes 2.5× its budget; the most expensive films are often franchise blockbusters.
- **Season.** June, July and December are the best months; August and September the weakest.
- **Budget vs box office.** At the same budget there are both hits and flops. Telling them apart is the model's job.
- Hit share is 0.443 among verified films and 0.287 among the rest. This is a selection effect: the press writes more about successful films.

---

## 6. Features and the data leak we fixed

`src/pipeline/05_features.py` builds **30 core features**, all known before release:

| Group | Features |
|---|---|
| Money and date (7) | log10 budget, runtime, year, month, summer, holidays, COVID period |
| Genres (13) | action, drama, horror, thriller, romance, sci-fi, animation, adventure, crime, family, war, western, superhero |
| Film type (5) | sequel, based on a book, comic or video game, true story |
| History (5) | smoothed past hit rate of the director, studio and top-3 cast; number of earlier films of the studio and cast |

History features use **only films released earlier**, and they are **smoothed** towards the average hit share of 0.4,
so a director with one film does not get a 100% hit rate.

### The data leak

Wikipedia adds a "*… (film series)*" category to a **first** film only after a sequel exists, and sequels are only made after hits.
A naive "part of a series" flag therefore **leaks the future**.

`src/pipeline/06_leak_check.py` shows the effect:

- the naive flag marks 885 films as sequels; the strict rule marks 674;
- **236 first films** are wrongly marked by the naive flag, and **63%** of them are hits (40% overall). Examples: *The Meg*,
  *The Boss Baby*, *The Chronicles of Narnia*;
- cross-validated accuracy is **0.695** with the leak and **0.680** without it.

**Fix (strict rule):** a film is a sequel only if it is in a "sequel/prequel films" category, **or** an earlier film of the same series is already in the data.
The lower score is the honest one.

---

## 7. Models

An 80/20 **stratified** split gives 3,322 training films and 831 test films, with `random_state = 42`.
Models are compared by 5-fold cross-validated **ROC AUC** on the training set (`08_compare_models.py`):

| Model | CV ROC AUC | Test accuracy |
|---|---|---|
| **Logistic regression** | **0.729** | **0.674** |
| SVM | 0.707 | 0.668 |
| Gradient boosting | 0.704 | 0.665 |
| Random forest | 0.703 | 0.659 |
| Naive Bayes | 0.687 | 0.615 |
| KNN (k = 15) | 0.671 | 0.651 |
| Decision tree (depth 5) | 0.641 | 0.649 |
| Baseline | 0.500 | 0.602 |

![Model comparison](figures/08_compare_models.png)

**GridSearchCV** (`09_gridsearch.py`) tuned logistic regression (C), random forest (depth, leaf size) and gradient boosting
(learning rate, depth, trees). Tuned random forest and gradient boosting reach 0.711; logistic regression stays best at
**0.729 with C = 0.03**. Strong regularisation and shallow trees both point the same way: the signal is simple, and complex models start fitting noise.

---

## 8. Final results

![Final evaluation](figures/10_final_evaluation.png)

- **Random test** (Part 1 model): accuracy 0.675, ROC AUC 0.702. The confusion matrix is 426 TN, 74 FP, 196 FN, 135 TP.
  The model is cautious: it finds 41% of hits, but when it says "hit" it is right 65% of the time.
- **Time-based test:** trained only on films before 2023 and tested on 2023–2026, it reaches **accuracy 0.706** (baseline 0.633) and
  ROC AUC 0.770. The model does not go stale.

### What drives the prediction

![Weights](figures/11_model_weights.png)

| Raises the odds of a hit | weight | Lowers the odds | weight |
|---|---|---|---|
| Sequel | +0.47 | Budget (log) | −0.47 |
| Studio experience | +0.43 | COVID period | −0.32 |
| Runtime | +0.29 | Release year | −0.18 |
| Animation | +0.23 | Drama | −0.14 |
| Horror | +0.17 | | |

The weights are on standardized features. The budget is negative **holding everything else equal**. Expensive films often pay back
because they are sequels from big studios, and those features already take that into account. On its own, a bigger budget is simply more money to recover.

### Confident predictions (`12_confident_predictions.py`)

| Model is at least … sure | Films answered | Accuracy | Baseline on the same films |
|---|---|---|---|
| 50% | 100% | 0.675 | 0.602 |
| 60% | 74% | 0.715 | 0.625 |
| 70% | 44% | 0.769 | 0.690 |
| 75% | 32% | 0.779 | 0.706 |

### Regression bonus (`13_regression.py`)

Predicting log10 of the box office: gradient boosting **R² 0.601** (typical error ×2.04), linear regression 0.577, random forest 0.570.
The box office is easier to predict than payback because it is strongly tied to the budget; in the payback ratio that link cancels out.

![Regression](figures/13_regression.png)

---

## 9. Can it be improved? (Part 2)

All Part 2 comparisons use **15 runs** (5-fold × 3 repeats), so that small differences are not mistaken for luck.

| Attempt | Script | Result |
|---|---|---|
| 27 new candidate features: release info, team, competition, production | `14`, `15` | Ablation: money/date (−0.035 AUC) and film type (−0.022) matter most; competition and production add nothing. Duplicates have r ≈ 0.99 |
| Improved set of 37 features | `16` | Accuracy 0.679 → **0.686**, AUC 0.727 → **0.733** (+0.7 points) |
| Transforms: MinMax 0–1, Yeo-Johnson, quantile, sigmoid | `17` | None beats standard scaling (LogReg 0.733 vs. 0.711–0.727) |
| 14 algorithms incl. XGBoost, LightGBM, CatBoost, MLP, Voting, Stacking | `18` | All strong models end at **AUC 0.72–0.74**. Voting 0.738, LR 0.733, CatBoost 0.731, LightGBM 0.730, XGBoost 0.729, MLP 0.718 |
| More data (learning curve) | `27` | AUC 0.639 at 332 films → 0.715 at 1,613 → 0.734 at 3,322: a plateau |
| Other targets | `28` | Payback 1.5×, 2× and 3× give the same AUC of about 0.73; "box office ≥ $50M" is far easier (accuracy 0.797, AUC 0.881) |

Logistic regression is kept as the final model: Voting is only 0.005 AUC better, which is less than the run-to-run spread, and it cannot be explained.

---

## 10. Can we trust it? (robustness checks)

| Check | Script | Result |
|---|---|---|
| Nested cross-validation (honest tuning) | `19` | LR 0.729 nested vs. 0.729 normal; LightGBM 0.724 vs. 0.727 |
| 8 expanding time windows, 2010–2026 | `20` | Mean accuracy 0.681 vs. baseline 0.595, AUC 0.747. In 2020–2021 accuracy is below the baseline (the model could not know about COVID), but AUC is the highest there (0.799) |
| Grouped by film series | `20` | Accuracy 0.689, AUC 0.733: the model does not just memorise franchises |
| History lagged 180 / 365 days | `21` | AUC 0.733 → 0.732 → 0.731: no hidden leak in the history features |
| Calibration | `22` | Brier: LR **0.200**, LightGBM 0.202, LightGBM + isotonic 0.207 |
| Final model and thresholds (C = 0.3) | `23` | Threshold 0.5 gives accuracy 0.676; 0.29 finds 79% of hits (precision 0.51); 0.69 gives precision 0.68 |
| Bootstrap 95% intervals | `24` | Random test 0.676 [0.646–0.709], AUC 0.711 [0.677–0.744]; future test **0.718 [0.674–0.759]**, AUC 0.767 [0.719–0.810] |
| Permutation test (200 shuffles) | `24` | Real AUC 0.735 vs. 0.499 on shuffled labels, **p = 0.005** |
| Confident predictions on 20 splits (threshold chosen on training data only) | `25` | Target 80% → **0.804 accuracy on 43.8%** of films (baseline 0.681); target 85% → 0.855 on 24.8% |

![Calibration](figures/22_calibration.png)
![Learning curve](figures/27_learning_curve.png)

---

## 11. Errors, limitations and next steps

**Error analysis** (`26_error_analysis.py`). 181 of the 188 missed hits are **not sequels**. These are surprise originals:
*Lucy* (budget $40M, box office $469M), *I, Tonya*, *The Beekeeper*. The confident false hits are franchise or studio films that
disappointed audiences: *Madame Web*, *Doctor Sleep*, *The Lego Movie 2*. Dramas are the hardest genre.

**Limitations**
- Wikipedia budgets are press estimates; studios rarely publish real ones.
- Only notable American films whose budget is known: the sample is biased towards well-covered films.
- 2.5× is a rule of thumb, not real studio profit. Marketing, revenue shares and streaming deals are unknown.

**Next steps**
- Pre-release interest: Wikipedia page views before release, Google Trends, trailer views.
- MPAA age rating from Wikidata.
- More reliable budget data.

---

## 12. Repository structure

```
movie-payback-prediction/
├── README.md                     ← this file
├── LICENSE                       ← MIT (code) + CC BY-SA 4.0 (Wikipedia data)
├── requirements.txt
├── data/
│   ├── README.md                 ← data dictionary, cleaning rules, every feature explained
│   ├── raw/films_raw.csv         ← 7,177 scraped pages × 134 columns
│   └── processed/
│       ├── films_clean.csv       ← 4,153 films with numeric budget, box office, target
│       └── films_features.csv    ← final table: metadata + target + 57 features
├── notebooks/
│   └── Movie_Payback_Prediction.ipynb   ← the full project, executed, with explanations (Google Colab)
├── src/
│   ├── run_pipeline.py           ← runs every step in order, saves figures/ and results/
│   ├── export_artifacts.py       ← exports tables and the model for the web demo
│   └── pipeline/                 ← one script per notebook step
│       ├── 00_setup.py … 13_regression.py          (Part 1)
│       └── 14_part2_setup.py … 28_other_targets.py (Part 2)
├── figures/                      ← every chart, named after the step that draws it
├── results/                      ← printed output of every step (.txt) and key tables (.csv)
└── web/
    ├── index.html                ← interactive demo (self-contained, open in a browser)
    ├── model.json                ← final model: features, scaler, weights, metrics, examples
    └── films.json                ← the 831 test films (inputs and outcomes) for the real-film search
```

---

## 13. How to run

```bash
git clone https://github.com/QG6r/movie-payback-prediction.git
cd movie-payback-prediction
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/run_pipeline.py            # the whole project, about 5 minutes
python src/run_pipeline.py --part1    # only Part 1, about 1 minute
RUN_SCRAPING=1 python src/run_pipeline.py   # scrape Wikipedia again first (2–3 hours)
```

**Notebook.** Open `notebooks/Movie_Payback_Prediction.ipynb` in Google Colab, upload `data/raw/films_raw.csv` to
`/content/drive/MyDrive/films_raw_v3.csv` (or edit the `RAW` / `CLEAN` paths in the setup cell) and run the cells top to bottom.

Results are reproducible: every split and model uses a fixed `random_state`.

---

## 14. Interactive demo

Live version: **https://movie-payback-prediction.vercel.app** (deployed from the `web/` folder on every push).
[`web/index.html`](web/index.html) also works offline: open it in any browser, no server needed.

What it does:
- **Describe a film** in plain terms: budget slider, release month and year, sequel, source material, genres, distributor,
  director's and cast's track record, running time and release plan. Six examples fill the form, and every input the model
  uses is visible and editable. Choices such as “Major studio” are translated into the typical feature values of such films.
- **Result**: chance to pay back, a plain verdict, and how reliable the model is at that confidence level, measured on the
  real test films (e.g. “among 140 test films where it was 80–90% sure, it was right 80% of the time”).
- **Why this result**: each factor's effect in percentage points, compared with an average film.
- **How to raise the chance**: the model tries simple changes (month, budget, runtime, cast, director, release plan) and lists
  the three that help most, with a one-click “Try it”.
- **Compare** up to three saved versions side by side, **copy a link** that reopens the exact film, and **reset**.
- **Check a real film**: search the 831 test films and compare the prediction with what actually happened.
- **For specialists**: metrics on the random and 2023–2026 test sets, confusion matrix and the formula.

The browser computes the prediction from the real trained model (`web/model.json`). Nothing in it is mocked.

---

## 15. Licence and acknowledgements

- Code: **MIT** (see `LICENSE`).
- Data: derived from **English Wikipedia**, shared under **CC BY-SA 4.0**. Thanks to the Wikipedia editors.
- Supervisor: **Varazdat Avetisyan**. Thank you for the guidance throughout the project.
- Course: Machine Learning, Université française en Arménie (UFAR).
