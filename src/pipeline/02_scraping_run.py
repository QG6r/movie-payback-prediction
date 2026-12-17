"""2. Data collection — web scraping Wikipedia

## 2. Data collection — web scraping Wikipedia
**Why Wikipedia?** Its robots.txt and the Wikimedia bot policy allow scraping with an identifying User-Agent and pauses between requests. Box-office websites (The Numbers, Box Office Mojo, IMDb) forbid scraping in their terms of use, and TMDB forbids using its data for machine learning.

**How it works**
1. Open the page *"List of American films of YEAR"* for every year 2000–2026 and collect the links to film articles.
2. Open every film article and read its **infobox** (budget, box office, release date, runtime, director, actors, studio…), its **categories** and its first paragraph.
3. For budget and box office, also save **which websites the numbers are cited from** — used later to check how reliable the numbers are.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
RUN_SCRAPING = os.environ.get("RUN_SCRAPING", "0") == "1"   # RUN_SCRAPING=1 to scrape again (2–3 hours)

if RUN_SCRAPING:
    rows = pd.read_csv(RAW).to_dict("records") if os.path.exists(RAW) else []
    done = {row["url"] for row in rows}                  # resume: skip films already saved
    for year in range(2000, 2027):
        for url in film_links(year):
            if url in done:
                continue
            try:
                rows.append(parse_film(url, year)); done.add(url)
            except Exception as e:
                print("Error:", url, e)
            if len(rows) % 100 == 0:
                pd.DataFrame(rows).to_csv(RAW, index=False)   # save progress every 100 films
            time.sleep(0.5)                                   # be polite to Wikipedia
        pd.DataFrame(rows).to_csv(RAW, index=False)
        print(year, "done, total:", len(rows))
else:
    print("Scraping skipped — using the saved file", RAW)

raw = pd.read_csv(RAW, low_memory=False)
print(f"Raw data: {raw.shape[0]} pages × {raw.shape[1]} columns")
