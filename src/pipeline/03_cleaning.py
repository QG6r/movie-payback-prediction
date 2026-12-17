"""3. Data cleaning and source verification

## 3. Data cleaning and source verification
Raw Wikipedia text has to be turned into clean numbers:
1. **Money text → numbers:** "$42–54.7 million" → 48.35 million (middle of a range); if both *gross* and *net* budgets are given, take *net*; other currencies (£, €…) → removed.
2. **Remove re-releases** and films whose cinema run is not finished yet (released after Sept 2026).
3. **Keep only real films** (some pages are TV series etc.).
4. **Keep films that have both budget and box office**, with realistic values.
5. **Source verification:** a number counts as *verified* if it is cited from a trusted site (Box Office Mojo, The Numbers, Variety, Deadline, Hollywood Reporter, Forbes, Reuters, NYT…).
6. **Create the target:** `hit = box office / budget ≥ 2.5`.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
df = raw.drop_duplicates(subset="url").copy()
funnel = [("Scraped pages", len(raw)), ("Without duplicates", len(df))]

# 1. Money text -> numbers
OTHER_CURRENCY = re.compile(r"[£€¥₹]|(?:A|C|NZ|HK|R)\$")
MONEY = re.compile(r"\$\s*(\d[\d,]*(?:\.\d+)?)(?:\s*[–-]\s*\$?\s*(\d[\d,]*(?:\.\d+)?))?\s*(million|billion)?", re.I)

def parse_money(text):
    if not isinstance(text, str) or OTHER_CURRENCY.search(text):
        return np.nan
    t = text.replace("\xa0", " ")
    for segment, label in re.findall(r"(.*?)\((gross|net)\)", t, re.S | re.I):
        if label.lower() == "net":          # gross and net given -> use net
            t = segment
            break
    m = MONEY.search(t)
    if not m:
        return np.nan
    values = [float(v.replace(",", "")) for v in m.group(1, 2) if v]
    scale = {"million": 1e6, "billion": 1e9}.get((m.group(3) or "").lower(), 1)
    if len(values) == 2 and scale > 1 and values[0] >= 1000:   # ambiguous range like "$350,000–1.2 million"
        return np.nan
    return sum(values) / len(values) * scale                    # range -> middle value

df["budget"] = df["Budget"].apply(parse_money)
df["revenue"] = df["Box office"].apply(parse_money)
df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
df["release_year"] = df["release_date"].dt.year
df["runtime"] = pd.to_numeric(df["Running time"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")

# 2-4. Filters
df = df.dropna(subset=["release_date"]);                                funnel.append(("Has release date", len(df)))
df = df[df["release_year"].between(df["list_year"] - 1, df["list_year"])];  funnel.append(("No re-releases", len(df)))
df = df[df["release_date"] < "2026-09-01"];                             funnel.append(("Cinema run finished", len(df)))
df = df[df["categories"].fillna("").str.contains("film", case=False)];  funnel.append(("Is a film", len(df)))
df = df.dropna(subset=["budget", "revenue"]);                           funnel.append(("Has budget and box office", len(df)))
df = df[df["budget"].between(10_000, 6e8) & (df["revenue"] > 0)];       funnel.append(("Realistic values", len(df)))

# 5. Source verification
TRUSTED = ["boxofficemojo", "the-numbers", "variety.com", "deadline.com", "hollywoodreporter", "forbes.com",
           "bloomberg", "reuters", "nytimes", "latimes", "wsj.com", "thewrap", "screendaily",
           "boxofficepro", "boxoffice.com", "imdb.com"]
trusted = lambda s: isinstance(s, str) and any(t in s.lower() for t in TRUSTED)
df["verified"] = df["Budget sources"].apply(trusted) & df["Box office sources"].apply(trusted)

# 6. Target
df["ratio"] = df["revenue"] / df["budget"]
df["hit"] = (df["ratio"] >= 2.5).astype(int)
df.to_csv(CLEAN, index=False)

print(pd.DataFrame(funnel, columns=["Step", "Films left"]).to_string(index=False))
print(f"\nVerified (both numbers from trusted sources): {df['verified'].sum()} of {len(df)} ({df['verified'].mean():.0%})")
print(f"Share of hits: {df['hit'].mean():.1%}")
