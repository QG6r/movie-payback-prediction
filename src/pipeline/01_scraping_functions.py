"""2. Data collection — web scraping Wikipedia

## 2. Data collection — web scraping Wikipedia
**Why Wikipedia?** Its robots.txt and the Wikimedia bot policy allow scraping with an identifying User-Agent and pauses between requests. Box-office websites (The Numbers, Box Office Mojo, IMDb) forbid scraping in their terms of use, and TMDB forbids using its data for machine learning.

**How it works**
1. Open the page *"List of American films of YEAR"* for every year 2000–2026 and collect the links to film articles.
2. Open every film article and read its **infobox** (budget, box office, release date, runtime, director, actors, studio…), its **categories** and its first paragraph.
3. For budget and box office, also save **which websites the numbers are cited from** — used later to check how reliable the numbers are.

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
BASE = "https://en.wikipedia.org"
session = requests.Session()
session.headers["User-Agent"] = "StudentMLProject/1.0 (your_email@example.com)"   # Wikimedia asks for a contact

LIST_FIELDS = {"Directed by", "Written by", "Screenplay by", "Produced by", "Starring",
               "Production company", "Production companies", "Distributed by",
               "Country", "Countries", "Language", "Languages", "Based on",
               "Release date", "Release dates"}

def get_soup(url):
    """Download a page and parse it; wait and retry if Wikipedia says 'too many requests' (429)."""
    for attempt in range(3):
        response = session.get(url, timeout=20)
        if response.status_code == 429:
            time.sleep(30)
            continue
        response.raise_for_status()
        return BeautifulSoup(response.text, "html.parser")
    raise RuntimeError("Too many requests")

def film_links(year):
    """All film article links from 'List of American films of YEAR'."""
    soup = get_soup(f"{BASE}/wiki/List_of_American_films_of_{year}")
    links = set()
    for a in soup.select("table.wikitable i a[href]"):
        url = urljoin(BASE, a["href"])
        if urlparse(url).path.startswith("/wiki/"):
            links.add(url)
    return sorted(links)

def cited_sites(soup, cell):
    """Domains of the sources cited next to a value (e.g. variety.com)."""
    sites = set()
    for a in cell.select('sup a[href*="#cite_note"]'):
        note = soup.find(id=a["href"].split("#")[-1])
        if note is None:
            continue
        for link in note.select('a[href^="http"]'):
            host = urlparse(link["href"]).netloc.removeprefix("www.")
            if "archive" not in host and "wikipedia.org" not in host:
                sites.add(host)
                break
    return "|".join(sorted(sites))

def parse_film(url, year):
    """Read one film article: infobox fields, sources, categories, first paragraph."""
    soup = get_soup(url)
    film = {"url": url, "list_year": year}
    h1 = soup.select_one("h1")
    film["title"] = " ".join(h1.get_text().split()) if h1 else None

    box = soup.select_one("table.infobox")
    if box:
        for row in box.select("tr"):
            label, value = row.find("th"), row.find("td")
            if label and value:
                key = " ".join(label.get_text(" ").split())
                if key in ("Budget", "Box office"):
                    film[f"{key} sources"] = cited_sites(soup, value)

    for tag in soup.select("sup, style"):
        tag.decompose()
    for p in soup.select("div.mw-parser-output p"):
        text = " ".join(p.get_text().split())
        if len(text) > 50 and not p.find_parent("table"):
            film["first_paragraph"] = text
            break
    film["categories"] = "|".join(a.get_text(strip=True) for a in soup.select("#mw-normal-catlinks ul a"))

    if box is None:
        return film
    date = box.select_one(".bday")
    film["release_date"] = date.get_text() if date else None
    for row in box.select("tr"):
        label, value = row.find("th"), row.find("td")
        if not label or not value:
            continue
        key = " ".join(" ".join(label.stripped_strings).split())
        film[key] = ("|" if key in LIST_FIELDS else " ").join(value.stripped_strings)
    return film

print("Scraping functions defined")
