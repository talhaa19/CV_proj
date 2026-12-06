"""Compare every entry of references.bib with its registry record.

On 6 December 2026 each DOI was looked up at api.crossref.org/works/<doi>, the
dataset DOI at api.datacite.org/dois/<doi>, and each arXiv identifier at
export.arxiv.org/api/query. Those responses are not committed, because some
Crossref records carry publisher abstracts; anyone can fetch them again from
the same endpoints. This script compares the bibliography with them field by
field (title, year, first author, venue, volume, pages) and writes
CITATION_CHECK.md. An optional second argument adds the link check, a JSON list
of {"url", "status"} objects.

    py -3.14 -I submission_final/04_Verification/check_citations.py <folder with the responses> [links.json]
"""
import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIB = HERE.parent / "01_Report/references.bib"
OUT = HERE / "CITATION_CHECK.md"
FIELD = re.compile(r"(\w+)\s*=\s*\{")


def braced(text, start):
    """Index just past the brace that closes the group opened before `start`."""
    depth, j = 1, start
    while depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return j


def parse_bib(text):
    entries = []
    for m in re.finditer(r"@(\w+)\{([^,\s]+),", text):
        body = text[m.end():braced(text, m.end()) - 1]
        fields, pos = {}, 0
        while (f := FIELD.search(body, pos)):
            end = braced(body, f.end())
            fields[f.group(1).lower()] = body[f.end():end - 1]
            pos = end
        entries.append((m.group(1).lower(), m.group(2), fields))
    return entries


def plain(s):
    s = re.sub(r"\\[`'^\"~=.]\{?(\w)\}?", r"\1", s)  # \"u, \'{e}
    s = re.sub(r"\\[uvHtcdbk]\{(\w)\}", r"\1", s)  # \c{C}, \v{c}
    s = s.replace("{", "").replace("}", "").replace("--", "-").replace("–", "-")
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", plain(s or "").lower()).split())


def family(name):
    """Family name of a 'Last, First' or 'First Last' author string."""
    name = plain(name).strip()
    return name.split(",")[0] if "," in name else name.split()[-1]


def crossref(path):
    m = json.loads(path.read_text(encoding="utf-8"))["message"]
    authors = m.get("author") or [{}]
    first = next((a for a in authors if a.get("sequence") == "first"), authors[0])
    # A journal article can be issued online one year and in print the next; either year is correct.
    years = {m[k]["date-parts"][0][0] for k in ("issued", "published-print", "published-online") if k in m}
    return {"registry": "Crossref", "title": m["title"][0], "year": m["issued"]["date-parts"][0][0], "years": years,
            "first": first.get("family") or first.get("name"), "venue": m.get("container-title", []),
            "volume": m.get("volume"), "pages": m.get("page"), "type": m.get("type")}


def datacite(path):
    a = json.loads(path.read_text(encoding="utf-8"))["data"]["attributes"]
    return a["doi"].lower(), {"registry": "DataCite", "title": a["titles"][0]["title"], "year": a["publicationYear"],
                              "first": a["creators"][0]["familyName"], "venue": [a["publisher"]],
                              "volume": None, "pages": None, "type": a["types"].get("resourceTypeGeneral")}


def arxiv(paths):
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = {}
    for e in (e for p in paths for e in ET.parse(p).getroot().findall("a:entry", ns)):
        ident = re.sub(r"v\d+$", "", e.find("a:id", ns).text.rsplit("/", 1)[-1])
        out[ident] = {"registry": "arXiv", "title": " ".join(e.find("a:title", ns).text.split()),
                      "year": int(e.find("a:published", ns).text[:4]), "first": family(e.find("a:author/a:name", ns).text),
                      "venue": ["arXiv preprint"], "volume": None, "pages": None, "type": "preprint"}
    return out


def mark(ok):
    return "–" if ok is None else ("✓" if ok else "✗")


def compare(kind, f, rec, preprint=False):
    authors = f.get("author", "")
    first_bib = None if authors.startswith("{{") else family(authors.split(" and ")[0])
    first = None if first_bib is None else norm(first_bib) == norm(rec["first"])
    if preprint:  # arXiv version cited next to the DOI of the published paper: title and year may differ
        return {"title": None, "year": None, "first": first, "venue": None, "volume": None, "pages": None}
    t_bib, t_rec = norm(f.get("title")), norm(rec["title"])
    title = True if t_bib == t_rec else ("prefix" if t_bib.startswith(t_rec) or t_rec.startswith(t_bib) else False)
    year = int(f["year"]) in rec.get("years", {int(rec["year"])}) if "year" in f else None
    venue_bib = f.get("journal") or f.get("booktitle")
    venue = None
    if venue_bib and rec["registry"] != "arXiv":
        vb = norm(venue_bib.replace("(", " ").replace(")", " "))
        venue = any(vb in norm(v) or norm(v) in vb for v in rec["venue"])
    vol = None if not (f.get("volume") and rec["volume"]) else norm(f["volume"]) == norm(rec["volume"])
    pages = None if not (f.get("pages") and rec["pages"]) else norm(f["pages"]) == norm(rec["pages"])
    return {"title": title, "year": year, "first": first, "venue": venue, "volume": vol, "pages": pages}


def main(cache, links_path=None):
    cache = Path(cache)
    by_name = {p.name.lower(): p for p in cache.glob("*.json")}
    dc_doi, dc = datacite(cache / "datacite_tcia.json")
    ax = arxiv(sorted(cache.glob("arxiv*.xml")))
    rows, problems, notes = [], [], []
    for kind, key, f in parse_bib(BIB.read_text(encoding="utf-8")):
        note = f.get("note", "")
        doi = re.search(r"doi\.org/([^}\s]+)\}", note)
        arx = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", note)
        url = re.search(r"\\url\{([^}]+)\}", f.get("howpublished", ""))
        checks = []
        if doi:
            d = doi.group(1).lower()
            if d == dc_doi:
                checks.append((f"doi:{doi.group(1)}", dc))
            elif (p := by_name.get(d.replace("/", "_") + ".json")):
                checks.append((f"doi:{doi.group(1)}", crossref(p)))
            else:
                checks.append((f"doi:{doi.group(1)}", None))
        if arx:
            checks.append((f"arXiv:{arx.group(1)}", ax.get(arx.group(1))))
        preprint = bool(doi and arx)
        if not checks:
            rows.append(f"| `{key}` | {url.group(1) if url else '–'} | link only | – | – | – | – | – |")
            continue
        for ident, rec in checks:
            if rec is None:
                problems.append(f"`{key}`: no registry record for {ident}")
                rows.append(f"| `{key}` | {ident} | **missing** | ✗ | ✗ | ✗ | ✗ | ✗ |")
                continue
            c = compare(kind, f, rec, preprint and rec["registry"] == "arXiv")
            title = "✓ (record title is a prefix)" if c["title"] == "prefix" else mark(c["title"])
            if preprint and rec["registry"] == "arXiv":
                title = "– (preprint of the DOI version)"
            volpages = " ".join(x for x in (mark(c["volume"]), mark(c["pages"])) if x != "–") or "–"
            rows.append(f"| `{key}` | {ident} | {rec['registry']} ({rec['type']}) | {title} | {mark(c['year'])} "
                        f"| {mark(c['first'])} | {mark(c['venue'])} | {volpages} |")
            for name, ok in c.items():
                if ok is False:
                    problems.append(f"`{key}` ({ident}): {name} differs. Bibliography: "
                                    f"{plain(str(f.get({'first': 'author', 'venue': 'journal'}.get(name, name)) or f.get('booktitle')))[:120]!r}; "
                                    f"record: {str(rec.get(name) if name != 'first' else rec['first'])[:120]!r}")
            if rec["type"] == "proceedings-article" and kind == "article":
                notes.append(f"`{key}`: the DOI is registered as a proceedings article, the entry is typed @article")
    links = []
    if links_path:
        for r in json.loads(Path(links_path).read_text(encoding="utf-8-sig")):
            links.append(f"| {r['url']} | {r['status']} |")
            if str(r["status"]) != "200":
                problems.append(f"link {r['url']} returned {r['status']}")
    n_checked = sum(1 for r in rows if "link only" not in r)
    lines = ["# Citation check", "",
             "Generated by `check_citations.py` from `01_Report/references.bib` and the registry records fetched on "
             "6 December 2026 (Crossref for DOIs, DataCite for the TCIA dataset DOI, the arXiv API for arXiv "
             "identifiers). ✓ = the bibliography agrees with the record, ✗ = it does not, – = not applicable or not "
             "in the record. Venue is compared by containment, since registries add the year or the series name.", "",
             f"{len(parse_bib(BIB.read_text(encoding='utf-8')))} entries; {n_checked} identifier checks; "
             f"{len(problems)} problems.", "",
             "| Entry | Identifier | Registry (type) | Title | Year | First author | Venue | Volume, pages |",
             "|---|---|---|---|---|---|---|---|", *rows, ""]
    if links:
        lines += ["## Links", "", "HTTP status of each web address the report or the deck cites, fetched with the "
                  "user agent `citation-check/1.0` on 6 December 2026. DOIs and arXiv identifiers are covered by "
                  "the registry lookups above.", "", "| Address | Status |", "|---|---|", *links, ""]
    lines += ["## Problems", ""] + ([f"- {p}" for p in problems] or ["None."]) + [""]
    if notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{n_checked} identifier checks, {len(problems)} problems -> {OUT.name}")
    for p in problems:
        print(" ", p)


if __name__ == "__main__":
    main(*sys.argv[1:3])
