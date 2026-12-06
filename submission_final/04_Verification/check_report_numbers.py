"""Audit every number in the report text (and, with --deck, the defense deck) against the experiment artifacts.

All numeric values in the artifacts below are flattened, and each is expanded
into the renderings a document can legitimately use (rounded to 0-4 decimals,
mm3 shown as mL, fractions shown as percent). Every number in main.tex and the
generated tables is then looked up. A number with no artifact match is listed
for manual review together with the reason it is allowed (structural values
such as years, section numbers or protocol constants are whitelisted with an
explanation). Output: report_number_audit.md next to this script.

    .venv/Scripts/python.exe submission_final/04_Verification/check_report_numbers.py

Deck mode reads the slide text and speaker notes of the defense deck (needs
python-pptx), checks every time of day against the artifact timestamps and the
commit times of the hashes the deck names (git show), and sums the TIME lines
of the notes. Output: deck_number_audit.md next to this script.

    py -3 submission_final/04_Verification/check_report_numbers.py --deck

Docs mode applies the deck's checks to the defense guide and demo script
(markdown). Code blocks, code spans (file paths, line numbers, identifiers),
display equations, link targets and m:ss timeline marks are skipped; prose,
tables and inline maths are checked. Output: docs_number_audit.md.

    .venv/Scripts/python.exe submission_final/04_Verification/check_report_numbers.py --docs
"""
import argparse
import json
import math
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REP = ROOT / "submission_final/01_Report"
DECK = ROOT / "submission_final/02_Presentation/OncoScope3D_Final_Defense.pptx"
SOURCES = {
    "evidence": HERE / "evidence/evidence_values.json",
    "v1_validation": ROOT / "artifacts/spatial_refinement/validation_summary.json",
    "v1_test": ROOT / "artifacts/spatial_refinement/test_summary.json",
    "v1_lost_lesions": ROOT / "artifacts/spatial_refinement/lost_lesions.json",
    "v1_selected": ROOT / "configs/spatial_refinement_selected.json",
    "v2": ROOT / "artifacts/spatial_refinement/confirmatory_v2/summary.json",
    "figure_cases": REP / "figures/figure_cases.json",
    "extra": HERE / "evidence/derived_values.json",
}
DECK_SOURCES = {**SOURCES, "deck_assets": ROOT / "submission_final/02_Presentation/assets/manifest.json"}

# Values that are not measurements: protocol constants, structure, citations.
WHITELIST = {
    "0": "zero / axis bound", "1": "count or constant", "2": "count or constant", "3": "count or label id",
    "4": "four sequences", "5": "slice index / count", "6": "count", "7": "count", "8": "8 validation patients",
    "9": "count", "10": "count", "11": "teacher epochs / lost matches", "12": "count", "13": "v1 test patients",
    "14": "best student epoch (1-based)", "15": "15 combinations", "16": "student epochs / validation cases",
    "20": "Eq. 20 of the paper", "24": "validation patients", "25": "sliding-window overlap 25%",
    "26": "v1 cases / v2 patients", "32": "K graph nodes", "34": "fig 8 slice", "39": "test patients",
    "40": "v2 cases with higher Dice", "42": "bootstrap / split seed", "43": "split seed", "47": "cached patients",
    "50": "t_core / v2 cases with lower FP", "52": "v2 cases", "56": "v1 matched lesions (A)", "64": "patch size",
    "76": "fig 6 slice", "79": "fig 6 slice", "80": "paper split", "90": "fig 7 slice", "94": "cached cases",
    "96": "patch size", "100": "v2 matched lesions", "120": "student observations", "128": "patch size / channels",
    "137": "training patients", "160": "paper input size", "168": "paper input size", "178": "v1 GT lesions",
    "192": "paper input size", "200": "patients", "250": "t_edema", "326": "v2 GT lesions", "1000": "t_edema / resamples",
    "2002": "dataset checks", "2015": "year", "2016": "year", "2017": "year", "2018": "year", "2019": "year",
    "2020": "year", "2021": "year", "2022": "year", "2023": "year", "2024": "year", "2026": "year / course",
    "10000": "bootstrap resamples", "20261206": "training seed", "0.5": "gate / decoding threshold",
    "0.8": "adjacency threshold tau", "0.001": "tie tolerance / axis", "0.004": "forest axis bound",
    "0.003": "forest axis description", "0.4": "percentage-point bound of the forest axis", "16": "channels",
    "3.2": "CPU clock GHz (hardware)", "2.15": "PyTorch version", "1.6.2": "MONAI version", "352": "tests passed",
    "13": "tests skipped / v1 patients", "7.10": "paper parameter count", "82": "paper ms per volume",
    "70.87": "paper Table 9", "63.43": "paper Table 9", "68.48": "paper Table 9", "53.50": "paper Table 9",
    "1.75": "active parameters (derived_values.json)", "84": "derived: 1000 epochs x 137 x 53.1 s",
    "0.25": "ED Dice bound (tab_combinations)", "0.19": "ED Dice bound (tab_combinations)",
    "0.30": "unused", "98": "100 - 2.2 (share of FP volume inside the foreground)", "31": "100/326 pooled",
    "0.07": "0.0007 as percentage points", "0.4%": "0.0007/0.1640",
    "0.97": "LaTeX figure width", "02": "project id Prj-02", "08": "UTC hour of the v1 freeze (selected.json)",
    "09": "UTC hour of the v2 pre-registration commit and run (summary.json)", "00090": "patient id",
    "00106": "patient id", "00124": "patient id", "00140": "patient id", "00164": "patient id",
    "256": "SHA-256", "2091": "roll number 23i-2091", "2609": "roll number 23i-2609", "3470": "CPU model i5-3470",
}
# Deck-only structure: axis ticks, thresholds and identifiers that appear on slides but not in the report.
DECK_WHITELIST = {
    **WHITELIST,
    "18": "group G-18",
    "0.0001": "threshold; build_deck.js asserts every ET Dice without T1Gd is below it",
    "0.002": "forest-plot axis tick", "0.3": "gate-chart axis tick", "0.6": "gate-chart axis tick",
    "0.7": "gate-chart axis tick", "95": "95% interval", "97": "97.5th percentile of the bootstrap",
    "24": "validation patients; in the slide 10 notes also the 24 s from the v2 commit (09:49:31) to run start "
          "(09:49:55)",
}
DOCS = [ROOT / "submission_final/03_Defense/DEFENSE_GUIDE.md", ROOT / "submission_final/03_Defense/DEMO_SCRIPT.md"]
DOCS_WHITELIST = {
    **DECK_WHITELIST,
    "10": "count; in the demo script also a 10-second limit on live debugging",
    "20": "Eq. 20 of the paper; in the demo script a 20-second restart limit",
    "26": "v1 cases / v2 patients; also 26-connectivity of components",
    "90": "fig 7 slice; also the 90-character folder-path limit of the portable demo (PORTABLE_DEMO.md)",
    "503": "HTTP status code of the whole-body endpoint (oncoscope/api/main.py)",
    "2.5": "2.5th percentile of the bootstrap", "97.5": "97.5th percentile of the bootstrap",
    "00096": "patient id (lost-lesion audit)", "00100": "patient id (portable demo sample)",
    "00139": "patient id (lost-lesion audit)", "00206": "patient id (lost-lesion audit)",
}
NUM_RE = r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w])"
TIME_RE = re.compile(r"(?<![\d:])(\d{2}:\d{2}:\d{2})(?![\d:])")
ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}[{i}]")
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)) and math.isfinite(obj):
        yield prefix, float(obj)
    elif isinstance(obj, str):
        try:
            v = float(obj)
            if math.isfinite(v):
                yield prefix, v
        except ValueError:
            pass


def renderings(v):
    # Ordered (dict, not set): a set's order changes with PYTHONHASHSEED, so the "first match" column did too.
    out = {}
    for scale, tag in ((1, ""), (1e-3, " (mm3->mL)"), (100, " (x100 %)")):
        x = v * scale
        for nd in range(0, 5):
            out.setdefault((f"{abs(x):.{nd}f}", tag), None)
    return list(out)


def build_index(sources):
    index = {}
    for name, path in sources.items():
        if not path.exists():
            continue
        for key, val in flatten(json.loads(path.read_text())):
            for s, tag in renderings(val):
                index.setdefault(s, []).append(f"{name}:{key}{tag}")
    return index


def lookup(nums, index, whitelist):
    rows, unmatched = [], []
    for n in sorted(set(nums), key=lambda s: (float(s), s)):
        hits = index.get(n, [])
        if hits:
            rows.append((n, len(hits), f"`{hits[0]}`"))
        elif n in whitelist:
            rows.append((n, None, f"allowed: {whitelist[n]}"))
        else:
            unmatched.append(n)
            rows.append((n, None, "**UNMATCHED**"))
    return rows, unmatched


def report_audit():
    index = build_index(SOURCES)
    text = (REP / "main.tex").read_text(encoding="utf-8")
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\\(cite|ref|cref|Cref|label|path|url|href|includegraphics|input)\{[^}]*\}", " ", text)
    text = text.replace("{,}", "")
    nums = re.findall(NUM_RE, text)
    rows, unmatched = lookup(nums, index, WHITELIST)
    out = ["# Report number audit", "",
           "Every number in `01_Report/main.tex` (prose, captions, hand-written tables) looked up in the artifacts.",
           "Generated tables (`tables/tab_*.tex`) are written by `make_tables.py` directly from the artifacts.", "",
           f"Numbers checked: {len(set(nums))}; unmatched: {len(unmatched)}", "",
           "| Number | Artifact hits | First match / reason |", "|---|---|---|",
           *[f"| {n} | {h if h else '--'} | {r} |" for n, h, r in rows], ""]
    (HERE / "report_number_audit.md").write_text("\n".join(out), encoding="utf-8")
    print(f"{len(set(nums))} distinct numbers, {len(unmatched)} unmatched: {unmatched}")


def to_utc_hms(iso):
    return datetime.fromisoformat(iso).astimezone(timezone.utc).strftime("%H:%M:%S")


def known_times(sources, text):
    """Times of day the deck may show: artifact timestamps, and commit times of the hashes named in the text."""
    known, commits = {}, []
    for name, path in sources.items():
        if not path.exists():
            continue
        stack = [(name, json.loads(path.read_text()))]
        while stack:
            key, obj = stack.pop()
            if isinstance(obj, dict):
                stack.extend((f"{key}.{k}", v) for k, v in obj.items())
            elif isinstance(obj, list):
                stack.extend((f"{key}[{i}]", v) for i, v in enumerate(obj))
            elif isinstance(obj, str) and ISO_RE.match(obj):
                known.setdefault(to_utc_hms(obj), f"`{key}` = {obj}")
    for h in sorted(set(re.findall(r"(?<![0-9a-f])[0-9a-f]{7}(?![0-9a-f])", text))):
        if not (re.search(r"\d", h) and re.search(r"[a-f]", h)):
            continue
        r = subprocess.run(["git", "-C", str(ROOT), "show", "-s", "--format=%H %cI %s", h],
                           capture_output=True, text=True)
        if r.returncode != 0:
            commits.append((h, None, "**not a commit in this repository**"))
            continue
        full, when, subject = r.stdout.strip().split(" ", 2)
        commits.append((h, when, subject))
        known.setdefault(to_utc_hms(when), f"commit {h} at {when}")
    return known, commits


def deck_text(path):
    from pptx import Presentation  # deck mode only

    slides = []
    for slide in Presentation(str(path)).slides:
        texts = [sh.text_frame.text for sh in slide.shapes if sh.has_text_frame]
        notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        slides.append(("\n".join(texts), notes))
    return slides


def deck_audit(path):
    index = build_index(DECK_SOURCES)
    slides = deck_text(path)
    where, times, timing = {}, [], []
    all_text = "\n".join(t + "\n" + n for t, n in slides)
    known, commits = known_times(DECK_SOURCES, all_text)
    for i, (txt, notes) in enumerate(slides, 1):
        time_line = next((ln for ln in notes.splitlines() if ln.startswith("TIME:")), "")
        say = next((ln for ln in notes.splitlines() if ln.startswith("SAY:")), "")
        durations = [int(m) * 60 + int(s) for m, s in re.findall(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])", time_line)]
        timing.append((i, time_line.removeprefix("TIME:").strip(), sum(durations), len(say.split()) - 1))
        body = txt + "\n" + "\n".join(ln for ln in notes.splitlines() if not ln.startswith("TIME:"))
        for t in TIME_RE.findall(body):
            times.append((i, t, known.get(t)))
        body = TIME_RE.sub(" ", body)
        body = re.sub(r"(?<=\d),(?=\d{3}\b)", "", body)  # 1,577 -> 1577
        for n in re.findall(NUM_RE, body):
            where.setdefault(n, set()).add(i)
    rows, unmatched = lookup(list(where), index, DECK_WHITELIST)
    bad_times = [t for t in times if t[2] is None]
    bad_commits = [c for c in commits if c[1] is None]
    total = sum(t[2] for t in timing)
    out = ["# Deck number audit", "",
           f"Every number in the slide text and speaker notes of `{path.relative_to(ROOT).as_posix()}`, looked up in "
           "the artifacts with the same rules as the report audit. Chart series are not listed: `build_deck.js` "
           "writes them from `evidence_values.json`, and it fails the build when a summarising sentence on a slide "
           "no longer matches the artifacts (its `check()` calls).", "",
           f"Numbers checked: {len(where)}; unmatched: {len(unmatched)}. Times of day checked: {len(times)}; "
           f"unverified: {len(bad_times)}. Commit hashes checked: {len(commits)}; unknown: {len(bad_commits)}.", "",
           "## Times of day", "", "| Slide | Time (UTC) | Source |", "|---|---|---|",
           *[f"| {i} | {t} | {src or '**UNVERIFIED**'} |" for i, t, src in times], "",
           "## Commits named in the deck", "", "| Hash | Committed | Subject |", "|---|---|---|",
           *[f"| {h} | {w or '--'} | {s} |" for h, w, s in commits], "",
           "## Speaking time (TIME lines of the notes)", "",
           "| Slide | TIME line | Seconds | Words in SAY |", "|---|---|---|---|",
           *[f"| {i} | {t} | {s} | {w} |" for i, t, s, w in timing],
           f"| Total | | {total} ({total // 60}:{total % 60:02d}) | {sum(t[3] for t in timing)} |", "",
           "## Numbers", "", "| Number | Slides | Artifact hits | First match / reason |", "|---|---|---|---|",
           *[f"| {n} | {', '.join(map(str, sorted(where[n])))} | {h if h else '--'} | {r} |" for n, h, r in rows], ""]
    (HERE / "deck_number_audit.md").write_text("\n".join(out), encoding="utf-8")
    print(f"{len(where)} distinct numbers, {len(unmatched)} unmatched: {unmatched}")
    print(f"{len(times)} times, unverified: {bad_times}; commits: {[(h, w) for h, w, _ in commits]}")
    print(f"speaking time {total // 60}:{total % 60:02d}")


def doc_body(raw):
    """Prose, tables and inline maths of a markdown file; everything that is code or an address is dropped."""
    text = re.sub(r"```.*?```", " ", raw, flags=re.S)  # diagrams and commands
    text = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.S)  # display equations (constants only)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)  # generator markers
    text = re.sub(r"`[^`\n]*`", " ", text)  # file paths, line numbers, identifiers
    text = re.sub(r"(?<![\w:]):\d+\b", " ", text)  # line references after an identifier, e.g. `GARM` :220
    text = re.sub(r"\]\([^)]*\)", "]", text)  # link targets
    return re.sub(r"https?://\S+", " ", text)


def docs_audit(paths):
    index = build_index(DECK_SOURCES)
    raws = {p: p.read_text(encoding="utf-8") for p in paths}
    known, commits = known_times(DECK_SOURCES, "\n".join(raws.values()))
    where, times = {}, []
    for p, raw in raws.items():
        name = p.name
        body = doc_body(raw)
        for t in TIME_RE.findall(body):
            times.append((name, t, known.get(t)))
        body = TIME_RE.sub(" ", body)
        body = re.sub(r"(?<![\d:])\d{1,2}:\d{2}(?![\d:])", " ", body)  # demo timeline marks such as 0:15
        body = re.sub(r"(?<=\d),(?=\d{3}\b)", "", body)
        for n in re.findall(NUM_RE, body):
            where.setdefault(n, set()).add(name)
    rows, unmatched = lookup(list(where), index, DOCS_WHITELIST)
    bad_times = [t for t in times if t[2] is None]
    bad_commits = [c for c in commits if c[1] is None]
    out = ["# Defense documents number audit", "",
           "Every number in " + ", ".join(f"`{p.relative_to(ROOT).as_posix()}`" for p in paths) + ", looked up in "
           "the artifacts with the same rules as the report and deck audits. Skipped: code blocks, code spans (file "
           "paths, line numbers, identifiers), display equations, link targets and the m:ss marks of the demo "
           "timeline. The guide's Appendix B to E tables are written by `03_Defense/make_guide_tables.py` from the "
           "artifacts and are checked here as well.", "",
           f"Numbers checked: {len(where)}; unmatched: {len(unmatched)}. Times of day checked: {len(times)}; "
           f"unverified: {len(bad_times)}. Commit hashes checked: {len(commits)}; unknown: {len(bad_commits)}.", "",
           "## Times of day", "", "| Document | Time (UTC) | Source |", "|---|---|---|",
           *[f"| {d} | {t} | {src or '**UNVERIFIED**'} |" for d, t, src in times], "",
           "## Commits named", "", "| Hash | Committed | Subject |", "|---|---|---|",
           *[f"| {h} | {w or '--'} | {s} |" for h, w, s in commits], "",
           "## Numbers", "", "| Number | Documents | Artifact hits | First match / reason |", "|---|---|---|---|",
           *[f"| {n} | {', '.join(sorted(where[n]))} | {h if h else '--'} | {r} |" for n, h, r in rows], ""]
    (HERE / "docs_number_audit.md").write_text("\n".join(out), encoding="utf-8")
    print(f"{len(where)} distinct numbers, {len(unmatched)} unmatched: {unmatched}")
    print(f"{len(times)} times, unverified: {bad_times}; commits: {[(h, w) for h, w, _ in commits]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--deck", nargs="?", const=str(DECK), help="audit the defense deck instead of the report")
    ap.add_argument("--docs", action="store_true", help="audit the defense guide and demo script")
    args = ap.parse_args()
    if args.deck:
        deck_audit(Path(args.deck).resolve())
    elif args.docs:
        docs_audit(DOCS)
    else:
        report_audit()
