"""Static checks for the LaTeX report, usable without a TeX engine.

Checks main.tex and the generated tables for: brace balance, matching
\\begin/\\end environments, labels referenced but never defined, citation keys
missing from references.bib, missing figure/table files, and non-ASCII
characters (the source is kept ASCII so pdfLaTeX, XeTeX and Tectonic all read
it the same way). Exit status 1 if any check fails.

    py -3.14 -I submission_final/04_Verification/lint_report.py <repo root>
"""
import re
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
rep = root / "submission_final" / "01_Report"
tex_files = [rep / "main.tex", *sorted((rep / "tables").glob("tab_*.tex"))]
problems = []


def strip_comments(s: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", s)


for p in tex_files + [rep / "references.bib"]:
    raw = p.read_text(encoding="utf-8")
    for i, line in enumerate(raw.splitlines(), 1):
        bad = [c for c in line if ord(c) > 126]
        if bad:
            problems.append(f"{p.name}:{i}: non-ASCII {''.join(sorted(set(bad)))!r}")
    body = strip_comments(raw) if p.suffix == ".tex" else raw
    depth = 0
    for i, line in enumerate(body.splitlines(), 1):
        clean = line.replace(r"\{", "").replace(r"\}", "")
        depth += clean.count("{") - clean.count("}")
        if depth < 0:
            problems.append(f"{p.name}:{i}: closing brace without opening")
            depth = 0
    if depth:
        problems.append(f"{p.name}: {depth} unclosed brace(s)")

main = strip_comments((rep / "main.tex").read_text(encoding="utf-8"))
everything = main + "".join(strip_comments(t.read_text(encoding="utf-8")) for t in tex_files[1:])

stack = []
for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", everything):
    kind, env = m.groups()
    if kind == "begin":
        stack.append(env)
    elif not stack or stack[-1] != env:
        problems.append(f"\\end{{{env}}} does not match \\begin{{{stack[-1] if stack else None}}}")
    else:
        stack.pop()
if stack:
    problems.append(f"unclosed environments: {stack}")

labels = set(re.findall(r"\\label\{([^}]+)\}", everything))
refs = set()
for m in re.finditer(r"\\(?:ref|cref|Cref|eqref|autoref)\{([^}]+)\}", everything):
    refs.update(k.strip() for k in m.group(1).split(","))
for r in sorted(refs - labels):
    problems.append(f"reference to undefined label {r}")
for lab in sorted(labels - refs):
    print(f"note: label {lab} is never referenced")

bib = (rep / "references.bib").read_text(encoding="utf-8")
keys = set(re.findall(r"@\w+\{([^,]+),", bib))
cites = set()
for m in re.finditer(r"\\cite[tp]?\*?(?:\[[^\]]*\])?\{([^}]+)\}", everything):
    cites.update(k.strip() for k in m.group(1).split(","))
for c in sorted(cites - keys):
    problems.append(f"citation key {c} not in references.bib")
for k in sorted(keys - cites):
    problems.append(f"bib entry {k} is never cited")

for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", everything):
    if not (rep / m.group(1)).exists():
        problems.append(f"missing figure file {m.group(1)}")
for m in re.finditer(r"\\input\{([^}]+)\}", everything):
    f = m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex"
    if not (rep / f).exists():
        problems.append(f"missing input file {f}")

floats = re.findall(r"\\begin\{(figure\*?|table\*?)\}", main)
print(f"{len(cites)} citations, {len(keys)} bib entries, {len(labels)} labels, "
      f"{sum(f.startswith('figure') for f in floats)} figures, {sum(f.startswith('table') for f in floats)} tables")
words = len(re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", main)))
print(f"about {words} words in main.tex (commands removed)")
if problems:
    print("PROBLEMS:")
    print("\n".join("  " + p for p in problems))
    sys.exit(1)
print("lint: no problems")
