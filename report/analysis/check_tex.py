"""Static sanity checks for report/main.tex (stdlib only)."""
import re
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "main.tex"
src = TEX.read_text(encoding="utf-8")

labels = set(re.findall(r"\\label\{([^}]+)\}", src))
refs = set(re.findall(r"\\ref\{([^}]+)\}", src))
cites = set(re.findall(r"\\cite\{([^}]+)\}", src))
cites = {k.strip() for group in cites for k in group.split(",")}
bibs = set(re.findall(r"\\bibitem\{([^}]+)\}", src))

print("labels:", len(labels), "refs:", len(refs), "cites:", len(cites), "bibitems:", len(bibs))
print("undefined refs:", sorted(refs - labels) or "none")
print("unused labels:", sorted(labels - refs) or "none")
print("missing bibitems:", sorted(cites - bibs) or "none")
print("uncited bibitems:", sorted(bibs - cites) or "none")

begins = re.findall(r"\\begin\{([^}]+)\}", src)
ends = re.findall(r"\\end\{([^}]+)\}", src)
print("env begin/end equal:", len(begins) == len(ends), len(begins), len(ends))
from collections import Counter
print("env mismatch:", {k: (Counter(begins)[k], Counter(ends)[k]) for k in set(begins) | set(ends)
                         if Counter(begins)[k] != Counter(ends)[k]} or "none")

bad_macro = re.findall(r"\\(?:bmshj|mbt|jtwok)(?![\s{}%])", src)
print("macros not followed by space/brace:", bad_macro or "none")

for i, line in enumerate(src.splitlines(), 1):
    if line.count("$") % 2:
        print("odd $ on line", i, ":", line[:90])
    if line.count("{") != line.count("}") and "verbatim" not in line:
        print("brace mismatch line", i, ":", line[:110])
    if any(ord(ch) > 127 for ch in line):
        print("non-ascii line", i, ":", line.strip()[:90])
