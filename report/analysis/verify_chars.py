from collections import Counter
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "main.tex"
text = p.read_bytes().decode("utf-8")
counter = Counter(ch for ch in text if ord(ch) > 127)
print("non-ascii chars:", {f"U+{ord(ch):04X} {ch}": n for ch, n in counter.items()})
for needle in ("Ball\u00e9", "B\u00e9gaint", "Racap\u00e9"):
    print(needle, text.count(needle))
print("mojibake leftovers:", text.count("\u00c3"), text.count("\ufffd"))
