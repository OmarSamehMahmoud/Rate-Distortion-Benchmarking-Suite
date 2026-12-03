import re
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "main.tex"
raw = TEX.read_bytes()
print("BOM:", raw[:3] == b"\xef\xbb\xbf")
for needle in (b"Ball", b"B\xc3\xa9gaint"):
    i = raw.find(needle)
    print(needle, "->", raw[i:i + 16])

src = raw.decode("utf-8")
print("brace totals:", src.count("{"), src.count("}"))
for m in re.finditer(r"\\(?:bmshj|mbt|jtwok)(?![\s{}%])(.{0,12})", src):
    line = src[:m.start()].count("\n") + 1
    print("macro issue line", line, repr(m.group(0)))
