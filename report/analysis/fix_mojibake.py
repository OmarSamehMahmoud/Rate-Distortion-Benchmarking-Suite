from pathlib import Path

p = Path(__file__).resolve().parents[1] / "main.tex"
raw = p.read_bytes()
text = raw.decode("utf-8")
i = text.find("Ball")
print("context:", repr(text[i:i + 20]))
bad = {"\u00c3\u00a9": "\u00e9", "\u00c3\u00a8": "\u00e8", "\u00c3\u00bc": "\u00fc",
       "\u00c3\u00b6": "\u00f6", "\u00c3\u00a4": "\u00e4", "\u00c3\u0178": "\u00df"}
for wrong, right in bad.items():
    print(repr(wrong), "->", repr(right), "count:", text.count(wrong))
fixed = text
for wrong, right in bad.items():
    fixed = fixed.replace(wrong, right)
if fixed != text:
    p.write_bytes(fixed.encode("utf-8"))
    print("rewritten, changed chars:", sum(text.count(k) for k in bad))
else:
    print("nothing to fix")
