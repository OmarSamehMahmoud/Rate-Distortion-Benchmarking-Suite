from pathlib import Path

p = Path(__file__).resolve().parents[1] / "main.tex"
raw = p.read_bytes()
if raw.startswith(b"\xef\xbb\xbf"):
    raw = raw[3:]
    p.write_bytes(raw)
    print("BOM stripped")
else:
    print("no BOM")
text = raw.decode("utf-8")
print("lines:", text.count("\n") + 1)
print("crlf:", b"\r\n" in raw, "lf-only:", b"\r\n" not in raw)
print("utf8 ok, chars:", len(text))
for token in ("Ball\u00e9", "B\u00e9gaint", "Racap\u00e9"):
    print(token, text.count(token))
print("ends with:", repr(text[-40:]))
