"""Minimal FlateDecode text extractor for the M1 reference PDF (no third-party deps)."""
from __future__ import annotations

import re
import sys
import zlib
from pathlib import Path


def decode_pdf_string(raw: bytes) -> str:
    out = []
    i = 0
    escapes = {b"n": "\n", b"r": "\r", b"t": "\t", b"b": "\b", b"f": "\f",
               b"(": "(", b")": ")", b"\\": "\\"}
    while i < len(raw):
        ch = raw[i:i + 1]
        if ch == b"\\":
            nxt = raw[i + 1:i + 2]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
                continue
            if nxt.isdigit():
                code = raw[i + 1:i + 4]
                try:
                    out.append(chr(int(code, 8)))
                    i += 4
                    continue
                except ValueError:
                    pass
            i += 2
            continue
        out.append(chr(raw[i]))
        i += 1
    return "".join(out)


def main(path: Path) -> None:
    data = path.read_bytes()
    streams = re.findall(rb"stream\r?\n(.*?)endstream", data, re.S)
    pages = []
    for stream in streams:
        try:
            body = zlib.decompress(stream)
        except Exception:
            continue
        if b"BT" not in body:
            continue
        text = []
        for block in re.findall(rb"BT(.*?)ET", body, re.S):
            for token in re.finditer(rb"\((?:[^()\\]|\\.)*\)\s*Tj|\[(?:[^\[\]]*)\]\s*TJ", block, re.S):
                chunk = token.group(0)
                if chunk.rstrip().endswith(b"TJ"):
                    pieces = re.findall(rb"\((?:[^()\\]|\\.)*\)", chunk, re.S)
                    text.append("".join(decode_pdf_string(p[1:-1]) for p in pieces))
                else:
                    inner = re.match(rb"\((.*)\)\s*Tj", chunk, re.S)
                    if inner:
                        text.append(decode_pdf_string(inner.group(1)))
        joined = "".join(text)
        if joined.strip():
            pages.append(joined)
    print("\n\n===== PAGE BREAK =====\n\n".join(pages))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
