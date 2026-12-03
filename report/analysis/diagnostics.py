"""Ad-hoc diagnostics for the report narrative (stdlib only)."""
import collections
import math
import statistics as st

import csv

ROOT = __file__.rsplit("\\analysis\\", 1)[0]
rows = [r for r in csv.DictReader(open(ROOT + r"\..\e30-m2-clic2021-validation-benchmark\benchmark_results.csv", encoding="utf-8-sig"))]
anchor = {
    "JPEG": "quality=6",
    "JPEG2000": "target_compression_ratio=50.00",
    "WEBP": "quality=6",
    "AVIF": "quality=6",
    "bmshj2018-hyperprior": "quality=5",
    "mbt2018-mean": "quality=5",
}
per = collections.defaultdict(dict)
for r in rows:
    if anchor.get(r["codec"]) == r["setting"]:
        per[r["image"].split("\\")[-1]][r["codec"]] = r

for c in anchor:
    b = [float(per[k][c]["bpp"]) for k in per]
    print(f"{c:24s} bpp min={min(b):.4f} max={max(b):.4f} cv={st.stdev(b) / st.fmean(b):.3f}")

print()
for c in ("bmshj2018-hyperprior", "mbt2018-mean"):
    d = sorted((float(per[k][c]["psnr_db"]) - float(per[k]["JPEG2000"]["psnr_db"]), k) for k in per)
    print(c, "losses:")
    for v, k in d[:6]:
        print(f"   {k:32s} {v:+.2f} dB  (bpp {float(per[k][c]['bpp']):.4f} vs {float(per[k]['JPEG2000']['bpp']):.4f})")
    print("  top gains:", ", ".join(f"{k} {v:+.2f}" for v, k in d[-3:]))



# ---- equivalent-rate estimates for the discussion -----------------------
def _j2k_grid():
    return [
        (0.2398, 29.750), (0.4797, 31.989), (0.7197, 33.463),
        (0.9597, 34.601), (1.1995, 35.531), (1.4397, 36.354),
    ]


def _rate_for(psnr):
    grid = _j2k_grid()
    for (b0, p0), (b1, p1) in zip(grid, grid[1:]):
        if p0 <= psnr <= p1:
            frac = (psnr - p0) / (p1 - p0)
            return math.exp(math.log(b0) + frac * (math.log(b1) - math.log(b0)))
    raise ValueError(psnr)


for _label, _psnr, _bpp in (("bmshj", 35.653, 0.4915), ("mbt", 35.970, 0.4845)):
    _need = _rate_for(_psnr)
    print(f"{_label}: JPEG2000 needs {_need:.3f} bpp for {_psnr:.2f} dB -> {_need / _bpp:.2f}x the learned rate")
