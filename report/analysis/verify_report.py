"""Verify the numeric claims in report/main.tex against the raw per-image CSV."""
import csv
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "e30-m2-clic2021-validation-benchmark" / "benchmark_results.csv"

rows = list(csv.DictReader(CSV.open(encoding="utf-8-sig", newline="")))
print("rows:", len(rows), "images:", len({r["image"] for r in rows}))

groups = {}
for r in rows:
    groups.setdefault((r["codec"], r["setting"]), []).append(r)

print("\n== per setting (mean, sd, cv, bpp min/max, psnr mean/sd, ms-ssim) ==")
agg = {}
for key in sorted(groups):
    g = groups[key]
    bpp = [float(r["bpp"]) for r in g]
    ps = [float(r["psnr_db"]) for r in g]
    ms = [float(r["ms_ssim"]) for r in g]
    lp = [float(r["lpips"]) for r in g]
    enc = [1000 * float(r["encode_time_s"]) for r in g]
    dec = [1000 * float(r["decode_time_s"]) for r in g]
    agg[key] = dict(bpp=st.mean(bpp), bpp_sd=st.pstdev(bpp) if len(bpp) > 1 else 0.0,
                    bpp_min=min(bpp), bpp_max=max(bpp),
                    psnr=st.mean(ps), psnr_sd=st.pstdev(ps),
                    ms=st.mean(ms), lp=st.mean(lp), enc=st.mean(enc), dec=st.mean(dec))
    a = agg[key]
    print(f"{key[0]:<24} {key[1]:<34} bpp={a['bpp']:.4f} sd={a['bpp_sd']:.4f} "
          f"cv={a['bpp_sd'] / a['bpp']:.3f} min={a['bpp_min']:.4f} max={a['bpp_max']:.4f} "
          f"psnr={a['psnr']:.2f} sd={a['psnr_sd']:.2f} range={max(ps) - min(ps):.2f} "
          f"msssim={a['ms']:.4f} lpips={a['lp']:.4f} enc={a['enc']:.2f} dec={a['dec']:.2f}")

print("\n== anchor (quality=5 / ratio=50) per-image extremes ==")
for codec, setting in (("bmshj2018-hyperprior", "quality=5"), ("mbt2018-mean", "quality=5"),
                       ("JPEG2000", "ratio=50.00")):
    g = groups.get((codec, setting))
    if not g:
        continue
    bpp = [float(r["bpp"]) for r in g]
    ps = [float(r["psnr_db"]) for r in g]
    print(f"{codec}: bpp {min(bpp):.4f}..{max(bpp):.4f} ratio={max(bpp) / min(bpp):.2f}x "
          f"psnr {min(ps):.2f}..{max(ps):.2f} spread={max(ps) - min(ps):.2f} dB")

print("\n== settings available ==")
for codec in sorted({r["codec"] for r in rows}):
    print(codec, sorted({r["setting"] for r in rows if r["codec"] == codec}))

print("\n== JPEG2000 log-slopes between consecutive settings ==")
j2k = sorted(((agg[(c, s)]["bpp"], agg[(c, s)]["psnr"]) for (c, s) in agg if c == "JPEG2000"))
for i in range(len(j2k) - 1):
    (b0, p0), (b1, p1) = j2k[i], j2k[i + 1]
    print(f"{b0:.4f}->{b1:.4f} bpp: {(p1 - p0) / (math.log(b1) - math.log(b0)):.2f} dB/log")

print("\n== ratio of learned anchor encode/decode to JPEG ==")
jp = agg[("JPEG", "quality=6")]
for c in ("bmshj2018-hyperprior", "mbt2018-mean", "AVIF", "WEBP", "JPEG2000"):
    a = agg[(c, "quality=5" if c.startswith(("bmshj", "mbt"))
             else "ratio=50.00" if c == "JPEG2000" else "quality=6")]
    print(f"{c}: enc x{a['enc'] / jp['enc']:.0f} dec x{a['dec'] / jp['dec']:.0f}")
