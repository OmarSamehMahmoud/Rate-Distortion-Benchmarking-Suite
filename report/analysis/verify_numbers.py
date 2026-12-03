"""Verify every numeric claim in report/main.tex against the raw per-image CSVs.

Standard library only. Writes report/build/vcheck.txt (also prints it) so the
results can be diffed against the text of the report.
"""
from __future__ import annotations

import csv
import math
import statistics as st

from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLIC = ROOT / "e30-m2-clic2021-validation-benchmark" / "benchmark_results.csv"
KODAK = ROOT / "results" / "kodak" / "benchmark_results.csv"
OUT = Path(__file__).resolve().parents[1] / "build" / "vcheck.txt"

CLASSICAL = ["JPEG", "JPEG2000", "WEBP", "AVIF"]
LEARNED = ["bmshj2018-hyperprior", "mbt2018-mean"]
ORDER = CLASSICAL + LEARNED
ANCHOR_TARGET = 0.48

lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def num(row: dict, field: str) -> float | None:
    value = row.get(field)
    if value in (None, ""):
        return None
    return float(value)


def rank(setting: str) -> float:
    try:
        return float(setting.split("=")[-1])
    except ValueError:
        return 0.0


def group(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    out: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        out[(row["codec"], row["setting"])].append(row)
    return out


def stats_for(items: list[dict], field: str) -> tuple[float, float]:
    vals = [v for v in (num(r, field) for r in items) if v is not None]
    if not vals:
        return float("nan"), float("nan")
    return st.fmean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


def interp(points: list[tuple[float, float]], target: float) -> float | None:
    pts = sorted(points)
    dedup: list[tuple[float, float]] = []
    for bpp, psnr in pts:
        if dedup and abs(math.log(bpp) - math.log(dedup[-1][0])) < 2e-3:
            continue
        dedup.append((bpp, psnr))
    if target < dedup[0][0] * 0.999 or target > dedup[-1][0] * 1.001:
        return None
    for (b0, p0), (b1, p1) in zip(dedup, dedup[1:]):
        if b0 <= target <= b1:
            frac = (math.log(target) - math.log(b0)) / (math.log(b1) - math.log(b0))
            return p0 + frac * (p1 - p0)
    return dedup[-1][1]


def rate_for_psnr(points: list[tuple[float, float]], psnr_target: float) -> float | None:
    """Invert the monotone RD curve: bpp needed for a given PSNR.

    Matches the protocol of Section~\\ref{sec:matching}: PSNR is linear in log(bpp),
    so the inverse is exponential in PSNR between the two bracketing points.
    """
    pts = sorted(points)
    for (b0, p0), (b1, p1) in zip(pts, pts[1:]):
        if p0 <= psnr_target <= p1:
            frac = (psnr_target - p0) / (p1 - p0)
            return math.exp(math.log(b0) + frac * (math.log(b1) - math.log(b0)))
    return None



# ----------------------------------------------------------------- CLIC ------
clic = load(CLIC)
g = group(clic)
images: dict[str, dict] = {}
for row in clic:
    images.setdefault(Path(row["image"]).name, {"w": int(row["width"]), "h": int(row["height"])})

say("=" * 78)
say("CLIC 2021 professional validation")
say("=" * 78)
say(f"rows={len(clic)} images={len(images)} codecs={len({r['codec'] for r in clic})}")
say("status counts: " + str({s: sum(1 for r in clic if r["status"] == s) for s in {r["status"] for r in clic}}))
missing = {f: sum(1 for r in clic if r.get(f) in (None, "")) for f in
           ("bpp", "psnr_db", "ms_ssim", "lpips", "encode_time_s", "decode_time_s")}
say(f"empty fields: {missing}")
say(f"metric_notes non-empty: {sum(1 for r in clic if r.get('metric_notes'))}")

total_px = sum(v["w"] * v["h"] for v in images.values())
pairs = sorted({(v["w"], v["h"]) for v in images.values()}, key=lambda wh: wh[0] * wh[1])
say(f"total Mpx={total_px / 1e6:.2f} mean Mpx={total_px / 1e6 / len(images):.3f}")
say(f"distinct resolutions={len(pairs)} smallest={pairs[0][0]}x{pairs[0][1]} largest={pairs[-1][0]}x{pairs[-1][1]}")
counts: dict[str, int] = defaultdict(int)
for v in images.values():
    counts[f"{v['w']}x{v['h']}"] += 1
say("resolution histogram: " + ", ".join(f"{k}:{v}" for k, v in
    sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]))

say()
say("-- per operating point (mean over 41 images) --")
say(f"{'codec':<22}{'setting':<32}{'bpp':>9}{'sd':>9}{'cv%':>7}{'psnr':>8}{'sd':>7}"
    f"{'msssim':>8}{'lpips':>8}{'enc ms':>10}{'dec ms':>10}{'load ms':>9}")
agg: dict[tuple[str, str], dict] = {}
for key in sorted(g, key=lambda k: (ORDER.index(k[0]), rank(k[1]))):
    items = g[key]
    bpp, bpp_sd = stats_for(items, "bpp")
    psnr, psnr_sd = stats_for(items, "psnr_db")
    ms, _ = stats_for(items, "ms_ssim")
    lp, _ = stats_for(items, "lpips")
    enc, _ = stats_for(items, "encode_time_s")
    dec, _ = stats_for(items, "decode_time_s")
    load_ms, _ = stats_for(items, "model_load_time_s")
    agg[key] = dict(bpp=bpp, bpp_sd=bpp_sd, psnr=psnr, psnr_sd=psnr_sd, ms=ms, lp=lp,
                    enc=1000 * enc, dec=1000 * dec, load=1000 * load_ms)
    a = agg[key]
    say(f"{key[0]:<22}{key[1]:<32}{a['bpp']:>9.4f}{a['bpp_sd']:>9.4f}"
        f"{100 * a['bpp_sd'] / a['bpp']:>7.1f}{a['psnr']:>8.2f}{a['psnr_sd']:>7.2f}"
        f"{a['ms']:>8.4f}{a['lp']:>8.4f}{a['enc']:>10.2f}{a['dec']:>10.2f}{a['load']:>9.1f}")

say()
say("-- anchor: nearest measured mean bpp to 0.48 per codec --")
anchors = {}
for codec in ORDER:
    anchors[codec] = min((abs(agg[(c, s)]["bpp"] - ANCHOR_TARGET), s)
                         for (c, s) in agg if c == codec)[1]
ref = agg[("JPEG2000", anchors["JPEG2000"])]
say(f"reference JPEG2000 {anchors['JPEG2000']}: bpp={ref['bpp']:.4f} psnr={ref['psnr']:.3f} "
    f"msssim={ref['ms']:.4f} lpips={ref['lp']:.4f} enc={ref['enc']:.2f} dec={ref['dec']:.2f}")
for codec in ORDER:
    a = agg[(codec, anchors[codec])]
    eps = 100 * (a["bpp"] - ref["bpp"]) / ref["bpp"]
    say(f"{codec:<22}{anchors[codec]:<22}bpp={a['bpp']:.4f} eps={eps:+.2f}% psnr={a['psnr']:.3f} "
        f"dPSNR={a['psnr'] - ref['psnr']:+.2f} msssim={a['ms']:.4f} lpips={a['lp']:.4f} "
        f"enc={a['enc']:.2f} dec={a['dec']:.2f}")

say()
say("-- LPIPS change at the anchor --")
for codec in LEARNED:
    a = agg[(codec, anchors[codec])]
    say(f"{codec}: lpips {ref['lp']:.4f} -> {a['lp']:.4f} = {100 * (a['lp'] - ref['lp']) / ref['lp']:+.1f}%")

say()
say("-- per-image delta PSNR vs JPEG2000 anchor --")
per_image: dict[str, dict[str, dict]] = defaultdict(dict)
for codec in ORDER:
    for row in g[(codec, anchors[codec])]:
        per_image[Path(row["image"]).name][codec] = row
wins = {}
for codec in LEARNED:
    deltas = [(n, float(per_image[n][codec]["psnr_db"]) - float(per_image[n]["JPEG2000"]["psnr_db"]))
              for n in per_image if codec in per_image[n] and "JPEG2000" in per_image[n]]
    worse = [(n, d) for n, d in deltas if d <= 0]
    wins[codec] = dict(mean=st.fmean([d for _, d in deltas]), min=min(d for _, d in deltas),
                       max=max(d for _, d in deltas),
                       better=sum(1 for _, d in deltas if d > 0), worse=len(worse))
    say(f"{codec}: mean={wins[codec]['mean']:+.2f} min={wins[codec]['min']:+.2f} "
        f"max={wins[codec]['max']:+.2f} better={wins[codec]['better']} worse={wins[codec]['worse']}")
    for n, d in sorted(worse, key=lambda x: x[1]):
        b = float(per_image[n][codec]["bpp"])
        say(f"    worse: {Path(n).stem:<30} dPSNR={d:+.2f} bpp={b:.4f} "
            f"({100 * b / ref['bpp']:.0f}% of reference)")
    if worse:
        bb = [float(per_image[n][codec]["bpp"]) for n, _ in worse]
        say(f"    losing-image bpp range: {min(bb):.4f}..{max(bb):.4f} "
            f"({100 * min(bb) / ref['bpp']:.0f}%..{100 * max(bb) / ref['bpp']:.0f}%)")
    say("    biggest wins: " + ", ".join(
        f"{Path(n).stem} ({d:+.2f})" for n, d in sorted(deltas, key=lambda x: -x[1])[:3]))
    rates = [float(r["bpp"]) for r in g[(codec, anchors[codec])]]
    say(f"    rate dispersion at {anchors[codec]}: {min(rates):.4f}..{max(rates):.4f} = "
        f"{max(rates) / min(rates):.2f}x")

best: dict[str, int] = defaultdict(int)
for n in per_image:
    best[max((c for c in ORDER if c in per_image[n]),
             key=lambda c: float(per_image[n][c]["psnr_db"]))] += 1
say(f"best-PSNR-at-anchor counts: {dict(best)}")


say()
say("-- JPEG2000 rate control, log-slopes, and equivalent rate --")
j2k_pts = sorted((agg[("JPEG2000", s)]["bpp"], agg[("JPEG2000", s)]["psnr"])
                 for (c, s) in agg if c == "JPEG2000")
for bpp, psnr in j2k_pts:
    say(f"    bpp={bpp:.4f} psnr={psnr:.2f}")
for i in range(len(j2k_pts) - 1):
    (b0, p0), (b1, p1) = j2k_pts[i], j2k_pts[i + 1]
    say(f"    slope {b0:.4f}->{b1:.4f}: {(p1 - p0) / (math.log(b1) - math.log(b0)):.2f} dB/log")
j2k_enc = [agg[("JPEG2000", s)]["enc"] for (c, s) in agg if c == "JPEG2000"]
j2k_dec = [agg[("JPEG2000", s)]["dec"] for (c, s) in agg if c == "JPEG2000"]
say(f"    encode ms {min(j2k_enc):.1f}..{max(j2k_enc):.1f}   decode ms {min(j2k_dec):.1f}..{max(j2k_dec):.1f}")
for codec in LEARNED:
    target = agg[(codec, anchors[codec])]["psnr"]
    need = rate_for_psnr(j2k_pts, target)
    if need is not None:
        say(f"    JPEG2000 needs {need:.3f} bpp ({need / ref['bpp']:.2f}x) for {codec} "
            f"anchor PSNR {target:.2f} dB")

say()
say("-- timing ratios vs JPEG quality=6 --")
jpeg = agg[("JPEG", "quality=6")]
say(f"JPEG q6: enc={jpeg['enc']:.2f} ms dec={jpeg['dec']:.2f} ms")
for codec in ORDER:
    a = agg[(codec, anchors[codec])]
    say(f"{codec:<22}{anchors[codec]:<22}enc={a['enc']:>9.2f} ms (x{a['enc'] / jpeg['enc']:>6.0f}) "
        f"dec={a['dec']:>9.2f} ms (x{a['dec'] / jpeg['dec']:>6.0f})")

say()
say("-- learned encode / model-load time by quality index --")
for codec in LEARNED:
    for q in range(1, 7):
        a = agg[(codec, f"quality={q}")]
        say(f"{codec:<22}q={q} enc={a['enc']:>9.1f} ms  load={a['load']:>8.1f} ms  "
            f"bpp={a['bpp']:.4f}  psnr={a['psnr']:.2f}")

say()
say("-- matched-bitrate interpolation --")
targets = [0.06, 0.10, 0.15, 0.25, 0.35, 0.50, 0.70]
curves = {c: [(agg[(cc, s)]["bpp"], agg[(cc, s)]["psnr"]) for (cc, s) in agg if cc == c] for c in ORDER}
defined = 0
for target in targets:
    vals = {c: interp(curves[c], target) for c in ORDER}
    defined += sum(1 for v in vals.values() if v is not None)
    say(f"  T={target:.2f}  " + "  ".join(f"{c[:4]}:{'--' if v is None else f'{v:.2f}'}"
                                          for c, v in vals.items()))
say(f"  defined cells = {defined} of {len(targets) * len(ORDER)}")

for codec in ORDER:
    bpp_min = min(agg[(codec, s)]["bpp"] for (c, s) in agg if c == codec)
    bpp_max = max(agg[(codec, s)]["bpp"] for (c, s) in agg if c == codec)
    say(f"  rate range {codec:<22}{bpp_min:.4f}..{bpp_max:.4f}")

# ----------------------------------------------------------------- KODAK -----
kodak = load(KODAK)
kg = group(kodak)
kimages: dict[str, dict] = {}
for row in kodak:
    if not row.get("width"):
        continue
    kimages.setdefault(Path(row["image"]).name, {"w": int(row["width"]), "h": int(row["height"])})

say()
say("=" * 78)
say("KODAK cross-check")
say("=" * 78)
say(f"rows={len(kodak)} images={len(kimages)} codecs={sorted({r['codec'] for r in kodak})}")
say("status counts: " + str({s: sum(1 for r in kodak if r["status"] == s) for s in {r["status"] for r in kodak}}))
ksides = sorted({(v["w"], v["h"]) for v in kimages.values()})
say(f"sizes: {ksides}  Mpx={ksides[0][0] * ksides[0][1] / 1e6:.3f}")
say(f"metric_notes non-empty rows: {sum(1 for r in kodak if r.get('metric_notes'))}")
say("settings per codec: " + "; ".join(
    f"{c}={sorted({r['setting'] for r in kodak if r['codec'] == c})}" for c in sorted({r['codec'] for r in kodak})))

kagg: dict[tuple[str, str], dict] = {}
for key in sorted(kg, key=lambda k: (ORDER.index(k[0]), rank(k[1]))):
    items = kg[key]
    kagg[key] = dict(
        bpp=stats_for(items, "bpp")[0],
        bpp_sd=stats_for(items, "bpp")[1],
        psnr=stats_for(items, "psnr_db")[0],
        enc=stats_for(items, "encode_time_s")[0],
        dec=stats_for(items, "decode_time_s")[0],
    )
    a = kagg[key]
    say(f"{key[0]:<22}{key[1]:<12}bpp={a['bpp']:.4f} (sd {a['bpp_sd']:.4f}) psnr={a['psnr']:.2f} "
        f"enc={a['enc']:.5f} s dec={a['dec']:.5f} s")

kref_key = min(kagg.items(), key=lambda kv: kv[0][0] != "JPEG2000" or abs(kv[1]["bpp"] - ANCHOR_TARGET))
say(f"Kodak anchor for JPEG2000: {kref_key[0][1]} (closest to 0.48 bpp)")
kref = kagg[("JPEG2000", kref_key[0][1])]
for codec in ("JPEG", "WEBP", "AVIF", "bmshj2018-hyperprior", "mbt2018-mean"):
    setting = anchors[codec] if codec in LEARNED else "quality=6"
    if codec in LEARNED:
        setting = min((abs(kagg[(codec, s)]["bpp"] - ANCHOR_TARGET), s)
                      for (c, s) in kagg if c == codec)[1]
    a = kagg[(codec, setting)]
    eps = 100 * (a["bpp"] - kref["bpp"]) / kref["bpp"]
    say(f"{codec:<22}{setting:<12}bpp={a['bpp']:.4f} eps={eps:+.2f}% psnr={a['psnr']:.2f} "
        f"dPSNR={a['psnr'] - kref['psnr']:+.2f} enc={a['enc']:.5f} dec={a['dec']:.5f}")

say()
say("-- learned rate at equal quality index: Kodak vs CLIC --")
for codec in LEARNED:
    for q in range(1, 7):
        kb = kagg[(codec, f"quality={q}")]["bpp"]
        cb = agg[(codec, f"quality={q}")]["bpp"]
        say(f"{codec:<22}q={q} kodak={kb:.4f} clic={cb:.4f} ratio={kb / cb:.2f}x")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))

