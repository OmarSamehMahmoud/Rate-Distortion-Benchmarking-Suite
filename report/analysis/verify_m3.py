"""Independent recomputation of every Milestone 3 number quoted in report/main.tex.

This script deliberately does not import ``analyze_m3``: it re-reads the raw per-image
CSVs and recomputes the quantities the M3 section quotes, so a mistake in the analysis
script cannot hide a mistake in the report.  Standard library only.

Inputs (all optional except the first):
  results/m3-kodak/benchmark_results.csv        rate-controlled run (headline numbers)
  results/m3-kodak-grid6/benchmark_results.csv  6-point fixed grid (ablation)
  results/m3-kodak-grid24/benchmark_results.csv 24-point fixed grid (ablation)
  results/m3-kodak-j2k-highrate/benchmark_results.csv  reference curve extension (savings)

Output: report/build/vcheck_m3.txt (also printed).
"""
from __future__ import annotations

import csv
import math
import statistics as st

from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parents[1] / "build" / "vcheck_m3.txt"

CLASSICAL = ["JPEG", "JPEG2000", "WEBP", "AVIF"]
LEARNED = ["bmshj2018-hyperprior", "mbt2018-mean"]
REFERENCE = "JPEG2000"
TOLERANCE = 1.0  # percent

lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def num(row: dict, field: str) -> float | None:
    value = row.get(field)
    if value in (None, ""):
        return None
    return float(value)


def ok_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r.get("status") == "ok"
            and num(r, "bpp") is not None and num(r, "psnr_db") is not None]


def interp(points: list[tuple[float, float]], target: float) -> float | None:
    """PSNR at target bpp by linear interpolation in log(bpp); None outside the span."""
    clean: list[tuple[float, float]] = []
    for bpp, psnr in sorted(points):
        if clean and abs(math.log(bpp) - math.log(clean[-1][0])) < 2e-3:
            continue
        clean.append((bpp, psnr))
    if not clean or target < clean[0][0] * 0.999 or target > clean[-1][0] * 1.001:
        return None
    for (b0, p0), (b1, p1) in zip(clean, clean[1:]):
        if b0 <= target <= b1:
            frac = (math.log(target) - math.log(b0)) / (math.log(b1) - math.log(b0))
            return p0 + frac * (p1 - p0)
    return clean[-1][1]


def rate_at_psnr(points: list[tuple[float, float]], psnr_target: float) -> float | None:
    pts = sorted(points)
    for (b0, p0), (b1, p1) in zip(pts, pts[1:]):
        if p0 <= psnr_target <= p1:
            frac = (psnr_target - p0) / (p1 - p0)
            return math.exp(math.log(b0) + frac * (math.log(b1) - math.log(b0)))
    return None



# ------------------------------------------------------------------ headline --
rows = load(RESULTS / "m3-kodak" / "benchmark_results.csv")
good = ok_rows(rows)
images = {r["image"] for r in good}
targets = sorted({num(r, "target_bpp") for r in good
                  if r.get("protocol") == "rate_matched" and num(r, "target_bpp") is not None})
rate_rows = [r for r in good if r.get("protocol") == "rate_matched" and num(r, "target_bpp")]

say("=" * 78)
say("M3 rate-controlled Kodak run")
say("=" * 78)
say(f"rows={len(rows)} ok={len(good)} images={len(images)} targets={targets}")
say("status counts: " + str({s: sum(1 for r in rows if r.get("status") == s)
                             for s in {r.get("status") for r in rows}}))
say(f"rate-controlled rows={len(rate_rows)} learned rows="
    f"{sum(1 for r in good if r.get('family') == 'learned')}")

say()
say("-- rate control per codec and target --")
say(f"{'codec':<10}{'T':>6}{'n':>4}{'mean bpp':>10}{'mean|eps|':>11}{'max|eps|':>10}"
    f"{'within':>8}{'bounds':>8}{'probes':>8}")
groups: dict[tuple[str, float], list[dict]] = defaultdict(list)
for row in rate_rows:
    groups[(row["codec"], num(row, "target_bpp"))].append(row)
rate_stats: dict[tuple[str, float], dict] = {}
for codec in CLASSICAL:
    for target in targets:
        items = groups.get((codec, target))
        if not items:
            continue
        eps = [num(r, "epsilon_pct") for r in items]
        probes = [num(r, "probes") for r in items if num(r, "probes") is not None]
        entry = {
            "n": len(items),
            "mean_bpp": st.fmean(num(r, "bpp") for r in items),
            "mean_eps": st.fmean(eps),
            "max_eps": max(eps),
            "within": sum(1 for e in eps if e <= TOLERANCE * 1.0000001),
            "bounds": sum(1 for r in items if r.get("search_bound")),
            "probes": st.fmean(probes) if probes else float("nan"),
        }
        rate_stats[(codec, target)] = entry
        say(f"{codec:<10}{target:>6.2f}{entry['n']:>4}{entry['mean_bpp']:>10.4f}"
            f"{entry['mean_eps']:>11.2f}{entry['max_eps']:>10.2f}{entry['within']:>8}"
            f"{entry['bounds']:>8}{entry['probes']:>8.1f}")

say()
say("-- |epsilon| distribution per codec (all rate-controlled rows) --")
say(f"{'codec':<10}{'rows':>5}{'<0.1':>7}{'<1':>6}{'<5':>6}{'>=5':>6}{'within%':>9}{'max':>8}")
for codec in CLASSICAL:
    eps = [num(r, "epsilon_pct") for r in rate_rows if r["codec"] == codec]
    if not eps:
        continue
    say(f"{codec:<10}{len(eps):>5}{sum(1 for e in eps if e < 0.1):>7}"
        f"{sum(1 for e in eps if 0.1 <= e < 1):>6}{sum(1 for e in eps if 1 <= e < 5):>6}"
        f"{sum(1 for e in eps if e >= 5):>6}"
        f"{100 * sum(1 for e in eps if e < 1) / len(eps):>9.1f}{max(eps):>8.2f}")
total = [num(r, "epsilon_pct") for r in rate_rows]
say(f"all codecs: within1%={sum(1 for e in total if e < 1)}/{len(total)} "
    f"mean|eps|={st.fmean(total):.2f}%")

say()
say("-- summary statistics of |epsilon| and signed rate deviation per codec --")
say(f"{'codec':<10}{'n':>4}{'mean':>8}{'median':>8}{'p90':>8}{'max':>8}"
    f"{'signed mean of achieved/T':>26}")
for codec in CLASSICAL:
    items = [r for r in rate_rows if r["codec"] == codec]
    if not items:
        continue
    eps = sorted(num(r, "epsilon_pct") for r in items)
    signed = [num(r, "bpp") / num(r, "target_bpp") - 1 for r in items]
    p90 = eps[min(len(eps) - 1, int(round(0.9 * (len(eps) - 1))))]
    say(f"{codec:<10}{len(eps):>4}{st.fmean(eps):>8.2f}{st.median(eps):>8.2f}{p90:>8.2f}"
        f"{max(eps):>8.2f}{100 * st.fmean(signed):>25.2f}%")




# --------------------------------------------------- matched PSNR and coverage --
curves: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
for row in good:
    curves[row["image"]][row["codec"]].append((num(row, "bpp"), num(row, "psnr_db")))

# The iso-quality savings ratio needs the reference codec measured above the highest
# target rate; that sweep lives in its own run directory (fixed quality), so it is merged
# into the reference curve only.  Nothing else reads these points.
extra = ok_rows(load(RESULTS / "m3-kodak-j2k-highrate" / "benchmark_results.csv"))
extra_images = 0
for row in extra:
    if row["codec"] != REFERENCE or row["image"] not in curves:
        continue
    extra_images += 1
    curves[row["image"]][row["codec"]].append((num(row, "bpp"), num(row, "psnr_db")))
say(f"reference-curve extension rows merged: {extra_images} (m3-kodak-j2k-highrate)")

measured: dict[tuple[str, float], dict[str, float]] = defaultdict(dict)
for row in rate_rows:
    measured[(row["codec"], num(row, "target_bpp"))][row["image"]] = num(row, "psnr_db")

say()
say("-- mean PSNR at each target (rate-controlled measured, learned interpolated) --")
say(f"{'codec':<22}" + "".join(f"{t:>10.2f}" for t in targets) + f"{'coverage':>14}")
for codec in CLASSICAL + LEARNED:
    if codec not in {r["codec"] for r in good}:
        continue
    cells, counts = [], []
    for target in targets:
        direct = measured.get((codec, target))
        if direct:
            values = list(direct.values())
        else:
            values = []
            for by_codec in curves.values():
                points = by_codec.get(codec)
                if not points:
                    continue
                value = interp(points, target)
                if value is not None:
                    values.append(value)
        cells.append(f"{st.fmean(values):>10.2f}" if values else f"{'--':>10}")
        counts.append(len(values))
    say(f"{codec:<22}" + "".join(cells) + f"{'/'.join(str(c) for c in counts):>14}")

def value_at(codec: str, image: str, target: float) -> float | None:
    """Per-image PSNR at ``target`` with the rule used by the report.

    Rate-controlled codecs contribute their measured row at the target (it is an
    operating point at the target within the tolerance, not an interpolation of
    their own curve); learned codecs contribute a log-rate interpolation of their
    native lattice and are censored outside their measured interval.
    """
    direct = measured.get((codec, target))
    if direct is not None and image in direct:
        return direct[image]
    points = curves.get(image, {}).get(codec)
    return interp(points, target) if points else None


say()
say("-- paired delta PSNR (learned - JPEG2000) on common images --")
for model in LEARNED:
    if model not in {r["codec"] for r in good}:
        continue
    for target in targets:
        deltas = []
        for image in curves:
            learned = value_at(model, image, target)
            reference = value_at(REFERENCE, image, target)
            if learned is None or reference is None:
                continue
            deltas.append(learned - reference)
        if not deltas:
            say(f"{model:<22}{target:>6.2f}  no common images")
            continue
        say(f"{model:<22}{target:>6.2f} pairs={len(deltas):>3} mean={st.fmean(deltas):+.2f} "
            f"min={min(deltas):+.2f} max={max(deltas):+.2f} "
            f"better={sum(1 for d in deltas if d > 0)} worse={sum(1 for d in deltas if d < 0)}")

say()
say("-- JPEG2000 rate needed for the learned PSNR, divided by the target --")
for model in LEARNED:
    for target in targets:
        ratios = []
        for by_codec in curves.values():
            learned = by_codec.get(model)
            reference = by_codec.get(REFERENCE)
            if not learned or not reference:
                continue
            psnr = interp(learned, target)
            if psnr is None:
                continue
            need = rate_at_psnr(reference, psnr)
            if need is not None:
                ratios.append(need / target)
        if ratios:
            say(f"{model:<22}{target:>6.2f} n={len(ratios):>3} "
                f"mean={st.fmean(ratios):.2f}x median={st.median(ratios):.2f}x "
                f"min={min(ratios):.2f}x max={max(ratios):.2f}x")


# ----------------------------------------------------------------- ablation --
say()
say("-- rate-control ablation: fixed grids, nearest point in log-rate, in-span cells --")
for label, folder in (("6-point", "m3-kodak-grid6"), ("24-point", "m3-kodak-grid24")):
    grid = ok_rows(load(RESULTS / folder / "benchmark_results.csv"))
    if not grid:
        say(f"{label}: no run found in results/{folder}")
        continue
    lattice: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in grid:
        lattice[(row["codec"], row["image"])].append((num(row, "bpp"), num(row, "psnr_db")))
    per_codec_counts = {c: len({r["setting"] for r in grid if r["codec"] == c}) for c in CLASSICAL}
    say(f"{label} grid: rows={len(grid)} settings per codec={per_codec_counts}")
    for codec in CLASSICAL:
        per_image = sorted({image for (c, image) in lattice if c == codec})
        if not per_image:
            continue
        errors, outside = [], 0
        for image in per_image:
            points = lattice[(codec, image)]
            low, high = min(p[0] for p in points), max(p[0] for p in points)
            for target in targets:
                if target < low or target > high:
                    outside += 1
                    continue
                nearest = min(points, key=lambda p: abs(math.log(p[0] / target)))
                errors.append(100 * abs(nearest[0] - target) / target)
        if not errors:
            say(f"  {codec:<10} no cell inside the grid span")
            continue
        say(f"  {codec:<10} cells={len(errors):>3} outside={outside:>3} "
            f"within1%={sum(1 for e in errors if e < 1):>3} "
            f"mean|eps|={st.fmean(errors):>6.2f} max|eps|={max(errors):>6.2f}")

say()
say("-- rate control on the same images (reference for the ablation) --")
for codec in CLASSICAL:
    entries = [v for (c, t), v in rate_stats.items() if c == codec]
    if not entries:
        continue
    within = sum(v["within"] for v in entries)
    n = sum(v["n"] for v in entries)
    mean_of_means = st.fmean(v["mean_eps"] for v in entries)
    say(f"  {codec:<10} n={n:>3} within1%={within:>3} "
        f"mean of per-cell mean|eps|={mean_of_means:.2f}%")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
