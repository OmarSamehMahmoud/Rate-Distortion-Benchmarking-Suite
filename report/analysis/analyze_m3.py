"""Analyse the E30 M3 rate-controlled benchmark and emit LaTeX table bodies.

The M3 runner (``m3_benchmark.py``) steers every classical codec to a requested
bits-per-pixel value and records the achieved rate, the relative rate error, the
number of rate probes and whether the search hit a parameterisation boundary.
The learned codecs cannot be steered without retraining, so they are measured on
their native quality lattice and this script interpolates them per image.

Everything printed in the report is derived here from the raw per-image CSV,
with the Python standard library only (the project venv has no pandas).  Outputs
go to ``report/build/``:

    tab_m3_aggregate.tex      mean rate/quality/time per operating point
    tab_m3_rate_control.tex   achieved rate and error of the rate-control stage
    tab_m3_epsilon.tex        distribution of the relative rate error per codec
    tab_m3_matched.tex        per-image interpolated PSNR at the target rates
    tab_m3_matched_header.tex column header of the previous table
    tab_m3_coverage.tex       how many images are evaluable at each target
    tab_m3_ablation.tex       rate control versus the fixed M2 quality grid
    tab_m3_wins.tex           paired per-image gain over JPEG 2000
    tab_m3_savings.tex        iso-quality bitrate ratio against JPEG 2000
    m3_rd_psnr_plot.tex       pgfplots fragment of the mean RD points
    m3_summary.json           machine-readable summary of all of the above

Usage:
    python report/analysis/analyze_m3.py                     # default Kodak run
    python report/analysis/analyze_m3.py --results <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st

from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"
DEFAULT_RESULTS = ROOT.parent / "results" / "m3-kodak"

CLASSICAL = ["JPEG", "JPEG2000", "WEBP", "AVIF"]
LEARNED = ["bmshj2018-hyperprior", "mbt2018-mean"]
ORDER = CLASSICAL + LEARNED
LABEL = {
    "JPEG": "JPEG", "JPEG2000": "JPEG\\,2000", "WEBP": "WebP", "AVIF": "AVIF",
    "bmshj2018-hyperprior": "$\\texttt{bmshj2018\\text{-}hyperprior}$",
    "mbt2018-mean": "$\\texttt{mbt2018\\text{-}mean}$",
}
REFERENCE = "JPEG2000"


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle)]
    if not rows:
        raise SystemExit(f"No rows in {path}")
    return rows


def ok_rows(rows: list[dict]) -> list[dict]:
    good = []
    for row in rows:
        if row.get("status") != "ok":
            continue
        if row.get("bpp") in (None, "") or row.get("psnr_db") in (None, ""):
            continue
        good.append(row)
    return good


# ---------------------------------------------------------------------------
# Per-image curves and interpolation
# ---------------------------------------------------------------------------
def build_curves(rows: list[dict]) -> dict[str, dict[str, list[tuple[float, float]]]]:
    """image -> codec -> [(bpp, psnr)] sorted by rate; one point per setting."""
    per: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        per[row["image"]][row["codec"]].append((float(row["bpp"]), float(row["psnr_db"])))
    for image in per:
        for codec in per[image]:
            per[image][codec].sort()
    return per


def interpolate(points: list[tuple[float, float]], target: float) -> float | None:
    """PSNR at ``target`` bpp by linear interpolation in log(rate).

    Returns ``None`` (LaTeX cell ``--``) when the target lies outside the
    measured interval of that image and codec: no extrapolation is performed,
    so a ``None`` is a censored observation and is counted as such.
    """
    if not points:
        return None
    low, high = points[0][0], points[-1][0]
    if target < low * (1 - 1e-9) or target > high * (1 + 1e-9):
        return None
    for (b0, p0), (b1, p1) in zip(points, points[1:]):
        if b0 <= target <= b1:
            if b1 <= b0:
                return p0
            frac = (math.log(target) - math.log(b0)) / (math.log(b1) - math.log(b0))
            return p0 + frac * (p1 - p0)
    return points[-1][1]


def rate_at_psnr(points: list[tuple[float, float]], psnr: float) -> float | None:
    """Inverse of :func:`interpolate`: bits per pixel needed to reach ``psnr``."""
    if not points:
        return None
    if psnr < points[0][1] * (1 - 1e-9) or psnr > points[-1][1] * (1 + 1e-9):
        return None
    for (b0, p0), (b1, p1) in zip(points, points[1:]):
        if p0 <= psnr <= p1:
            if p1 <= p0:
                return b0
            frac = (psnr - p0) / (p1 - p0)
            return math.exp(math.log(b0) + frac * (math.log(b1) - math.log(b0)))
    return points[-1][0]



# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def setting_rank(setting: str) -> float:
    try:
        return float(setting.split("=")[-1])
    except ValueError:
        return 0.0


def aggregate_table(rows: list[dict], available: list[str]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["codec"], row["setting"])].append(row)
    points = [k for k in groups if k[0] in available]
    points.sort(key=lambda k: (available.index(k[0]), setting_rank(k[1])))
    body, stats = [], []
    for codec, setting in points:
        items = groups[(codec, setting)]
        bpp = st.fmean(float(r["bpp"]) for r in items)
        psnr = st.fmean(float(r["psnr_db"]) for r in items)
        msssim = [float(r["ms_ssim"]) for r in items if r.get("ms_ssim") not in (None, "")]
        lpips = [float(r["lpips"]) for r in items if r.get("lpips") not in (None, "")]
        enc = 1000 * st.fmean(float(r["encode_time_s"]) for r in items)
        dec = 1000 * st.fmean(float(r["decode_time_s"]) for r in items)
        entry = {
            "codec": codec, "setting": setting, "images": len(items),
            "bpp": bpp, "psnr": psnr,
            "ms_ssim": st.fmean(msssim) if msssim else None,
            "lpips": st.fmean(lpips) if lpips else None,
            "encode_ms": enc, "decode_ms": dec,
        }
        stats.append(entry)
        msssim_cell = f"{entry['ms_ssim']:.4f}" if msssim else "---"
        lpips_cell = f"{entry['lpips']:.4f}" if lpips else "---"
        body.append(
            f"{LABEL[codec]} & \\texttt{{{setting}}} & {bpp:.4f} & {psnr:.3f} & "
            f"{msssim_cell} & {lpips_cell} & {enc:.2f} & {dec:.2f} \\\\"
        )
    write(OUT / "tab_m3_aggregate.tex", body)
    return stats


def rate_control_table(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("protocol") != "rate_matched":
            continue
        if row.get("epsilon_pct") in (None, ""):
            continue
        groups[(row["codec"], float(row["target_bpp"]))].append(row)
    entries, body = [], []
    for codec, target in sorted(groups, key=lambda k: (CLASSICAL.index(k[0]), k[1])):
        items = groups[(codec, target)]
        errors = [abs(float(r["epsilon_pct"])) for r in items]
        within = sum(1 for r in items if str(r.get("within_tolerance")).lower() == "true")
        bounds = sum(1 for r in items if r.get("search_bound") not in (None, ""))
        probes = [int(r["probes"]) for r in items if r.get("probes") not in (None, "")]
        achieved = st.fmean(float(r["bpp"]) for r in items)
        entry = {
            "codec": codec, "target_bpp": target, "images": len(items),
            "mean_bpp": achieved, "mean_epsilon_pct": st.fmean(errors),
            "max_epsilon_pct": max(errors), "within_tolerance": within,
            "boundary_hits": bounds,
            "mean_probes": st.fmean(probes) if probes else None,
            "psnr": st.fmean(float(r["psnr_db"]) for r in items),
        }
        entries.append(entry)
        body.append(
            f"{LABEL[codec]} & {target:.2f} & {len(items)} & {achieved:.4f} & "
            f"{entry['mean_epsilon_pct']:.2f} & {entry['max_epsilon_pct']:.2f} & "
            f"{within}/{len(items)} & {bounds} & "
            f"{(entry['mean_probes'] or 0):.1f} \\\\"
        )
    write(OUT / "tab_m3_rate_control.tex", body)
    return entries


def epsilon_table(rows: list[dict]) -> list[dict]:
    """Distribution of the achieved relative rate error, per classical codec."""
    buckets: dict[str, dict] = defaultdict(
        lambda: {"rows": 0, "lt_0_1": 0, "lt_1": 0, "lt_5": 0, "ge_5": 0, "max": 0.0, "sum": 0.0}
    )
    for row in rows:
        if row.get("protocol") != "rate_matched" or row.get("epsilon_pct") in (None, ""):
            continue
        err = abs(float(row["epsilon_pct"]))
        entry = buckets[row["codec"]]
        entry["rows"] += 1
        entry["max"] = max(entry["max"], err)
        entry["sum"] += err
        if err < 0.1:
            entry["lt_0_1"] += 1
        elif err < 1.0:
            entry["lt_1"] += 1
        elif err < 5.0:
            entry["lt_5"] += 1
        else:
            entry["ge_5"] += 1
    body, entries = [], []
    for codec in [c for c in CLASSICAL if c in buckets]:
        e = buckets[codec]
        share = 100.0 * (e["lt_0_1"] + e["lt_1"]) / e["rows"]
        entries.append({"codec": codec, **{k: v for k, v in e.items() if k != "sum"},
                        "mean_abs_epsilon_pct": e["sum"] / e["rows"],
                        "share_within_1_pct": share})
        body.append(
            f"{LABEL[codec]} & {e['rows']} & {e['lt_0_1']} & {e['lt_1']} & {e['lt_5']} & "
            f"{e['ge_5']} & {share:.1f}\\% & {e['max']:.2f} \\\\"
        )
    write(OUT / "tab_m3_epsilon.tex", body)
    return entries


def measured_at_target(rows: list[dict]) -> dict[tuple[str, float], dict[str, float]]:
    """((codec, target) -> {image: measured PSNR}) for the rate-controlled rows.

    A codec that was steered to the target already *is* an operating point at the
    target, with a measured relative error of at most the tolerance.  Those rows
    are therefore used directly; interpolating them would throw away the rate
    control and bias the comparison in the same way the M2 grid did.
    """
    out: dict[tuple[str, float], dict[str, float]] = defaultdict(dict)
    for row in rows:
        if row.get("protocol") != "rate_matched":
            continue
        if row.get("target_bpp") in (None, ""):
            continue
        out[(row["codec"], float(row["target_bpp"]))][row["image"]] = float(row["psnr_db"])
    return out


def matched_tables(curves, available: list[str], targets: list[float],
                   measured=None, flags=None) -> tuple[dict, dict]:
    """Per-image PSNR at every target: mean, coverage and LaTeX body.

    Rate-controlled codecs contribute their measured row at the target; learned
    codecs, measured on their native quality lattice, contribute a per-image
    interpolation in log(rate), and count as censored when the target is outside
    their measured interval.  ``flags[(codec, target)]`` marks a rate-controlled
    cell whose mean achieved rate misses the target by more than the tolerance;
    the value is still a measurement, but at a rate the reader must not confuse
    with the target, so it is daggered in the table.
    """
    measured = measured or {}
    flags = flags or {}
    values: dict[float, dict[str, dict[str, float]]] = {}
    coverage: dict[float, dict[str, int]] = {}
    for target in targets:
        values[target] = {}
        coverage[target] = {}
        for codec in available:
            direct = measured.get((codec, target))
            if direct:
                per_image = dict(direct)
            else:
                per_image = {}
                for image, by_codec in curves.items():
                    points = by_codec.get(codec)
                    estimate = interpolate(points, target) if points else None
                    if estimate is not None:
                        per_image[image] = estimate
            values[target][codec] = per_image
            coverage[target][codec] = len(per_image)

    best = {}
    for target in targets:
        candidates = {c: st.fmean(v.values()) for c, v in values[target].items() if v}
        best[target] = max(candidates, key=candidates.get) if candidates else None

    body = []
    for codec in available:
        cells = []
        for target in targets:
            per_image = values[target][codec]
            if not per_image:
                cells.append("--")
                continue
            text = f"{st.fmean(per_image.values()):.2f}"
            if flags.get((codec, target)):
                text = text + r"$^{\dagger}$"
            if codec == best[target]:
                text = f"\\textbf{{{text}}}"
            cells.append(text)
        body.append(f"{LABEL[codec]} & " + " & ".join(cells) + " \\\\")
    write(OUT / "tab_m3_matched.tex", body)
    write(OUT / "tab_m3_matched_header.tex",
          [" & ".join(f"{target:.2f}" for target in targets)])

    cov_body = []
    for codec in available:
        cells = [f"{coverage[target][codec]}/{len(curves)}" for target in targets]
        cov_body.append(f"{LABEL[codec]} & " + " & ".join(cells) + " \\\\")
    write(OUT / "tab_m3_coverage.tex", cov_body)

    summary = {
        f"{target:.2f}": {
            "mean_psnr": {c: (st.fmean(v.values()) if v else None) for c, v in values[target].items()},
            "images_evaluable": dict(coverage[target]),
            "best_codec": best[target],
        }
        for target in targets
    }
    return summary, values


def paired_wins(values, targets, models, reference, total_images) -> list[dict]:
    """Paired per-image delta (learned - reference) on the evaluable subset."""
    body, entries = [], []
    for model in models:
        for target in targets:
            common = sorted(set(values[target].get(model, {})) & set(values[target].get(reference, {})))
            if not common:
                body.append(f"{LABEL[model]} & {target:.2f} & 0 & -- & -- & -- & -- & -- \\\\")
                continue
            deltas = [values[target][model][image] - values[target][reference][image] for image in common]
            entry = {
                "model": model, "target_bpp": target, "paired_images": len(common),
                "coverage_pct": 100.0 * len(common) / total_images,
                "mean_delta": st.fmean(deltas), "min_delta": min(deltas), "max_delta": max(deltas),
                "images_better": sum(d > 0 for d in deltas),
                "images_worse": sum(d < 0 for d in deltas),
                "images_equal": sum(d == 0 for d in deltas),
            }
            entries.append(entry)
            body.append(
                f"{LABEL[model]} & {target:.2f} & {len(common)} & {entry['mean_delta']:+.2f} & "
                f"{entry['min_delta']:+.2f} & {entry['max_delta']:+.2f} & "
                f"{entry['images_better']} & {entry['images_worse']} \\\\"
            )
    write(OUT / "tab_m3_wins.tex", body)
    return entries


def grid_lattice(rows: list[dict]) -> dict[tuple[str, str], list[tuple[float, float]]]:
    """(codec, image) -> measured [(bpp, psnr)] of a fixed-quality run."""
    lattice: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        if row.get("status") != "ok":
            continue
        if row.get("bpp") in (None, "") or row.get("psnr_db") in (None, ""):
            continue
        lattice[(row["codec"], row["image"])].append((float(row["bpp"]), float(row["psnr_db"])))
    return lattice


def grid_errors(lattice, rate_rows: list[dict], targets: list[float]) -> dict[str, dict]:
    """Best-case rate error of a fixed grid, per codec.

    For each (image, target) the grid is scored with the lattice point closest in
    log-rate, which is the best a grid can do without interpolation.  Cells whose
    target lies outside the rate interval spanned by the grid are excluded and
    counted separately, because no grid setting can reach them at all.
    """
    direct: dict[tuple[str, str, float], float] = {}
    for row in rate_rows:
        if row.get("protocol") != "rate_matched" or row.get("target_bpp") in (None, ""):
            continue
        direct[(row["codec"], row["image"], float(row["target_bpp"]))] = float(row["epsilon_pct"])

    out: dict[str, dict] = {}
    for codec in CLASSICAL:
        per_image = sorted({image for (c, image) in lattice if c == codec})
        if not per_image:
            continue
        errors: list[float] = []
        outside = 0
        for image in per_image:
            points = lattice[(codec, image)]
            for target in targets:
                low, high = min(p[0] for p in points), max(p[0] for p in points)
                if target < low or target > high:
                    outside += 1
                    continue
                nearest = min(points, key=lambda p: abs(math.log(p[0] / target)))
                errors.append(100 * abs(nearest[0] - target) / target)
        out[codec] = {
            "images": len(per_image),
            "cells_bracketed": len(errors),
            "cells_outside_span": outside,
            "mean_abs_epsilon_pct": st.fmean(errors) if errors else None,
            "max_abs_epsilon_pct": max(errors) if errors else None,
            "within_1_pct": sum(1 for e in errors if e < 1.0),
            "within_1_share": (100.0 * sum(1 for e in errors if e < 1.0) / len(errors)
                               if errors else None),
        }
    return out


def ablation_table(grids: list[tuple[str, dict]], rate_stats: dict[str, dict]) -> list[dict]:
    """LaTeX rows of the rate-control ablation: fixed grids versus rate control."""
    body, entries = [], []
    for label, per_codec in grids:
        for codec in [c for c in CLASSICAL if c in per_codec]:
            stats = per_codec[codec]
            rate = rate_stats.get(codec, {})
            mean = stats["mean_abs_epsilon_pct"]
            share = stats["within_1_share"]
            cells = stats["cells_bracketed"]
            entry = {"grid": label, "codec": codec, **stats,
                     "rate_mean_abs_epsilon_pct": rate.get("mean_abs_epsilon_pct"),
                     "rate_within_1_share": rate.get("share_within_1_pct")}
            entries.append(entry)
            if mean is None:
                body.append(f"{label} & {LABEL[codec]} & {cells} & {stats['cells_outside_span']} & 0/{cells} & 0 & -- & -- \\\\")
                continue
            body.append(
                f"{label} & {LABEL[codec]} & {cells} & {stats['cells_outside_span']} & "
                f"{stats['within_1_pct']}/{cells} & {share:.0f}\\% & {mean:.2f} & "
                f"{stats['max_abs_epsilon_pct']:.2f} \\\\"
            )
    write(OUT / "tab_m3_ablation.tex", body)
    return entries


def savings_table(curves, targets, models, reference) -> list[dict]:

    """ISO-quality bitrate of the reference divided by the target rate."""
    body, entries = [], []
    for model in models:
        for target in targets:
            ratios = []
            for image, by_codec in curves.items():
                learned_pts = by_codec.get(model)
                reference_pts = by_codec.get(reference)
                if not learned_pts or not reference_pts:
                    continue
                learned_psnr = interpolate(learned_pts, target)
                if learned_psnr is None:
                    continue
                reference_rate = rate_at_psnr(reference_pts, learned_psnr)
                if reference_rate is None:
                    continue
                ratios.append(reference_rate / target)
            if not ratios:
                body.append(f"{LABEL[model]} & {target:.2f} & 0 & -- \\\\")
                continue
            entries.append({
                "model": model, "target_bpp": target, "images": len(ratios),
                "mean_reference_ratio": st.fmean(ratios),
                "median_reference_ratio": st.median(ratios),
                "min_reference_ratio": min(ratios), "max_reference_ratio": max(ratios),
            })
            body.append(
                f"{LABEL[model]} & {target:.2f} & {len(ratios)} & "
                f"{st.fmean(ratios):.2f}$\\times$ \\\\"
            )
    write(OUT / "tab_m3_savings.tex", body)
    return entries



# ---------------------------------------------------------------------------
# Plot fragment
# ---------------------------------------------------------------------------
STYLE = {
    "JPEG": ("black", "*"),
    "JPEG2000": ("blue!70!black", "o"),
    "WEBP": ("orange!85!black", "triangle*"),
    "AVIF": ("magenta!85!black", "diamond*"),
    "bmshj2018-hyperprior": ("teal!80!black", "square*"),
    "mbt2018-mean": ("red!80!black", "star"),
}


def plot_fragment(stats: list[dict], available: list[str]) -> dict:
    points = [(s["bpp"], s["psnr"]) for s in stats]
    if not points:
        return {"written": False}
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    lines = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"  width=\linewidth, height=0.62\linewidth,",
        f"  xmode=log, xmin={min(xs) * 0.8:.4f}, xmax={max(xs) * 1.15:.4f},",
        f"  ymin={math.floor(min(ys) - 0.5):.0f}, ymax={math.ceil(max(ys) + 0.5):.0f},",
        r"  xlabel={Measured bitrate (bpp)}, ylabel={Mean PSNR (dB)},",
        r"  grid=both, grid style={draw=gray!20},",
        r"  legend pos=south east, legend cell align=left,",
        r"  legend style={font=\footnotesize, fill=white, fill opacity=0.85, text opacity=1},",
        r"  tick label style={font=\small}, label style={font=\small},",
        r"]",
    ]
    for codec in available:
        color, marker = STYLE[codec]
        coords = " ".join(
            f"({bpp:.4f},{psnr:.4f})"
            for bpp, psnr in sorted(
                (s["bpp"], s["psnr"]) for s in stats if s["codec"] == codec
            )
        )
        lines.append(
            f"\\addplot[color={color}, mark={marker}, mark size=1.7pt, line width=0.9pt] "
            f"coordinates {{{coords}}};"
        )
        lines.append(f"\\addlegendentry{{{LABEL[codec]}}}")
    lines += [r"\end{axis}", r"\end{tikzpicture}"]
    write(OUT / "m3_rd_psnr_plot.tex", lines)
    return {"written": True, "x_range": [min(xs), max(xs)], "y_range": [min(ys), max(ys)]}



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse the M3 rate-controlled benchmark")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS,
                        help="run directory holding benchmark_results.csv")
    parser.add_argument("--reference", default=REFERENCE,
                        help="reference codec for paired comparisons (default JPEG2000)")
    parser.add_argument("--anchor", type=float, default=0.50,
                        help="anchor rate reported as the headline comparison")
    parser.add_argument("--tolerance", type=float, default=1.0,
                        help="rate tolerance in percent; larger deviations are daggered")
    parser.add_argument("--grid-results", type=Path,
                        default=ROOT.parent / "results" / "m3-kodak-grid6",
                        help="6-point fixed grid used for the rate-control ablation")
    parser.add_argument("--grid-dense-results", type=Path,
                        default=ROOT.parent / "results" / "m3-kodak-grid24",
                        help="24-point fixed grid used for the rate-control ablation")
    parser.add_argument("--reference-extra-results", type=Path,
                        default=ROOT.parent / "results" / "m3-kodak-j2k-highrate",
                        help="optional fixed-quality sweep that extends the reference codec's "
                             "measured curve beyond the highest target rate (used only for the "
                             "iso-quality savings table)")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    source = args.results / "benchmark_results.csv"
    if not source.is_file():
        raise SystemExit(f"No benchmark_results.csv in {args.results}")
    rows = read_rows(source)
    good = ok_rows(rows)
    if not good:
        raise SystemExit("No successful rows to analyse")

    available = [c for c in ORDER if any(r["codec"] == c for r in good)]
    images = {r["image"] for r in good}
    targets = sorted({
        float(r["target_bpp"]) for r in good
        if r.get("protocol") == "rate_matched" and r.get("target_bpp") not in (None, "")
    })
    models = [m for m in LEARNED if m in available]
    if args.reference not in available:
        raise SystemExit(f"Reference codec {args.reference} absent from the run")

    curves = build_curves(good)
    # Optionally extend the reference codec's measured curve with a fixed-quality sweep at
    # higher rates, so that the iso-quality savings table is not censored by the fact that
    # the rate-control targets stop at 0.75 bpp.  Only the savings table reads these points.
    extra_csv = args.reference_extra_results / "benchmark_results.csv"
    extra_used = 0
    if extra_csv.is_file():
        extra_curves = build_curves(ok_rows(read_rows(extra_csv)))
        for image, by_codec in extra_curves.items():
            points = by_codec.get(args.reference)
            if not points or image not in curves:
                continue
            target_points = curves[image].setdefault(args.reference, [])
            merged = sorted(set(target_points) | set(points))
            if len(merged) > len(target_points):
                curves[image][args.reference] = merged
                extra_used += 1
    measured = measured_at_target(good)
    stats = aggregate_table(good, available)
    rate_control = rate_control_table(good)
    epsilon = epsilon_table(good)
    flags = {(e["codec"], e["target_bpp"]):
             abs(e["mean_bpp"] - e["target_bpp"]) > args.tolerance * 1e-2 * e["target_bpp"]
             for e in rate_control}
    matched, values = matched_tables(curves, available, targets, measured, flags)
    wins = paired_wins(values, targets, models, args.reference, len(images))
    savings = savings_table(curves, targets, models, args.reference)
    savings_extension = {
        "source": str(args.reference_extra_results) if extra_used else None,
        "images_extended": extra_used,
    }
    plot = plot_fragment(stats, available)

    ablation = None
    grids = []
    for label, path in (("6-point", args.grid_results), ("24-point", args.grid_dense_results)):
        grid_csv = path / "benchmark_results.csv"
        if grid_csv.is_file() and targets:
            grids.append((label, grid_errors(grid_lattice(read_rows(grid_csv)), good, targets)))
    if grids:
        rate_stats = {e["codec"]: e for e in epsilon}
        ablation = {
            "targets_bpp": targets,
            "sources": {"6-point": str(args.grid_results), "24-point": str(args.grid_dense_results)},
            "codecs": ablation_table(grids, rate_stats),
        }

    # Learned-rate coverage on the native lattice (no rate control is possible).
    coverage = {}
    for model in models:
        lows = [min(p[0] for p in by_codec[model])
                for by_codec in curves.values() if model in by_codec]
        highs = [max(p[0] for p in by_codec[model])
                 for by_codec in curves.values() if model in by_codec]
        coverage[model] = {
            "images": len(lows),
            "min_bpp": min(lows), "max_bpp": max(highs),
            "mean_min_bpp": st.fmean(lows), "mean_max_bpp": st.fmean(highs),
            "images_below_0_30": sum(1 for low in lows if low <= 0.30),
            "images_above_0_60": sum(1 for high in highs if high >= 0.60),
            "images_full_band": sum(
                1 for low, high in zip(lows, highs)
                if targets and low <= targets[0] and high >= targets[-1]
            ),
        }

    anchor_stats = matched.get(f"{args.anchor:.2f}")
    anchor_entry = None
    if anchor_stats:
        anchor_entry = {
            "target_bpp": args.anchor,
            "mean_psnr": anchor_stats["mean_psnr"],
            "images_evaluable": anchor_stats["images_evaluable"],
        }
    anchor_wins = [w for w in wins if abs(w["target_bpp"] - args.anchor) < 1e-9]

    metadata = {}
    meta_path = args.results / "run_metadata.json"
    if meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    summary = {
        "source": str(source),
        "rows_total": len(rows),
        "rows_ok": len(good),
        "images": len(images),
        "codecs": available,
        "targets_bpp": targets,
        "reference_codec": args.reference,
        "anchor": anchor_entry,
        "anchor_paired": anchor_wins,
        "rate_control": rate_control,
        "epsilon": epsilon,
        "ablation": ablation,
        "matched": matched,
        "wins": wins,
        "savings": savings,
        "savings_reference_extension": savings_extension,
        "learned_coverage": coverage,
        "operating_points": stats,
        "plot": plot,
        "run_metadata": metadata,
    }
    (OUT / "m3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    printed = {k: v for k, v in summary.items() if k != "operating_points"}
    print(json.dumps(printed, indent=2))


if __name__ == "__main__":
    main()
