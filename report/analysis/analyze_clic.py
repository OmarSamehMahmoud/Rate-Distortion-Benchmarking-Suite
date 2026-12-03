"""Analyse the E30 M2 CLIC 2021 validation benchmark and emit LaTeX table bodies.

Standard library only (the project venv has no pandas). Writes LaTeX fragments and
summary.json into report/build/.
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st

from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "e30-m2-clic2021-validation-benchmark" / "benchmark_results.csv"
OUT = ROOT / "build"
OUT.mkdir(parents=True, exist_ok=True)

CLASSICAL = ["JPEG", "JPEG2000", "WEBP", "AVIF"]
LEARNED = ["bmshj2018-hyperprior", "mbt2018-mean"]
ORDER = CLASSICAL + LEARNED
FIELDS = ("bpp", "psnr_db", "ms_ssim", "lpips", "encode_time_s", "decode_time_s")
LABEL = {
    "JPEG": "JPEG", "JPEG2000": "JPEG\\,2000", "WEBP": "WebP", "AVIF": "AVIF",
    "bmshj2018-hyperprior": "$\\texttt{bmshj2018\\text{-}hyperprior}$",
    "mbt2018-mean": "$\\texttt{mbt2018\\text{-}mean}$",
}


def setting_rank(setting: str) -> float:
    try:
        return float(setting.split("=")[-1])
    except ValueError:
        return 0.0


def split_name(name: str) -> tuple[str, str]:
    """CLIC files are named <author>-<id>.png; return both parts."""
    stem = Path(name).stem
    author, _, ident = stem.rpartition("-")
    return (author or stem).replace("_", "\\_"), ident



def read_rows() -> list[dict]:
    with SRC.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    rows = read_rows()
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    images: dict[str, dict] = {}
    for row in rows:
        groups[(row["codec"], row["setting"])].append(row)
        base = Path(row["image"]).name
        images.setdefault(base, {"w": int(row["width"]), "h": int(row["height"])})

    stats: dict[tuple[str, str], dict] = {}
    for key, items in groups.items():
        entry: dict = {"n": len(items)}
        for field in FIELDS:
            vals = [float(r[field]) for r in items if r.get(field) not in (None, "")]
            entry[field] = {"mean": st.fmean(vals), "std": st.stdev(vals) if len(vals) > 1 else 0.0}
        stats[key] = entry

    points = sorted(stats, key=lambda k: (ORDER.index(k[0]), setting_rank(k[1])))

    agg, var = [], []
    for codec, setting in points:
        e = stats[(codec, setting)]
        tag = setting.replace("target_compression_ratio", "ratio")
        agg.append(
            f"{LABEL[codec]} & \\texttt{{{tag}}} & {e['bpp']['mean']:.4f} & "
            f"{e['psnr_db']['mean']:.3f} & {e['ms_ssim']['mean']:.4f} & "
            f"{e['lpips']['mean']:.4f} & {1000*e['encode_time_s']['mean']:.2f} & "
            f"{1000*e['decode_time_s']['mean']:.2f} \\\\"
        )
        var.append(
            f"{LABEL[codec]} & \\texttt{{{tag}}} & "
            f"${e['bpp']['mean']:.4f} \\pm {e['bpp']['std']:.4f}$ & "
            f"${e['psnr_db']['mean']:.2f} \\pm {e['psnr_db']['std']:.2f}$ & "
            f"${e['ms_ssim']['mean']:.3f} \\pm {e['ms_ssim']['std']:.3f}$ & "
            f"${e['lpips']['mean']:.3f} \\pm {e['lpips']['std']:.3f}$ \\\\"
        )
    (OUT / "tab_aggregate.tex").write_text("\n".join(agg) + "\n", encoding="utf-8")
    (OUT / "tab_variability.tex").write_text("\n".join(var) + "\n", encoding="utf-8")

    # ---- interpolation at common measured bitrates --------------------------
    curves: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for codec, setting in points:
        e = stats[(codec, setting)]
        curves[codec].append((e["bpp"]["mean"], e["psnr_db"]["mean"]))
    dedup: dict[str, list[tuple[float, float]]] = {}
    for codec, pts in curves.items():
        seen: list[tuple[float, float]] = []
        for bpp, psnr in sorted(pts):
            # 0.2% in log-space: merges the AVIF q1/q2 and q4/q5 pairs (byte-identical
            # payloads on every image) and the JPEG q1/q2 step, which differs by only 0.07%
            # in mean rate (0.0759 vs 0.0760 bpp).
            if seen and abs(math.log(bpp) - math.log(seen[-1][0])) < 2e-3:
                continue
            seen.append((bpp, psnr))
        dedup[codec] = seen

    def interp(codec: str, target: float) -> float | None:
        pts = dedup[codec]
        if target < pts[0][0] * 0.999 or target > pts[-1][0] * 1.001:
            return None
        for (b0, p0), (b1, p1) in zip(pts, pts[1:]):
            if b0 <= target <= b1:
                frac = (math.log(target) - math.log(b0)) / (math.log(b1) - math.log(b0))
                return p0 + frac * (p1 - p0)
        return pts[-1][1]

    targets = [0.06, 0.10, 0.15, 0.25, 0.35, 0.50, 0.70]
    matched: dict[str, dict[float, float | None]] = {}
    for codec in ORDER:
        matched[codec] = {target: interp(codec, target) for target in targets}
    best_by_target = {
        target: max((v for v in (matched[c][target] for c in ORDER) if v is not None), default=None)
        for target in targets
    }
    body = []
    for codec in ORDER:
        cells = []
        for target in targets:
            value = matched[codec][target]
            if value is None:
                cells.append("--")
            elif best_by_target[target] is not None and abs(value - best_by_target[target]) < 1e-9:
                cells.append(f"\\textbf{{{value:.2f}}}")
            else:
                cells.append(f"{value:.2f}")
        body.append(f"{LABEL[codec]} & " + " & ".join(cells) + " \\\\")
    (OUT / "tab_matched.tex").write_text("\n".join(body) + "\n", encoding="utf-8")
    (OUT / "tab_matched_header.tex").write_text(
        " & ".join(f"{target:.2f}" for target in targets), encoding="utf-8"
    )


    # ---- anchor operating points (closest mean BPP to 0.48) -----------------
    anchor_target = 0.48
    anchors = {}
    for codec in ORDER:
        anchors[codec] = min(
            ((abs(stats[(c, s)]["bpp"]["mean"] - anchor_target), s) for (c, s) in points if c == codec)
        )[1]

    per_image: dict[str, dict[str, dict]] = defaultdict(dict)
    for codec, setting in anchors.items():
        for row in groups[(codec, setting)]:
            per_image[Path(row["image"]).name][codec] = row

    ordered = sorted(images, key=lambda n: (-images[n]["w"] * images[n]["h"], n))
    bpp_rows, psnr_rows, inv_rows = [], [], []
    for idx, name in enumerate(ordered, 1):
        author, ident = split_name(name)
        bpp_cells, psnr_cells = [], []
        for codec in ORDER:
            row = per_image[name].get(codec)
            bpp_cells.append("--" if row is None else f"{float(row['bpp']):.4f}")
            psnr_cells.append("--" if row is None else f"{float(row['psnr_db']):.2f}")
        tag = f"{idx:02d} & \\texttt{{{author}}}"
        bpp_rows.append(tag + " & " + " & ".join(bpp_cells) + " \\\\")
        psnr_rows.append(tag + " & " + " & ".join(psnr_cells) + " \\\\")
        w, h = images[name]["w"], images[name]["h"]
        inv_rows.append(f"{idx:02d} & \\texttt{{{author}}} & \\texttt{{{ident}}} & {w} & {h} & {w*h/1e6:.2f} \\\\")
    (OUT / "tab_per_image_bpp.tex").write_text("\n".join(bpp_rows) + "\n", encoding="utf-8")
    (OUT / "tab_per_image_psnr.tex").write_text("\n".join(psnr_rows) + "\n", encoding="utf-8")
    (OUT / "tab_inventory.tex").write_text("\n".join(inv_rows) + "\n", encoding="utf-8")

    # ---- ranges, pgfplots fragments and cross-dataset comparison ------------
    distinct = {c: len(dedup[c]) for c in ORDER}
    rng_rows = []
    for c in ORDER:
        bmin = min(stats[(cc, s)]["bpp"]["mean"] for (cc, s) in points if cc == c)
        bmax = max(stats[(cc, s)]["bpp"]["mean"] for (cc, s) in points if cc == c)
        pmin = min(stats[(cc, s)]["psnr_db"]["mean"] for (cc, s) in points if cc == c)
        pmax = max(stats[(cc, s)]["psnr_db"]["mean"] for (cc, s) in points if cc == c)
        smin = min(stats[(cc, s)]["ms_ssim"]["mean"] for (cc, s) in points if cc == c)
        smax = max(stats[(cc, s)]["ms_ssim"]["mean"] for (cc, s) in points if cc == c)
        rng_rows.append(
            f"{LABEL[c]} & {sum(1 for (cc, s) in points if cc == c)} & {distinct[c]} & "
            f"{bmin:.4f}--{bmax:.4f} & {pmin:.2f}--{pmax:.2f} & {smin:.3f}--{smax:.3f} \\\\"
        )
    (OUT / "tab_ranges.tex").write_text("\n".join(rng_rows) + "\n", encoding="utf-8")

    style = {
        "JPEG": ("black", "*"),
        "JPEG2000": ("blue!70!black", "o"),
        "WEBP": ("orange!85!black", "triangle*"),
        "AVIF": ("magenta!85!black", "diamond*"),
        "bmshj2018-hyperprior": ("teal!80!black", "square*"),
        "mbt2018-mean": ("red!80!black", "star"),
    }

    def plot_file(field: str, ylabel: str, ymin: str, ymax: str, name: str) -> None:
        out = [
            r"\begin{tikzpicture}",
            r"\begin{axis}[",
            r"  width=\linewidth, height=0.62\linewidth,",
            r"  xmode=log, xmin=0.04, xmax=1.60,",
            f"  ymin={ymin}, ymax={ymax},",
            r"  xlabel={Measured bitrate (bpp)}, ylabel={" + ylabel + "},",
            r"  grid=both, grid style={draw=gray!20},",
            r"  legend pos=south east, legend cell align=left,",
            r"  legend style={font=\footnotesize, fill=white, fill opacity=0.85, text opacity=1},",
            r"  tick label style={font=\small}, label style={font=\small},",
            r"]",
        ]
        for codec in ORDER:
            color, marker = style[codec]
            coords = " ".join(
                f"({stats[(codec, s)]['bpp']['mean']:.4f},{stats[(codec, s)][field]['mean']:.4f})"
                for (cc, s) in points
                if cc == codec
            )
            out.append(
                f"\\addplot[color={color}, mark={marker}, mark size=1.7pt, "
                f"line width=0.9pt] coordinates {{{coords}}};"
            )
            out.append(f"\\addlegendentry{{{LABEL[codec]}}}")
        out += [r"\end{axis}", r"\end{tikzpicture}"]
        (OUT / name).write_text("\n".join(out) + "\n", encoding="utf-8")

    plot_file("psnr_db", "Mean PSNR (dB)", "21", "38.5", "rd_psnr_plot.tex")
    plot_file("ms_ssim", "Mean MS-SSIM", "0.70", "1.00", "rd_msssim_plot.tex")

    # ---- derived comparisons -----------------------------------------------
    def mean_at(codec: str, setting: str, field: str) -> float:
        return stats[(codec, setting)][field]["mean"]

    j2k_psnr = mean_at("JPEG2000", anchors["JPEG2000"], "psnr_db")
    learned = {}
    for model in LEARNED:
        key = (model, anchors[model])
        learned[model] = {
            "anchor_setting": anchors[model],
            "bpp": stats[key]["bpp"]["mean"],
            "psnr": stats[key]["psnr_db"]["mean"],
            "ms_ssim": stats[key]["ms_ssim"]["mean"],
            "lpips": stats[key]["lpips"]["mean"],
            "psnr_gain_vs_j2k": stats[key]["psnr_db"]["mean"] - j2k_psnr,
            "encode_ms": 1000 * stats[key]["encode_time_s"]["mean"],
            "decode_ms": 1000 * stats[key]["decode_time_s"]["mean"],
        }

    wins = {}
    for model in LEARNED:
        deltas = [
            float(per_image[n][model]["psnr_db"]) - float(per_image[n]["JPEG2000"]["psnr_db"])
            for n in ordered
        ]
        wins[model] = {
            "mean_delta": st.fmean(deltas),
            "min_delta": min(deltas),
            "max_delta": max(deltas),
            "images_better": sum(d > 0 for d in deltas),
            "images_worse": sum(d <= 0 for d in deltas),
        }

    best_counts: dict[str, int] = defaultdict(int)
    for name in ordered:
        best_counts[max(ORDER, key=lambda c: float(per_image[name][c]["psnr_db"]))] += 1

    resolutions: dict[str, int] = defaultdict(int)
    for value in images.values():
        resolutions[f"{value['w']}x{value['h']}"] += 1

    summary = {
        "rows": len(rows),
        "images": len(images),
        "total_pixels": sum(v["w"] * v["h"] for v in images.values()),
        "resolutions": dict(resolutions),
        "anchors": anchors,
        "anchor_bpp": {c: stats[(c, anchors[c])]["bpp"]["mean"] for c in ORDER},
        "anchor_psnr": {c: stats[(c, anchors[c])]["psnr_db"]["mean"] for c in ORDER},
        "learned": learned,
        "wins": wins,
        "best_counts": dict(best_counts),
        "matched": {c: {f"{t:.2f}": matched[c][t] for t in targets} for c in ORDER},
        "timing_gap_ms": {
            "jpeg": 1000 * mean_at("JPEG", "quality=6", "encode_time_s"),
            "jpeg2000": 1000 * mean_at("JPEG2000", "target_compression_ratio=50.00", "encode_time_s"),
            "webp": 1000 * mean_at("WEBP", "quality=6", "encode_time_s"),
            "avif": 1000 * mean_at("AVIF", "quality=6", "encode_time_s"),
        },
        "range": {
            c: {
                "bpp": [
                    min(stats[(cc, s)]["bpp"]["mean"] for (cc, s) in points if cc == c),
                    max(stats[(cc, s)]["bpp"]["mean"] for (cc, s) in points if cc == c),
                ],
                "psnr": [
                    min(stats[(cc, s)]["psnr_db"]["mean"] for (cc, s) in points if cc == c),
                    max(stats[(cc, s)]["psnr_db"]["mean"] for (cc, s) in points if cc == c),
                ],
            }
            for c in ORDER
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
