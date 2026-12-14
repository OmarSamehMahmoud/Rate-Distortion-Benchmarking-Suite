"""Validation gate for one E30 benchmark run.

Recomputes the expected number of rows of a run from its image count and fails
unless every row exists with ``status=ok`` and non-empty measured bpp and PSNR.
This is the gate that the CI workflow applies inline
(``.github/workflows/compressai-windows-wheel.yml``), committed as a script so
that the command quoted in the report's reproduction appendix also works
outside CI.

Usage::

    python validate_results.py clic2021_valid 41        # M2: 41 images x 36 rows
    python validate_results.py kodak 24                 # M2: 24 images x 36 rows
    python validate_results.py m3-kodak 24              # M3: 24 images x 36 rows
    python validate_results.py m3-kodak-grid6 24 --per-image 24
    python validate_results.py m3-kodak-grid24 24 --per-image 96
    python validate_results.py m3-kodak-j2k-highrate 24 --per-image 14

The exit status is 0 only when the run passes.
"""
from __future__ import annotations

import argparse
import csv
import sys

from collections import Counter
from pathlib import Path

DEFAULT_RESULTS = Path("results")


def read_rows(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} does not exist")
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate that a benchmark run has every expected row and all of them successful.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("name", help="run directory below --results, e.g. clic2021_valid")
    parser.add_argument("expected_images", type=int, help="number of images the run must cover")
    parser.add_argument("--per-image", type=int, default=36,
                        help="expected rows per image (default 36, the M2 grid of 6 families x 6 settings)")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS,
                        help="parent directory that holds the run directories (default results)")
    parser.add_argument("--csv", default="benchmark_results.csv", help="file name inside the run directory")
    args = parser.parse_args()

    rows = read_rows(args.results / args.name / args.csv)

    expected_rows = args.expected_images * args.per_image
    if len(rows) != expected_rows:
        print(f"{args.name}: expected {expected_rows} rows, got {len(rows)}", file=sys.stderr)
        return 1

    bad = [row for row in rows
           if row.get("status") != "ok" or not row.get("bpp") or not row.get("psnr_db")]
    if bad:
        first = bad[0]
        print(f"{args.name}: {len(bad)} invalid/unavailable rows; first="
              f"{first.get('image')} {first.get('codec')} {first.get('setting')} "
              f"status={first.get('status')}", file=sys.stderr)
        return 1

    keys = Counter((row.get("image"), row.get("codec"), row.get("setting")) for row in rows)
    duplicates = [key for key, count in keys.items() if count > 1]
    if duplicates:
        print(f"{args.name}: {len(duplicates)} duplicated (image, codec, setting) keys; "
              f"first={duplicates[0]}", file=sys.stderr)
        return 1

    images = len({row.get("image") for row in rows})
    codecs = len({row.get("codec") for row in rows})
    print(f"{args.name}: PASS - {len(rows)} rows, {images} images, {codecs} codecs, all successful")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
