"""Print Kodak per-setting means so the cross-check table in the report can be verified."""
import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
with (ROOT / "results" / "kodak" / "benchmark_results.csv").open(encoding="utf-8-sig", newline="") as fh:
    rows = list(csv.DictReader(fh))

groups = {}
for r in rows:
    groups.setdefault((r["codec"], r["setting"]), []).append(r)

for key, g in sorted(groups.items()):
    if key[0] not in ("bmshj2018-hyperprior", "mbt2018-mean"):
        continue
    ok = [r for r in g if r["status"] == "ok"]
    bad = [r for r in g if r["status"] != "ok"]
    bpp = [float(r["bpp"]) for r in ok if r["bpp"]]
    ps = [float(r["psnr_db"]) for r in ok if r["psnr_db"]]
    enc = [float(r["encode_time_s"]) for r in ok if r["encode_time_s"]]
    dec = [float(r["decode_time_s"]) for r in ok if r["decode_time_s"]]
    print(f"{key[0]:<22} {key[1]:<10} n={len(g)} ok={len(ok)} bad={len(bad)} "
          f"bpp={st.mean(bpp):.4f} psnr={st.mean(ps):.2f} enc={st.mean(enc):.5f} dec={st.mean(dec):.5f}")
    for r in bad[:2]:
        print("   bad row:", r["status"], repr(r["bpp"])[:12], repr(r["psnr_db"])[:12],
              repr(r["metric_notes"])[:60])


w = {r["image"]: (r["width"], r["height"]) for r in rows}
print("kodak sizes:", sorted(set(w.values())))
print("kodak images:", len(w), "rows:", len(rows))
