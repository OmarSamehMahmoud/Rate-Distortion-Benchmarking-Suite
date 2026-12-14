"""One-off timing probe for the learned codecs, used to size the M3 learned run."""
import sys, time
from pathlib import Path

ROOT = Path(r"d:\Ain Shams\Rate-Distortion-Benchmarking-Suite")
sys.path.insert(0, str(ROOT))

import torch
import m3_benchmark as m3

torch.set_num_threads(1)
im = m3.read_image(ROOT / "data" / "kodak" / "kodim01.png")
for name in ("bmshj2018-hyperprior", "mbt2018-mean"):
    for quality in (1, 5, 8):
        t = time.perf_counter()
        rec, nbytes, enc, dec, load = m3.run_learned(name, quality, im, torch.device("cpu"), 1)
        print(f"{name} q={quality} bpp={8 * nbytes / (im.size[0] * im.size[1]):.4f} "
              f"psnr={m3.psnr(im, rec):.2f} enc={enc:.2f}s dec={dec:.2f}s load={load:.1f}s "
              f"wall={time.perf_counter() - t:.2f}s", flush=True)
