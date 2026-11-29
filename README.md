# E30 — Rate–Distortion Benchmarking Suite

## Milestone 2 runner
`m2_benchmark.py` evaluates JPEG, JPEG 2000, WebP and AVIF where supported by Pillow, plus pretrained CompressAI image models. Learned-codec BPP is calculated from actual compressed byte strings returned by `compress()`; reconstruction uses `decompress()`. The runner reports PSNR, optional MS-SSIM/LPIPS, encode/decode times, CSV results and JSON environment metadata.

## Install and run
```bash
python -m pip install -r requirements.txt
python m2_benchmark.py --dataset ./data/kodak --output ./results
python m2_benchmark.py --images ./data/kodak/kodim01.png --output ./results
```
JPEG 2000 and AVIF availability depends on Pillow's codec build. Unsupported codecs are marked unavailable. Learned images are replicate-padded to a multiple of 64 and cropped back to source dimensions. Learned timing excludes a warm-up and averages the configured repetitions; classical timing is currently single-pass. Do not claim complete Kodak/Tecnick/CLIC results until the runs have been executed and their output reviewed.
