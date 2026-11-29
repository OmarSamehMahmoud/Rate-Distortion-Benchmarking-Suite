# E30 — Milestone 2 Progress Report
**Project:** Rate–Distortion Benchmarking Suite: Classical vs. Learned Image Codecs  
**Team:** Omar Sameh Mahmoud (Dataset and Baseline Pipeline); David John Dawoud (Model and Algorithm Integration); Abdelrahman Refaat Saeed (Evaluation and Protocol Design)

## Abstract
The project develops a reproducible comparison of classical image codecs and pretrained learned codecs. The Milestone 2 runner has been added with classical codec paths, CompressAI bitstream encode/decode, actual-byte BPP accounting for learned codecs, quality metrics, timing, and CSV/JSON outputs. No new benchmark run is claimed in this report: the quantitative figures below are the historical Milestone 1 feasibility measurements only.

## Milestone 2 implementation
- Classical codec paths: JPEG, JPEG 2000, WebP and AVIF, subject to local Pillow codec support.
- Learned codec path: pretrained CompressAI models using `compress()` and `decompress()`; BPP is based on the actual compressed byte strings.
- Input handling: RGB conversion; learned input replicate-padding to a multiple of 64; decoded output cropped to the original dimensions.
- Metrics: PSNR, with optional MS-SSIM and LPIPS.
- Timing: learned encode/decode measured separately, one warm-up excluded, configurable repeated runs. Classical timings are currently single-pass.
- Artifacts: `benchmark_results.csv` and `run_metadata.json`.

## Historical Milestone 1 feasibility result
The M1 report records Kodak `kodim01.png` (768 × 512):
| Codec / setting | BPP | PSNR |
|---|---:|---:|
| JPEG, quality 75 | 1.8817 | 32.40 dB |
| bmshj2018-hyperprior, quality 3 | 0.5266 | 28.68 dB |

These are not bitrate-matched operating points and are not a fair quality comparison.

## Evidence and limitations
A fresh M2 CSV, rate–distortion curve, and qualitative reconstruction examples are not included because no new run output was verified at report preparation time. JPEG 2000 and AVIF support depends on the installed Pillow build. Full Kodak, Tecnick and CLIC validation remains to be run. Classical timing should be extended to repeated measurements for symmetry with learned timing.

## Next steps (Weeks 7–9)
1. Verify environment and run a single-image smoke test; confirm codec availability and actual learned bitstream BPP.
2. Run complete Kodak experiments for all available classical codecs and at least two learned models; export tables and rate–distortion plots.
3. Extend to Tecnick and CLIC validation, aggregate results, add repeated classical timing and final decode-time comparison.
