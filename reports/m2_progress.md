# E30 — Milestone 2 Progress Report

**Project:** Rate–Distortion Benchmarking Suite: Classical vs. Learned Image Codecs  
**Team:** Omar Sameh Mahmoud — Dataset and Baseline Pipeline; David John Dawoud — Model and Algorithm Integration; Abdelrahman Refaat Saeed — Evaluation and Protocol Design

## 1. Overview

Milestone 2 extends the initial feasibility baseline into a reproducible comparison of classical image formats and pretrained learned image-compression models. The benchmark measures compressed payload size, reconstruction quality and separate encoding/decoding performance.

## 2. M2 implementation

The runner evaluates:

- **Classical codecs:** JPEG, JPEG 2000, WebP and AVIF.
- **Learned codecs:** pretrained CompressAI `bmshj2018-hyperprior` and `mbt2018-mean`, using real `compress()` and `decompress()` calls.
- **Image handling:** RGB conversion, replicate padding to a multiple of 64 for learned models, and cropping reconstructions to original dimensions.
- **Quality metrics:** PSNR, MS-SSIM and LPIPS.
- **Timing:** one excluded warm-up, repeated encode/decode measurements, and separate learned-model loading time.
- **Outputs:** per-image CSV, aggregate CSV/JSON, environment metadata and a PSNR rate–distortion plot.

Learned-codec BPP is calculated from the actual entropy-coded byte strings returned by CompressAI. This is payload-only and excludes external container/header overhead.

## 3. Verified Windows CPU build

A GitHub Actions Windows runner successfully built and installed CompressAI 1.2.4 for Python 3.11 / CPU PyTorch 2.2.2. The workflow imported its native extensions and completed real pretrained compression/decompression round trips for both learned models.

A full Kodak benchmark then completed successfully on the hosted Windows CPU runner.

- **Workflow:** [Windows CompressAI build and Kodak benchmark](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46312415848)
- **Commit:** `ec71de7e120fdd0ee1e910d3fd43f8e11f5b672c`
- **Dataset:** Kodak, 24 images.
- **Operating points:** six settings per codec/model.
- **Rows:** 864 total; all 864 have status `ok`.
- **Configuration:** Windows runner, Python 3.11.9, PyTorch 2.2.2+cpu, NumPy 1.26.4, Pillow 11.3.0, CompressAI 1.2.4, CPU-only, two measured repetitions after one warm-up.
- **Artifacts:** `benchmark_results.csv`, `benchmark_summary.csv`, `benchmark_summary.json`, `run_metadata.json`, and `rate_distortion_psnr.png`. The verified Windows wheel is also uploaded by the workflow.

## 4. Kodak results — verified M2 measurements

Mean values across all 24 Kodak images:

| Codec / operating point | Mean BPP | Mean PSNR (dB) | Encode (s) | Decode (s) |
|---|---:|---:|---:|---:|
| JPEG, quality 6 | 0.1642 | 24.70 | 0.00163 | 0.00196 |
| JPEG 2000, ratio 50:1 | 0.4791 | 28.44 | 0.12907 | 0.01320 |
| WebP, quality 6 | 0.2475 | 28.51 | 0.04694 | 0.00758 |
| AVIF, quality 6 | 0.0719 | 25.63 | 0.04756 | 0.00684 |
| bmshj2018-hyperprior, quality 4 | 0.4784 | 32.83 | 0.35266 | 0.42925 |
| mbt2018-mean, quality 4 | 0.4606 | 32.94 | 0.37244 | 0.44903 |
| bmshj2018-hyperprior, quality 6 | 0.9388 | 36.72 | 0.69046 | 0.76241 |
| mbt2018-mean, quality 6 | 0.9144 | 36.88 | 0.73844 | 0.81341 |

At approximately 0.46–0.48 BPP, the two learned models achieved about 32.8–32.9 dB mean PSNR on this Kodak run. JPEG 2000 at a similar measured bitrate reached about 28.4 dB. These are measured operating points, not a claim that codec quality parameters are equivalent.

### Interpretation and caveats

- The learned models provide higher measured PSNR at the listed near-matched bitrate, but their CPU encode/decode times are substantially longer than the classical codecs in this hosted-runner environment.
- AVIF quality settings 1/2 and 4/5 produced identical aggregate BPP and quality in this run. This indicates quantization/encoder plateaus at these low quality values; those repeated operating points should not be interpreted as independent improvements.
- The CI run used two repetitions to fit the hosted runner time limit. For a final timing study, rerun with more repetitions on a controlled machine and report the machine configuration.
- Timings are from GitHub's hosted Windows runner. They are not predictions of performance on the user's laptop.
- Learned BPP counts entropy-coded payload bytes and excludes external container/header overhead. Classical file BPP includes the encoded file bytes.
- The rate–distortion comparison should be interpreted using measured BPP, not matching numeric quality settings.

## 5. Historical M1 feasibility reference

The M1 report records the following measurements for Kodak `kodim01.png` (768 × 512):

| Codec / setting | BPP | PSNR |
|---|---:|---:|
| JPEG, quality 75 | 1.8817 | 32.40 dB |
| bmshj2018-hyperprior, quality 3 | 0.5266 | 28.68 dB |

These values remain historical context only. They are not bitrate-matched and are not included in the M2 aggregate results.

## 6. Expanded dataset results and CLIC follow-up

The expanded Windows CPU run ([workflow run 46494218504](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46494218504), commit `ec3f358c19a71d4952d5164ffb94ed78b68dc811`) successfully completed and uploaded Kodak and Tecnick before the six-hour job limit was reached during CLIC processing.

| Dataset | Images | Expected rows | Verified rows | Status |
|---|---:|---:|---:|---|
| Kodak | 24 | 864 | 864 / 864 | PASS |
| Tecnick | 40 | 1,440 | 1,440 / 1,440 | PASS |
| CLIC 2021 professional validation | 41 | 1,476 | No complete artifact | INCOMPLETE — rerun separately |

For both completed datasets, all 36 operating-point rows per image have `status=ok`, with BPP and PSNR present. The Kodak artifact contains 864 successful rows and the Tecnick artifact contains 1,440 successful rows. CLIC was interrupted by the six-hour workflow limit while processing the dataset; its artifact directory was empty, so no CLIC measurements are reported.

- [Kodak artifact](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46494218504/artifacts/15442170186)
- [Tecnick artifact](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46494218504/artifacts/15441572390)

The workflow has been changed so push-triggered verification runs Kodak and Tecnick, while a manual workflow dispatch can select exactly one dataset. Run the CLIC validation selection separately from the [GitHub Actions workflow page](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/workflows/compressai-windows-wheel.yml) on branch `m2-reliability-fixes`. The per-dataset validation gate still requires exactly 36 successful rows per image and non-empty BPP/PSNR fields before a dataset is accepted.

## 7. Reproducibility and next steps

1. Download the verified Windows CompressAI wheel and install it in the Python 3.11 virtual environment.
2. Run the isolated CLIC 2021 validation benchmark and verify all 1,476 expected rows.
3. Reproduce selected datasets locally with `--repetitions 10` (or higher) for a controlled timing study.
4. Compare codecs at matched measured BPP and report dataset-level variability, not only aggregate means.
5. Keep hosted-runner timing and local-machine timing as separate experimental results.

## 8. Summary

M2 has completed full Kodak (24 images; 864/864 successful rows) and Tecnick (40 images; 1,440/1,440 successful rows) Windows CPU benchmarks across four classical codecs and two pretrained learned models. The native CompressAI build and real entropy-coded learned bitstreams are verified. CLIC 2021 validation remains incomplete because the combined six-hour job limit was reached; it is now configured for an isolated run. Controlled repeat timing remains outstanding.
