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

## 6. Expanded dataset results — all datasets verified

The first expanded Windows CPU run ([workflow run 46494218504](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46494218504), commit `ec3f358c19a71d4952d5164ffb94ed78b68dc811`) completed Kodak and Tecnick. Its six-hour limit was reached during CLIC, so CLIC was rerun in isolation. The isolated CLIC workflow ([run 46642782116](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46642782116), commit `eaca65c0774f796f096b923634e0aecd021a2681`) completed successfully, including the validation and artifact-upload steps.

| Dataset | Images | Expected rows | Verified rows | Status |
|---|---:|---:|---:|---|
| Kodak | 24 | 864 | 864 / 864 | PASS |
| Tecnick | 40 | 1,440 | 1,440 / 1,440 | PASS |
| CLIC 2021 professional validation | 41 | 1,476 | 1,476 / 1,476 | PASS |
| **Total** | **105** | **3,780** | **3,780 / 3,780** | **PASS** |

Each image contributes 36 rows: six operating points for each of four classical codecs and two pretrained learned models. The downloaded CLIC CSV was independently checked: exactly 1,476 rows, all 1,476 with `status=ok`, and no missing BPP or PSNR values. The artifact also contains `benchmark_summary.csv`, `benchmark_summary.json`, `run_metadata.json`, and `rate_distortion_psnr.png`.

- [Kodak artifact](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46494218504/artifacts/15442170186)
- [Tecnick artifact](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46494218504/artifacts/15441572390)
- [CLIC 2021 validation artifact](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46642782116/artifacts/15517771699)

### CLIC 2021 aggregate measurements

Mean values across all 41 professional-validation images:

| Codec / operating point | Mean BPP | Mean PSNR (dB) | Encode (s) | Decode (s) |
|---|---:|---:|---:|---:|
| JPEG, quality 6 | 0.1332 | 25.89 | 0.00948 | 0.00590 |
| JPEG 2000, ratio 50:1 | 0.4797 | 31.99 | 0.52110 | 0.06803 |
| WebP, quality 6 | 0.1871 | 30.03 | 0.25771 | 0.02994 |
| AVIF, quality 6 | 0.0670 | 27.32 | 0.13485 | 0.02564 |
| bmshj2018-hyperprior, quality 5 | 0.4915 | 35.65 | 3.69494 | 4.38405 |
| mbt2018-mean, quality 5 | 0.4845 | 35.97 | 7.88406 | 8.62131 |

At approximately 0.48–0.49 measured BPP, the learned models reach about 35.7–36.0 dB mean PSNR, compared with 32.0 dB for JPEG 2000 at 0.4797 BPP. This is a near-matched-bitrate comparison using measured payload rates, not matching quality parameter numbers. Learned-codec BPP is based on entropy-coded payload bytes and excludes external container/header overhead; classical BPP is based on encoded file bytes.

The CLIC learned-codec CPU timings are notably higher than the classical-codec timings in this hosted-runner run. Treat them as measurements of this specific GitHub runner and configuration, not predictions for a laptop or deployment device. The run used two measured repetitions after one excluded warm-up; a controlled timing study should use at least 10 repetitions on documented hardware.

## 7. Reproducibility and next steps

1. Download and install the verified Windows CompressAI wheel in the Python 3.11 virtual environment.
2. Reproduce selected datasets locally with `--repetitions 10` (or higher) for a controlled timing study.
3. Compare codecs at matched measured BPP and report dataset-level variability, not only aggregate means.
4. Keep hosted-runner timing and local-machine timing as separate experimental results.
5. Preserve the per-image CSV and metadata alongside plots so all aggregate claims remain traceable.

## 8. Summary

M2 has completed Kodak (24 images; 864/864 rows), Tecnick (40 images; 1,440/1,440 rows), and CLIC 2021 professional validation (41 images; 1,476/1,476 rows): **3,780/3,780 successful rows across 105 images**. All six codec/model families and their 36 operating points per image passed validation. The Windows CompressAI 1.2.4 native build and real entropy-coded learned bitstreams are verified. Hosted-runner timing is complete as an initial benchmark; controlled repeat timing on documented target hardware remains outstanding.
