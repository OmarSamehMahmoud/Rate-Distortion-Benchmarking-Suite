# E30 — Milestone 2 Progress Report

**Project:** Rate–Distortion Benchmarking Suite: Classical vs. Learned Image Codecs  
**Team:** Omar Sameh Mahmoud — Dataset and Baseline Pipeline; David John Dawoud — Model and Algorithm Integration; Abdelrahman Refaat Saeed — Evaluation and Protocol Design

## 1. Overview

Milestone 2 advances the project from an initial feasibility baseline toward a reproducible comparison of classical image formats and pretrained learned image-compression models. The evaluation focuses on measured compressed payload size, reconstructed image quality and separate encoding/decoding performance.

## 2. M2 implementation

The benchmark runner now covers:

- **Classical codecs:** JPEG, JPEG 2000, WebP and AVIF, subject to the codecs available in the local Pillow build.
- **Learned codecs:** pretrained CompressAI image models, including \`bmshj2018-hyperprior\` and \`mbt2018-mean\`, using their real \`compress()\` and \`decompress()\` methods.
- **Image handling:** RGB conversion, replicate padding to a multiple of 64 for learned models, and cropping decoded images to their original dimensions.
- **Quality metrics:** PSNR, with MS-SSIM and LPIPS when the corresponding packages and image-size requirements are satisfied.
- **Timing:** separate encode/decode timings, one excluded warm-up, and repeated measurements for both classical and learned codecs. Learned model loading is recorded separately.
- **Artifacts:** per-image CSV, aggregate CSV/JSON, environment metadata and a PSNR rate–distortion plot.

Learned-codec BPP is calculated from the actual entropy-coded byte strings returned by CompressAI. It is payload-only and excludes any external container or file-header overhead.

## 3. Historical M1 feasibility reference

The M1 report records the following measurements for Kodak \`kodim01.png\` (768 × 512):

| Codec / setting | BPP | PSNR |
|---|---:|---:|
| JPEG, quality 75 | 1.8817 | 32.40 dB |
| bmshj2018-hyperprior, quality 3 | 0.5266 | 28.68 dB |

These values are retained as historical context. They are not bitrate-matched and must not be presented as a fair quality comparison or as new M2 results.

## 4. Execution status

The Kodak dataset has been downloaded locally and contains 24 images. A one-image invocation of the earlier runner wrote 36 CSV rows. However, the active Python 3.11 environment was subsequently checked and CompressAI was found to be absent. Therefore, the row count does not prove that learned-codec inference succeeded; those learned rows are unverified and are not used as performance results.

The environment uses CPU PyTorch 2.2.2 and NumPy 1.26.4. The earlier NumPy 2.x binary-compatibility warning was resolved by pinning NumPy to 1.26.4. The remaining blocker is the native CompressAI entropy-coder extension on Windows. A GitHub Actions workflow has now been added to build a Windows wheel on a hosted runner, avoiding the need for a local C++ compiler. The workflow has not yet been verified; its build and import smoke test must pass before learned-codec runs can be considered available.

JPEG 2000 and AVIF support also depends on the installed Pillow build. Unsupported codecs are explicitly reported as unavailable rather than counted as measured results.

## 5. Evaluation protocol

For each image and operating point, the runner records payload bytes, BPP, PSNR, optional MS-SSIM/LPIPS, and separate encode/decode times. Both codec families use one untimed warm-up followed by the configured number of repetitions; reported timings are arithmetic means. Learned model loading is reported separately.

Codec quality parameters are not treated as equivalent. Final comparisons will be made at similar measured BPP using rate–distortion curves. Missing metrics and unavailable codecs are documented rather than replaced with assumed values.

## 6. Next steps — Weeks 7–9

1. Run the hosted Windows CompressAI wheel workflow and verify the pretrained model zoo import.
2. Run a single-image smoke test and inspect status counts, actual payload BPP and decoded images.
3. Execute the full Kodak benchmark with available classical codecs and at least two pretrained learned models.
4. Extend evaluation to Tecnick and CLIC validation, then aggregate results across datasets.
5. Review rate–distortion curves, decode-time comparisons, limitations and reproducibility metadata for the final report.

## 7. Summary

The M2 runner now has a more consistent timing protocol, actual learned bitstream accounting, aggregate outputs and explicit failure reporting. The native Windows CompressAI build remains the key execution dependency. No new M2 performance numbers are claimed until that dependency is verified and a complete benchmark run finishes without codec errors.
