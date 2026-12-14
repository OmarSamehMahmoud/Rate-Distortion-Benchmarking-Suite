# E30 — Rate–Distortion Benchmarking Suite

## Milestone 3: rate-controlled Kodak benchmark

Milestone 3 replaces the fixed-quality-index comparison with a per-image rate-controlled one, and
adds an independent verification pass over every number that the report quotes. The compiled
report is [report/main.pdf](report/main.pdf).

| Run | Protocol | Rows | Status |
|---|---|---:|---|
| `results/m3-kodak` | rate control to 0.15/0.25/0.35/0.50/0.75 bpp plus the eight learned quality points | 864 | 864 `ok` |
| `results/m3-kodak-grid6` | fixed 6-point grids, classical codecs only | 576 | 576 `ok` |
| `results/m3-kodak-grid24` | fixed 24-point grids, classical codecs only | 2,304 | 2,304 `ok` |
| `results/m3-kodak-j2k-highrate` | JPEG 2000 ratios 3–30 (reference curve up to about 2.5 bpp) | 336 | 336 `ok` |

Measured results (all tables are in the report):

- JPEG and JPEG 2000 land within ±1 % of the target rate on 119/120 and 118/120 points. WebP and
  AVIF reach that tolerance on only 56.7 % and 30.8 % of their points, because their integer
  quality index steps wider than the tolerance; the two fixed-grid ablations reproduce the same
  misses, so the limitation belongs to the parameterisation, not to the search.
- At matched rates the learned codecs win on every paired image, by +3.3 dB at 0.15 bpp rising to
  +5.9 dB at 0.75 bpp, and JPEG 2000 needs 3.1–3.6× the target rate to reach the learned PSNR.
- The high-rate JPEG 2000 sweep exists because the learned models reach 35–36 dB at 0.75 bpp,
  where JPEG 2000 needs about 2.4 bpp; without it every row of the iso-quality table above
  0.25 bpp would be censored.

Reproduce (the exact fixed grids of the two ablations are recorded in each
`run_metadata.json` under `fixed_grid`):

```powershell
python m3_benchmark.py --dataset .\data\kodak --output .\results\m3-kodak `
    --targets 0.15 0.25 0.35 0.50 0.75 --repetitions 10 --learned-repetitions 1 --threads 1

python report\analysis\analyze_m3.py   # writes report\build\tab_m3_*.tex and m3_summary.json
python report\analysis\verify_m3.py    # writes report\build\vcheck_m3.txt
```

`verify_m3.py` re-reads the raw per-image CSVs without importing the analysis script, so the
tables and the prose are checked by a second implementation rather than by the code that produced
them.

## Milestone 2 benchmark

## Verified Kodak run (2026-11-29)

The hosted Windows CPU workflow completed the 24-image Kodak benchmark successfully: **864/864 rows have status `ok`** across JPEG, JPEG 2000, WebP, AVIF, `bmshj2018-hyperprior`, and `mbt2018-mean`. The run used Python 3.11.9, CPU PyTorch 2.2.2, CompressAI 1.2.4, and two measured repetitions after one warm-up.

- [Workflow run and downloadable artifacts](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46312415848)
- [Milestone 2–3 report (PDF)](report/main.pdf)

CI timings are measurements from GitHub's hosted Windows runner, not from a developer laptop. The uploaded Kodak artifact contains per-image results, aggregate CSV/JSON, metadata, and the rate–distortion plot. For a higher-repeat local timing study, use `--repetitions 10` or higher.

`results/kodak/` in this repository is the earlier local attempt from before the CompressAI wheel existed: its 288 learned-codec rows carry `ModuleNotFoundError: compressai` and `status=error`, so the gate rejects the file (`python validate_results.py kodak 24` fails on purpose). The verified 864/864 run is the workflow artifact linked above; the verified Kodak data that this repository contains is the Milestone 3 run in `results/m3-kodak/`.


## Expanded dataset coverage and verified results

All three Windows CPU dataset benchmarks have now completed and passed their per-row validation gates:

| Dataset | Images | Successful rows | Status |
|---|---:|---:|---|
| Kodak | 24 | 864 / 864 | Verified |
| Tecnick | 40 | 1,440 / 1,440 | Verified |
| CLIC 2021 professional validation | 41 | 1,476 / 1,476 | Verified |
| **Total** | **105** | **3,780 / 3,780** | **Verified** |

Each image has 36 operating-point rows across JPEG, JPEG 2000, WebP, AVIF, `bmshj2018-hyperprior`, and `mbt2018-mean`. Every accepted row has `status=ok` and non-empty measured BPP and PSNR. The isolated CLIC run passed the full 1,476-row validation gate.

- [CLIC isolated workflow run](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46642782116)
- [CLIC validation results artifact](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46642782116/artifacts/15517771699)
- [Earlier Kodak and Tecnick workflow run](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46494218504)
- [Kodak results artifact](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46494218504/artifacts/15442170186)
- [Tecnick results artifact](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46494218504/artifacts/15441572390)

The CLIC artifact contains per-image measurements, aggregate CSV/JSON, run metadata, and the rate-distortion plot. See the [report](report/main.pdf) for measured results and interpretation.

All timings are from GitHub-hosted Windows CPU runners. They are not measurements from a developer laptop; use a controlled local run with more repetitions for hardware-specific timing conclusions.

The M2 runner compares JPEG, JPEG 2000, WebP and AVIF (where the installed Pillow build supports them) with pretrained CompressAI image models. Learned-codec bitrate is calculated from the actual entropy-coded byte strings returned by `compress()`, and reconstruction uses `decompress()`.

### Windows CPU environment

The current project environment is Python 3.11, CPU PyTorch 2.2.2 and NumPy 1.26.4. The NumPy 1.x pin avoids the binary-compatibility issue observed with older compiled packages under NumPy 2.x.

Install CPU PyTorch and the benchmark dependencies:

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2 torchvision==0.17.2
python -m pip install -r requirements-m2.txt
```

CompressAI publishes wheels for Linux and macOS, while the project needs its native entropy-coder extensions on Windows. The workflow `.github/workflows/compressai-windows-wheel.yml` therefore builds the pinned CompressAI 1.2.4 source with MSVC-compatible C++17 flags on a hosted Windows runner. It then imports both native extensions and performs real pretrained `compress()`/`decompress()` round trips for both benchmark models before uploading the wheel.

After the workflow succeeds, download the artifact named `compressai-1.2.4-windows-cp311-torch2.2.2-cpu`, then install it into the active virtual environment:

```powershell
python -m pip install .\path\to\compressai-1.2.4-cp311-cp311-win_amd64.whl
python -c "import compressai, compressai.ans, compressai._CXX; from compressai.zoo import image_models; print(compressai.__version__); print([m for m in ('bmshj2018-hyperprior','mbt2018-mean') if m in image_models])"
```

### Run the Kodak benchmark

```powershell
python m2_benchmark.py --dataset .\data\kodak --output .\results\kodak --device cpu --repetitions 10
```

Smoke test:

```powershell
python m2_benchmark.py --images .\data\kodak\kodim01.png --output .\results\smoke --device cpu --repetitions 2
```

### Generated artifacts

- `benchmark_results.csv`: per-image, per-codec measurements and status.
- `benchmark_summary.csv` / `benchmark_summary.json`: aggregate results.
- `run_metadata.json`: software versions, device, repetitions and status counts.
- `rate_distortion_psnr.png`: mean PSNR versus mean BPP.

Both codec families use one excluded warm-up and the mean of repeated encode/decode timings. Model loading is recorded separately. Unsupported classical codecs are marked `unavailable`. If any codec run fails, the CSV records the error and the process exits with status 2. A saved row count is not proof of successful execution; inspect the status counts and error notes. Compare codecs at similar **measured BPP**, not by assuming their quality parameters are equivalent.

Do not report Kodak, Tecnick or CLIC results until the corresponding full dataset run has completed and the outputs have been checked.
