# E30 — Rate–Distortion Benchmarking Suite

## Milestone 2 benchmark

## Verified Kodak run (2026-11-29)

The hosted Windows CPU workflow completed the 24-image Kodak benchmark successfully: **864/864 rows have status `ok`** across JPEG, JPEG 2000, WebP, AVIF, `bmshj2018-hyperprior`, and `mbt2018-mean`. The run used Python 3.11.9, CPU PyTorch 2.2.2, CompressAI 1.2.4, and two measured repetitions after one warm-up.

- [Workflow run and downloadable artifacts](https://github.com/OmarSamehMahmoud/Rate-Distortion-Benchmarking-Suite/actions/runs/46312415848)
- [Updated M2 progress report](reports/m2_progress.md)

CI timings are measurements from GitHub's hosted Windows runner, not from a developer laptop. The uploaded Kodak artifact contains per-image results, aggregate CSV/JSON, metadata, and the rate–distortion plot. For a higher-repeat local timing study, use `--repetitions 10` or higher.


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

The CLIC artifact contains per-image measurements, aggregate CSV/JSON, run metadata, and the rate-distortion plot. See the [M2 progress report](reports/m2_progress.md) for measured results and interpretation.

All timings are from GitHub-hosted Windows CPU runners. They are not measurements from a developer laptop; use a controlled local run with more repetitions for hardware-specific timing conclusions.

The M2 runner compares JPEG, JPEG 2000, WebP and AVIF (where the installed Pillow build supports them) with pretrained CompressAI image models. Learned-codec bitrate is calculated from the actual entropy-coded byte strings returned by \`compress()\`, and reconstruction uses \`decompress()\`.

### Windows CPU environment

The current project environment is Python 3.11, CPU PyTorch 2.2.2 and NumPy 1.26.4. The NumPy 1.x pin avoids the binary-compatibility issue observed with older compiled packages under NumPy 2.x.

Install CPU PyTorch and the benchmark dependencies:

\`\`\`powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2 torchvision==0.17.2
python -m pip install -r requirements-m2.txt
\`\`\`

CompressAI publishes wheels for Linux and macOS, while the project needs its native entropy-coder extensions on Windows. The workflow \`.github/workflows/compressai-windows-wheel.yml\` therefore builds the pinned CompressAI 1.2.4 source with MSVC-compatible C++17 flags on a hosted Windows runner. It then imports both native extensions and performs real pretrained \`compress()\`/\`decompress()\` round trips for both benchmark models before uploading the wheel.

After the workflow succeeds, download the artifact named \`compressai-1.2.4-windows-cp311-torch2.2.2-cpu\`, then install it into the active virtual environment:

\`\`\`powershell
python -m pip install .\path\to\compressai-1.2.4-cp311-cp311-win_amd64.whl
python -c "import compressai, compressai.ans, compressai._CXX; from compressai.zoo import image_models; print(compressai.__version__); print([m for m in ('bmshj2018-hyperprior','mbt2018-mean') if m in image_models])"
\`\`\`

### Run the Kodak benchmark

\`\`\`powershell
python m2_benchmark.py --dataset .\data\kodak --output .\results\kodak --device cpu --repetitions 10
\`\`\`

Smoke test:

\`\`\`powershell
python m2_benchmark.py --images .\data\kodak\kodim01.png --output .\results\smoke --device cpu --repetitions 2
\`\`\`

### Generated artifacts

- \`benchmark_results.csv\`: per-image, per-codec measurements and status.
- \`benchmark_summary.csv\` / \`benchmark_summary.json\`: aggregate results.
- \`run_metadata.json\`: software versions, device, repetitions and status counts.
- \`rate_distortion_psnr.png\`: mean PSNR versus mean BPP.

Both codec families use one excluded warm-up and the mean of repeated encode/decode timings. Model loading is recorded separately. Unsupported classical codecs are marked \`unavailable\`. If any codec run fails, the CSV records the error and the process exits with status 2. A saved row count is not proof of successful execution; inspect the status counts and error notes. Compare codecs at similar **measured BPP**, not by assuming their quality parameters are equivalent.

Do not report Kodak, Tecnick or CLIC results until the corresponding full dataset run has completed and the outputs have been checked.
