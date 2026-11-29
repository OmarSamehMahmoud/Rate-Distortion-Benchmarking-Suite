# E30 — Rate–Distortion Benchmarking Suite

## Milestone 2 benchmark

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
