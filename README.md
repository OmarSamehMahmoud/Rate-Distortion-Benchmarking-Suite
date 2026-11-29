# E30 — Rate–Distortion Benchmarking Suite

## Milestone 2 benchmark

The M2 runner compares JPEG, JPEG 2000, WebP and AVIF (where the installed Pillow build supports them) with pretrained CompressAI image models. Learned-codec bitrate is calculated from the actual entropy-coded byte strings returned by \`compress()\`, and reconstruction uses \`decompress()\`.

### Windows CPU environment

The current project environment is Python 3.11, CPU PyTorch 2.2.2 and NumPy 1.26.4. The NumPy 1.x pin avoids the binary-compatibility issue observed with older compiled packages under NumPy 2.x.

Install the CPU PyTorch pair:

\`\`\`powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2 torchvision==0.17.2
\`\`\`

Then install the project dependencies:

\`\`\`powershell
python -m pip install -r requirements-m2.txt
\`\`\`

CompressAI includes native C++ entropy-coder extensions. This repository now includes a GitHub Actions workflow that builds a Windows/Python 3.11 wheel on a hosted Windows runner. After the workflow succeeds, download its artifact named \`compressai-1.2.4-windows-cp311-torch2.2.2-cpu\`, then install the wheel into the active virtual environment with \`python -m pip install .\path\to\the\downloaded.whl\`. The workflow must pass its import smoke test before the wheel is considered usable.

Verify the dependency:

\`\`\`powershell
python -c "import compressai; from compressai.zoo import image_models; print(compressai.__version__); print([m for m in ('bmshj2018-hyperprior','mbt2018-mean') if m in image_models])"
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
