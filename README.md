# DS-Net and Row/Column Offset Recovery

This repository contains the PyTorch implementation of Diliberto--Straus Networks
(DS-Net), the controlled synthetic row/column offset-recovery benchmark, and the
matched-budget PDE, vision, and GPU latency benchmarks reported in the IMLO 2026
study. All synthetic offset-recovery inputs and target grids are generated
locally from recorded seeds.

## Reproduce the offset-recovery experiment on CPU

Use Python 3.10 or newer in a fresh virtual environment. Run these commands
from the repository root. The full run takes about a minute of model training
on a two-thread CPU setup.

```sh
python -m pip install -r requirements-offset.txt --index-url https://download.pytorch.org/whl/cpu
python -m experiments_paper.exp15_offset_recovery --output-dir runs/offset_recovery
python scripts/verify_results.py
```

The first command uses the PyTorch CPU wheel index for Windows or Linux.
On macOS, use the same requirements file with the default pip index.
A fresh run writes `config.json`, `runs.csv`, and `summary.csv` under
`runs/offset_recovery`. Reference outputs are stored under
`results/offset_recovery`. The verifier reads the reference outputs by default;
to check a fresh run, pass its directory via:

```sh
python scripts/verify_results.py --offset-dir runs/offset_recovery
```

Compare numerical metrics against the recorded outputs within floating-point
tolerance, and expect training durations to vary by machine.

The held-out MSE figure can be regenerated with Matplotlib using:

```sh
python scripts/plot_offset_recovery.py
```

It reads `results/offset_recovery/summary.csv` by default and accepts a freshly
generated CSV via `--summary`.

### Controlled experiment design

- **Data:** 512 training and 256 held-out $24 \times 24$ grids. Each target sums
  four periodic cosine waves with strictly nonzero spatial frequencies along
  both axes. Training offsets are independent Gaussian row and column terms
  scaled by a uniform multiplier in $[0, 0.75]$.
- **Evaluation conditions:** Shared held-out grids across all models and five
  conditions: clean, 0.75 offsets, 1.5 strong offsets, a localized Gaussian
  bump, and a valid-axis-signal control presenting the exact 0.75 inputs while
  requiring the axis-aligned signal to be preserved.
- **Models:** Identity, direct two-way mean-centering, and direct fixed DS serve
  as deterministic baselines. Three width-16 CNNs share identical circular-padded
  convolutions, initialization seeds, and data order, differing only on the
  residual branch (identity, two-way mean-centering, or learnable
  `SpatialDSLayer`, which adds 65 parameters to 2,625).
- **Training:** AdamW with learning rate 0.002, batch size 32, 30 epochs, seeds
  0, 1, 2. Evaluation records MSE and the 95th percentile of per-grid maximum
  absolute error (`q95`), reporting sample standard deviations across CNN seeds
  and a single deterministic result per condition for direct baselines.

## Matched-budget PDE, vision, and GPU latency benchmarks

Install the full dependencies to rerun the GPU benchmarks. Use compatible
PyTorch and torchvision CUDA builds; fused-kernel timing also requires Triton on
a supported Linux/CUDA environment. The STL-10 and latency runs were recorded on
an NVIDIA L4 GPU (PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128).

```sh
python -m pip install -r requirements.txt
python -m experiments_paper.exp02_burgers_operator --device cuda --seeds 0 1 2 --epochs 100 --batch-size 16 --output-dir runs/burgers
python -m experiments_paper.exp07_architecture_loss_factorial --device cuda --seeds 0 1 2 --grid-x 32 --grid-t 32 --train-samples 300 --test-samples 80 --epochs 25 --batch-size 16 --output-dir runs/factorial
python -m experiments_paper.exp04_clean_grayscale --device cuda --seeds 0 1 2 --epochs 50 --batch-size 128 --output-dir runs/grayscale --save-checkpoints
python -m experiments_paper.exp06_clean_sample_efficiency --device cuda --datasets fashion_mnist --fractions 0.10 0.25 --seeds 0 1 2 --epochs 75 --batch-size 128 --output-dir runs/fashion_subsets
python -m experiments_paper.exp14_stl10 --device cuda --seeds 0 1 --epochs 50 --batch-size 64 --output-dir runs/stl10 --save-checkpoints
python -m experiments_paper.exp12_fashion_efficiency --device cuda --checkpoint-results runs/grayscale --output-dir runs/fashion_latency
```

The STL-10 command uses only the 5,000 labeled training images and 8,000 test
images at native $96 \times 96$ resolution; recorded runs cover seeds 0 and 1
(18 completed runs). Fashion-MNIST latency measurements use seed-0 final
checkpoints across five timing trials (recreated timings depend on the GPU and
software stack).

Recorded CSV and JSONL outputs for these benchmarks are included under
`results/benchmarks/`. Raw datasets and checkpoint binaries can be regenerated
with the scripts above and are excluded from this repository.
