# Diliberto--Straus Networks (DS-Net)

This repository contains the PyTorch implementation of **Diliberto--Straus Networks (DS-Net)** (`SpatialDSLayer`), the custom inference-only **Triton fused kernel** (`fused_ds_triton.py`), and the matched-budget (~50,000-parameter) PDE, visual recognition, ablation, and GPU latency benchmarks reported in our IMLO 2026 study.

## Verify recorded benchmark results

All reported numerical results are stored under `results/benchmarks/`. To validate integrity and print the headline tables with only the Python standard library:

```sh
python scripts/verify_results.py
```

To regenerate the two-panel summary figure (Burgers PDE MSE and NVIDIA L4 FP32 latency) with Matplotlib:

```sh
python scripts/plot_dsnet_overview.py --output runs/dsnet_overview.png
```

## Architecture Overview

`experiments_paper/ds_layers.py` implements `SpatialDSLayer`, a differentiable coordinate-leveling block inspired by the classical Diliberto--Straus successive leveling algorithm. Along each spatial axis, the layer computes a numerically stable log-sum-exp soft envelope midpoint $\tilde{m}_d(z; \beta)$ with learnable inverse temperature $\beta = 0.25 + \operatorname{softplus}(\rho)$ (initialized at $\beta = 15$), channel-wise sigmoid gates $\sigma(g_d)$, and channel-wise scales $s_d$, applied sequentially across orthogonal axes ($\mathcal{L}_y(\mathcal{L}_x(r))$). Each block adds only $4C + 1$ trainable scalars.

## Reproducing the Benchmarks

Use Python 3.10 or newer with compatible PyTorch and torchvision CUDA builds. Fused-kernel timing requires Triton on a supported Linux/CUDA GPU (our GPU benchmarks were recorded on an NVIDIA L4 with PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128).

```sh
python -m pip install -r requirements.txt
```

### 1. Continuous Physical Fields & Mechanistic Ablations

```sh
# 64x64 viscous Burgers PDE operator regression (12 models, 3 seeds, ~50k params)
python -m experiments_paper.exp02_burgers_operator --device cuda --seeds 0 1 2 --epochs 100 --batch-size 16 --output-dir runs/burgers

# Eight-way DS component ablation (sequential vs. simultaneous, gating, scaling, beta)
python -m experiments_paper.exp03_ds_ablation --device cuda --seeds 0 1 2 --epochs 100 --batch-size 16 --output-dir runs/ablation

# 32x32 2x2 architecture-by-loss factorial control
python -m experiments_paper.exp07_architecture_loss_factorial --device cuda --seeds 0 1 2 --grid-x 32 --grid-t 32 --train-samples 300 --test-samples 80 --epochs 25 --batch-size 16 --output-dir runs/factorial

# Parameterized 2D static-shock boundary-condition benchmark
python -m experiments_paper.exp01_static_shocks --device cuda --seeds 0 1 2 --epochs 100 --batch-size 16 --output-dir runs/static_shocks
```

### 2. Matched-Budget Visual Recognition

```sh
# Grayscale benchmarks (MNIST, Fashion-MNIST, USPS; 3 seeds, ~50k params)
python -m experiments_paper.exp04_clean_grayscale --device cuda --seeds 0 1 2 --epochs 50 --batch-size 128 --output-dir runs/grayscale --save-checkpoints

# Low-data Fashion-MNIST sample efficiency (10% and 25% subsets, 75 epochs)
python -m experiments_paper.exp06_clean_sample_efficiency --device cuda --datasets fashion_mnist --fractions 0.10 0.25 --seeds 0 1 2 --epochs 75 --batch-size 128 --output-dir runs/fashion_subsets

# Native 96x96 STL-10 (5,000 labeled train / 8,000 test; completed archive covers seeds 0 and 1)
python -m experiments_paper.exp14_stl10 --device cuda --seeds 0 1 --epochs 50 --batch-size 64 --output-dir runs/stl10 --save-checkpoints
```

### 3. GPU Latency Profiling & Fused Triton Kernel

```sh
# FP32 & FP16 inference (batch 1 / batch 64), training step timing, and Triton fused kernel
python -m experiments_paper.exp12_fashion_efficiency --device cuda --checkpoint-results runs/grayscale --output-dir runs/fashion_latency
```

## Recorded Results Structure

- `results/benchmarks/exp02_burgers_operator.csv` — 64×64 viscous Burgers ID/OOD results (12 models, 3 seeds)
- `results/benchmarks/exp03_ds_ablation.csv` — Sequential vs. simultaneous and component ablations
- `results/benchmarks/exp07_factorial.csv` — 32×32 architecture-by-loss factorial pilot
- `results/benchmarks/exp08_resolution_ood.csv` — Zero-shot 32×32 → 64×64 resolution transfer
- `results/benchmarks/exp01_static_shocks.csv` — Parameterized static-shock stress test
- `results/benchmarks/exp04_clean_grayscale.csv` — MNIST, Fashion-MNIST, and USPS 3-seed aggregates
- `results/benchmarks/exp06_sample_efficiency.jsonl` — Low-data Fashion-MNIST subsets
- `results/benchmarks/stl10/runs.jsonl` — Native 96×96 STL-10 (18 completed runs across seeds 0 and 1)
- `results/benchmarks/fashion_latency/runs.jsonl` — NVIDIA L4 FP32/FP16 eager & fused Triton latency records

Raw datasets and checkpoint binaries can be regenerated with the commands above and are excluded from this repository.
