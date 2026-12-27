# Flow4Spin

Official open-source implementation, curated datasets, and interactive Jupyter Book tutorials for **Flow4Spin**: *Primal–Dual $\mathrm{SO}(3)$-Equivariant Riemannian Flow Matching and Exact Periodic Certification for Noncollinear and Frustrated Magnets*.

## Overview

`Flow4Spin` couples two complementary engines on the $N$-fold unit-sphere manifold $\mathcal{M} = (S^2)^N$:

- **Primal Leg (`flow4spin.neural`)**: Exact 3D $\mathrm{SO}(3)$-equivariant Riemannian flow matching (`SpinFlowNet`, `295,634` parameters, pretrained checkpoint `checkpoints/flow4spin_v4_seed42.pt`) that decouples exact full-graph effective fields from bounded-$k_{\max}=24$ equivariant tensor message passing over covariant single-ion anisotropy (`easy_axis` $\mathbf{n}_i \in S^2$ and general $3 \times 3$ `K_tensor`), deterministic 16-step geodesic midpoint integration, and batched double-precision GPU Riemannian L-BFGS (`polish_rlbfgs_torch`) or Riemannian Barzilai-Borwein (`polish_riemannian_torch`) refinement with cancellation-free Householder parallel transport.
- **Dual Leg (`flow4spin.tensor`)**: Translation-reduced $3B \times 3B$ Hermitian Bloch semidefinite programming (`solve_tensor_periodic_sdp`, generalizing Luttinger-Tisza and Lyons-Kaplan relaxations to arbitrary cell-periodic 3D Zeeman fields via $\mathbf{q}=0$ Schur-complement homogenization) paired with exact periodicity verification, outward rational $\pi$ intervals, and division-free Bareiss elimination over the Gaussian integers $\mathbb{Z}[i]$ (`certify_tensor_dual`) to deliver floating-point-free lower bounds $L_{\mathrm{exact}} \le E^*/N$.
- **Curated Datasets (`dataset/`)**: The certified 224-instance small-system synthetic training dataset (`dataset_v4_1_certified_224.pt`, $N \le 576$, with per-instance $\mathbb{Z}[i]$ audit ledger), all 11 first-principles DFT+TB2J exchange outputs (`*.out`), and the reference `MnPS3` honeycomb exchange input.
- **Interactive Tutorials (`doc/`)**: A standalone **Jupyter Book** walkthrough demonstrating dataset inspection, two-stage flow-matching training, zero-shot disordered/field inference with exact $\mathbb{Z}[i]$ certification, and read-only publication figure reproduction.
- **Provenance & Diagnostics (`flow4spin.provenance`, `flow4spin.diagnostics`)**: Cryptographic data provenance (`VerifiedDataStore` with SHA-256 ledger and read-only consumer guard for figure/diagnostic scripts) plus a 14-check verification suite (`--test on`; disabled by default).

## Repository Layout

```text
Flow4Spin/
├── LICENSE                                         # MIT License
├── CITATION.cff                                    # Software citation metadata (CFF 1.2.0, v4.0.0)
├── pyproject.toml                                  # PEP-621 package & optional extras (dev, docs, figures, cluster-sdp, spirit)
├── README.md
├── dataset/                                        # Curated public datasets + Dataset Card
│   ├── README.md                                   # Complete schema, SHA-256 hashes, OOD holdout spec & loading examples
│   ├── synthetic_certified_224/
│   │   ├── dataset_v4_1_certified_224.pt           # 224 certified small periodic lattices (N <= 576)
│   │   └── dataset_v4_1_audit.json                 # Complete per-instance certification & multi-solver audit
│   ├── dft_tb2j/                                   # 11 first-principles DFT+TB2J exchange outputs (*.out)
│   └── reference_inputs/
│       └── MnPS3_detailed_Jij.json                 # Immutable 2D honeycomb reference input
├── doc/                                            # Executable Jupyter Book tutorial suite
│   ├── _config.yml                                 # Jupyter Book configuration
│   ├── _toc.yml                                    # Book table of contents (4 chapters)
│   ├── requirements.txt                            # Documentation build dependencies
│   ├── intro.md                                    # Tutorial overview & workflow guide
│   ├── 01_dataset_inspection.ipynb                 # Inspect certified v4.1 dataset & DFT+TB2J exchange graphs
│   ├── 02_training_workflow.ipynb                  # End-to-end Stage-A CFM + Stage-B energy rollout training
│   ├── 03_inference_and_certification.ipynb        # Zero-shot disordered Pd/Fe/Ir, magnetic tweezers & Z[i] Bareiss cert
│   └── 04_figure_reproduction.ipynb                # Read-only VerifiedDataStore provenance & publication figure plots
├── checkpoints/
│   ├── flow4spin_v4_seed42.pt                      # Frozen pretrained Flow4Spin v4.0.0 weights (295,634 params)
│   └── flow4spin_v4_seed42.train_log.json          # Primary seed-42 training trajectory log
├── data/
│   ├── figure_data/                                # 22 read-only locked, SHA-256-verified JSON/NPZ benchmark datasets
│   ├── inputs/MnPS3_detailed_Jij.json              # Locked reference input used by benchmark scripts
│   └── tb2j_examples/                              # 11 DFT+TB2J *.out files used by benchmarks and tests
├── provenance/
│   ├── DATA_PROVENANCE_MANIFEST.json               # 24-entry cryptographic data provenance ledger
│   └── RELEASE_MANIFEST_V4.json                    # Complete SHA-256 manifest covering every release file
├── src/flow4spin/
│   ├── neural/                                     # (S^2)^N geometry, exact SO(3) SpinFlowNet, Flow4SpinSolver, RBB/R-LBFGS
│   ├── tensor/                                     # TensorSpinProblem, TB2J parser, 3Bx3B Bloch SDP, Z[i] Bareiss cert, baselines
│   ├── provenance/                                 # R/W whitelist policy.json, PEP-578 audit hook, VerifiedDataStore
│   └── diagnostics/                                # 14-check `test==on` diagnostic suite (default `test==false`)
├── scripts/
│   ├── build_dataset_v4_certified.py               # Stage-1 certified 224-instance synthetic dataset builder
│   ├── refine_dataset_v4.py                        # Stage-2 physics-guided Eisenstein-C6 & 3D refinement -> v4.1
│   ├── train_flow4spin_ddp.py                      # Two-stage CFM + differentiable energy-rollout trainer (single-GPU / DDP)
│   ├── run_verified_benchmarks.py                  # DFT+TB2J, external fields, mesoscopic scaling & inference ablations
│   ├── run_v4_disordered_benchmarks.py             # Zero-shot 10%-vacancy & pinning-disorder fcc-Pd/Fe/Ir(111) benchmarks
│   ├── run_v4_mesoscopic_scaling.py                # 8-scale pinning-disordered fcc-Pd/Fe/Ir(111) ladder (18^2 -> 1500^2)
│   ├── run_v4_pure_mc_supplement.py                # Compiled-C sequential SA-MC+OR & GPU RBB 500 baselines
│   ├── run_v4_relaxation_trajectories.py           # Step-by-step relaxation trajectories on 72^2 pinning-disordered Pd/Fe/Ir
│   ├── run_v4_disordered_viz.py                    # Disordered texture & ODE flow-evolution generator (Fig. 3 & Fig. S3)
│   ├── run_v4_so3_stress.py                        # Haar-random 3D SO(3) equivariance stress test (Fig. S7a)
│   ├── run_diagnostics.py                          # CLI diagnostic runner (`--test on` / default `--test false`)
│   ├── c_baselines/std_samc_or.c                   # Coloring-free compiled-C sequential SA-MC + over-relaxation CSR engine
│   └── figures/                                    # 13 publication figure scripts + generate_all_figures.py + 3 helpers
└── tests/
    └── test_flow4spin_release.py                   # SO(3) equivariance, TB2J, Bareiss cert, DDP, RW-GUARD, dataset & doc tests
```

## Quick Start & Verification

```bash
git clone https://github.com/SuthPhy2Ai/Flow4Spin.git
cd Flow4Spin

pip install -e ".[dev]"                  # Core + pytest + optional cluster-SDP (cvxpy, clarabel)
# Optional extras:
#   pip install -e ".[docs]"             # Build Jupyter Book tutorials in doc/
#   pip install -e ".[figures]"          # Reproduce all 13 publication figures (including 3D PyVista/Hofmann panels)
#   pip install -e ".[spirit]"           # Optional Spirit LLG/MC baseline wrapper

# Run automated verification & security test suite
FLOW4SPIN_TEST=on pytest -v

# Run 14-check diagnostic suite (default is --test false)
python scripts/run_diagnostics.py --test on

# Reproduce all 13 publication figures (6 Main + 7 SI, read-only on locked data)
python scripts/figures/generate_all_figures.py --out-dir figures/
```

### Python API Example

```python
from flow4spin import Flow4SpinSolver, SpinFlowProposal, build_commensurate_skyrmion_2d

problem = build_commensurate_skyrmion_2d(28, 32, J_fm=1.0, D=1.0, Bz=0.45, dmi_type="neel")
proposal = SpinFlowProposal.from_pretrained(
    "checkpoints/flow4spin_v4_seed42.pt",
    device="cpu",
    gpu_polish_steps=80,
)
solver = Flow4SpinSolver(proposal, num_samples=8, certify_right_leg=True)

result = solver.solve(problem, seed=42)
print(
    f"Best: {result.energy_per_site_mev:.4f} | "
    f"Median: {result.median_energy_per_site_mev:.4f} meV/site | "
    f"Q = {result.topological_charge_Q:.1f}"
)
print(
    f"Certified lower bound: {result.exact_lower_per_site_mev:.4f} meV/site "
    f"(verified={result.exact_verified})"
)
```

## Interactive Jupyter Book Tutorials (`doc/`)

All four notebooks in [`doc/`](doc/) are pre-executed with authentic outputs and embedded plots so they render directly on GitHub, and can be compiled into an HTML book locally:

```bash
pip install -e ".[docs]"
jupyter-book build doc/
```

1. **[01_dataset_inspection.ipynb](doc/01_dataset_inspection.ipynb)**: Inspect the 224-instance certified `v4.1` training set (`dataset/synthetic_certified_224/`), verify OOD holdout separation and $\mathbb{Z}[i]$ optimality gaps, and parse a first-principles DFT+TB2J crystal (`dataset/dft_tb2j/CuO_exchange.out`).
2. **[02_training_workflow.ipynb](doc/02_training_workflow.ipynb)**: Run a live Stage-A Riemannian conditional flow-matching (CFM) + Stage-B differentiable energy-rollout training workflow directly from `dataset/synthetic_certified_224/dataset_v4_1_certified_224.pt`, visualize the loss trajectory, and configure full multi-GPU DDP training.
3. **[03_inference_and_certification.ipynb](doc/03_inference_and_certification.ipynb)**: Load frozen `checkpoints/flow4spin_v4_seed42.pt` to run zero-shot inference on a 10%-vacancy frustrated `fcc-Pd/Fe/Ir(111)` monolayer (comparing against R-LBFGS), write $Q=-3$ skyrmions with localized three-tip magnetic tweezers, and run exact $\mathbb{Z}[i]$ Bareiss certification on `dataset/dft_tb2j/CrSBr_exchange.out`.
4. **[04_figure_reproduction.ipynb](doc/04_figure_reproduction.ipynb)**: Audit cryptographic provenance via `VerifiedDataStore`, reproduce key manuscript figure panels directly from locked `data/figure_data/`, and invoke `scripts/figures/generate_all_figures.py`.

## Full Reproduction Pipeline

### 1. Certified Synthetic Dataset (`v4.1`) & Model Training

```bash
# Optional: regenerate the 224-instance certified small-system training set from scratch (GPU recommended)
python scripts/build_dataset_v4_certified.py
python scripts/refine_dataset_v4.py

# Train Flow4Spin v4.0.0 on the curated certified dataset (120 CFM + 40 differentiable energy-rollout epochs)
python scripts/train_flow4spin_ddp.py \
  --dataset dataset/synthetic_certified_224/dataset_v4_1_certified_224.pt \
  --output checkpoints/flow4spin_v4_seed42.pt \
  --seed 42 --so3-augment --test on
```

### 2. Verified Zero-Shot Disordered, Field, DFT+TB2J & Scaling Benchmarks

```bash
mkdir -p outputs

# Compile the standard sequential CSR C SA-MC+OR baseline library (Linux GCC / OpenMP;
# on macOS, install GCC via Homebrew and invoke e.g. gcc-14 instead of Apple Clang)
gcc -O3 -fopenmp -shared -fPIC scripts/c_baselines/std_samc_or.c -o outputs/libstd_samc_or.so -lm

# Zero-shot quenched-disorder fcc-Pd/Fe/Ir(111) monolayers (18^2–1500^2 mesoscopic pinning + vacancy robustness)
python scripts/run_v4_disordered_benchmarks.py \
  --ckpt checkpoints/flow4spin_v4_seed42.pt \
  --out outputs/v4_disordered_zeroshot.json
python scripts/run_v4_mesoscopic_scaling.py \
  --ckpt checkpoints/flow4spin_v4_seed42.pt \
  --scales 18:4,24:4,48:4,96:4,240:4,480:1,960:1,1500:1 \
  --out outputs/v4_mesoscopic_scaling.json
python scripts/run_v4_pure_mc_supplement.py \
  --so outputs/libstd_samc_or.so --mode meso \
  --scales 18:4,24:4,48:4,96:4,240:4,480:1,960:1,1500:1 \
  --merge-into outputs/v4_mesoscopic_scaling.json \
  --out outputs/pure_mc_meso.json
python scripts/run_v4_pure_mc_supplement.py \
  --so outputs/libstd_samc_or.so --mode parity_supplement \
  --scales 18:4,24:4,48:4,96:4,240:4,480:1,960:1,1500:1 \
  --ckpt checkpoints/flow4spin_v4_seed42.pt \
  --out outputs/v4_parity_supplement.json
python scripts/run_v4_relaxation_trajectories.py \
  --ckpt checkpoints/flow4spin_v4_seed42.pt \
  --c-lib outputs/libstd_samc_or.so \
  --out outputs/v4_relaxation_trajectories.json
python scripts/run_v4_disordered_viz.py \
  --ckpt checkpoints/flow4spin_v4_seed42.pt \
  --out-npz outputs/v4_disordered_viz.npz \
  --out-meta outputs/v4_disordered_viz_meta.json

# Haar-random 3D SO(3) equivariance stress test
python scripts/run_v4_so3_stress.py \
  --ckpt checkpoints/flow4spin_v4_seed42.pt \
  --out outputs/v4_so3_stress.json

# Complete DFT+TB2J (15 supercells), 16 non-oblique + 7-point polar-tilt external fields, mesoscopic scaling & inference ablations
python scripts/run_verified_benchmarks.py --checkpoint checkpoints/flow4spin_v4_seed42.pt --device cuda --test on
```

## Publication Figure Inventory (13 Active Scripts: Main Figs. 1–6 + SI Figs. S1–S7)

| Paper Figure | Script (`scripts/figures/`) | Output Prefix |
| :--- | :--- | :--- |
| **Main Fig. 1** | `generate_fig01_primal_dual_framework.py` | `fig01_primal_dual_framework` |
| **Main Fig. 2** | `generate_fig02_flow4spin_architecture.py` | `fig02_flow4spin_architecture` |
| **Main Fig. 3** | `generate_fig03_frustrated_chiral_glass.py` | `fig03_frustrated_chiral_glass` |
| **Main Fig. 4** | `generate_fig04_field_controlled_textures.py` | `fig04_field_controlled_textures` |
| **Main Fig. 5** | `generate_fig05_dft_crystal_textures_and_cert.py` | `fig05_dft_crystal_textures_and_cert` |
| **Main Fig. 6** | `generate_fig06_mesoscopic_textures_and_regimes.py` | `fig06_mesoscopic_textures_and_regimes` |
| **SI Fig. S1** | `generate_fig11_si_downfolding_reconstruction.py` | `fig11_si_downfolding_reconstruction` |
| **SI Fig. S2** | `generate_fig03_skyrmion_evolution.py` | `fig03_skyrmion_evolution` |
| **SI Fig. S3** | `generate_figS3_pdfeir_extended.py` | `figS3_pdfeir_extended` |
| **SI Fig. S4** | `generate_fig06_local_vs_global_order.py` | `fig06_local_vs_global_order` |
| **SI Fig. S5** | `generate_figS5_field_25cases.py` | `figS5_field_25cases` |
| **SI Fig. S6** | `generate_figS6_inference_ablations.py` | `figS6_controlled_ablations` |
| **SI Fig. S7** | `generate_figS8_so3_and_scaling_diagnostics.py` | `figS8_so3_and_scaling_diagnostics` |

> **Filename compatibility note:** Historical figure script names and output prefixes (`fig11_si_downfolding_reconstruction`, `fig03_skyrmion_evolution`, `fig06_local_vs_global_order`, `figS5_field_25cases`, `figS8_so3_and_scaling_diagnostics`) are intentionally preserved verbatim for SHA-256 provenance-manifest compatibility across `provenance/RELEASE_MANIFEST_V4.json` and manuscript LaTeX sources.

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
