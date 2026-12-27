<div align="center">

<h1>Flow4Spin</h1>

<p>
  <strong>Primal–Dual SO(3)-Equivariant Riemannian Flow Matching and Exact Periodic Certification<br>for Noncollinear and Frustrated Magnets</strong>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-00468B?style=flat-square" alt="License: MIT"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.9%2B-007368?style=flat-square" alt="Python 3.9+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-D55E00?style=flat-square" alt="PyTorch 2.1+"></a>
  <a href="doc/intro.md"><img src="https://img.shields.io/badge/Tutorials-Jupyter%20Book-4B5563?style=flat-square" alt="Jupyter Book Tutorials"></a>
  <a href="provenance/RELEASE_MANIFEST_V4.json"><img src="https://img.shields.io/badge/Release-v4.0.0-1F2937?style=flat-square" alt="Release v4.0.0"></a>
</p>

<p>
  <a href="#overview">Overview</a> •
  <a href="#visual-highlights">Highlights</a> •
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#interactive-tutorials">Tutorials</a> •
  <a href="#curated-datasets">Datasets</a> •
  <a href="#reproduction">Reproduction</a> •
  <a href="#citation">Citation</a>
</p>

</div>

<p align="center">
  <img src="assets/fig01_primal_dual_framework.png" alt="Flow4Spin Primal-Dual Framework" width="100%">
</p>
<p align="center">
  <em><strong>Primal–Dual Spin Ground-State Discovery and Exact Certification on (S²)<sup>N</sup>.</strong>
  Top (Primal): exact full-graph effective fields coupled with sparse SO(3)-equivariant Riemannian flow matching and manifold polish yield variational upper bounds E(<strong>S</strong>*)/N.
  Bottom (Dual): unitary Bloch <strong>q</strong>-space diagonalization into decoupled 3B × 3B Hermitian SDP cones and division-free Gaussian-integer ℤ[i] Bareiss elimination deliver floating-point-free lower bounds L<sub>exact</sub> ≤ E*/N.</em>
</p>

<br>

| Exact 3D $\mathrm{SO}(3)$ Equivariance | Zero-Shot Mesoscopic Scaling | Floating-Point-Free Bounds | Full Provenance & Tutorials |
| :---: | :---: | :---: | :---: |
| **`295,634`** params (`SpinFlowNet`)<br>ODE equivariance err. `~1.6 × 10⁻⁷` | Trained only on $N \le 576$<br>Scales to **$2.25 \times 10^6$ spins** ($1500^2$) | Exact $\mathbb{Z}[i]$ Bareiss certificates<br>**14 / 15** DFT crystals $\le 1.1 \times 10^{-4}\%$ gap | `224` certified graphs · `11` DFT+TB2J crystals<br>`4` executed notebooks · `13` figure scripts |

---

## Overview

**Flow4Spin** couples a physics-informed generative primal solver with an exact algebraic dual certifier on the $N$-fold unit-sphere manifold $\mathcal{M} = (S^2)^N$ for general bilinear-exchange, Dzyaloshinskii–Moriya (DMI), single-ion anisotropy, and arbitrary 3D Zeeman spin Hamiltonians:

- **Primal Engine (`flow4spin.neural`)**: Exact 3D $\mathrm{SO}(3)$-equivariant Riemannian flow matching (`SpinFlowNet`, `295,634` parameters, pretrained checkpoint `checkpoints/flow4spin_v4_seed42.pt`) that decouples exact full-graph effective fields $\mathbf{h}_i$ from bounded-$k_{\max}=24$ equivariant tensor message passing over covariant anisotropy (`easy_axis` $\mathbf{n}_i \in S^2$ and general $3 \times 3$ `K_tensor`), deterministic 16-step geodesic midpoint ODE integration, and batched double-precision GPU Riemannian L-BFGS / Barzilai–Borwein refinement with cancellation-free Householder parallel transport.
- **Dual Engine (`flow4spin.tensor`)**: Translation-reduced $3B \times 3B$ Hermitian Bloch semidefinite programming (`solve_tensor_periodic_sdp`, generalizing Luttinger–Tisza and Lyons–Kaplan relaxations to arbitrary cell-periodic 3D Zeeman fields via $\mathbf{q}=0$ Schur-complement homogenization) paired with exact periodicity verification, outward rational $\pi$ intervals, and division-free Bareiss elimination over $\mathbb{Z}[i]$ (`certify_tensor_dual`) to guarantee floating-point-free lower bounds $L_{\mathrm{exact}} \le E^*/N$.
- **Reproducible Assets (`dataset/`, `doc/`, `provenance/`)**: The 224-instance certified synthetic training set (`dataset_v4_1_certified_224.pt`), 11 first-principles DFT+TB2J crystal exchange files, 4 pre-executed Jupyter Book tutorials, cryptographic SHA-256 provenance verification (`VerifiedDataStore`), and a 14-check diagnostic verification suite.

---

## Visual Highlights

### First-Principles 3D DFT+TB2J Crystals & Exact ℤ[i] Certification

<p align="center">
  <img src="assets/fig05_dft_crystal_textures_and_cert.png" alt="3D First-Principles DFT Crystal Ground States and Exact Certification" width="96%">
</p>
<p align="center">
  <em>Lossless 1:1 3D crystal magnetic ground states reconstructed from DFT+TB2J exchange tensors (monoclinic CuO 3D spiral, orthorhombic FeP double helix, and CrSBr A-type antiferromagnet) alongside exact floating-point-free ℤ[i] Bareiss optimality gaps across 15 first-principles supercells.</em>
</p>

### 2D/3D Mesoscopic Spin Textures & Operational Regime Map

<p align="center">
  <img src="assets/fig06_mesoscopic_textures_and_regimes.png" alt="2D and 3D Mesoscopic Spin Textures and Operational Regime Map" width="96%">
</p>
<p align="center">
  <em>Mesoscopic spin textures across dimensionalities and symmetries (2D commensurate Néel skyrmion crystal, zero-field Bloch labyrinth, and 3D open-z chiral multilayer skyrmion-tube slab) together with the empirical operational regime map contrasting frustrated/inhomogeneous, certified bulk-crystal, and clean local-descent regimes.</em>
</p>

<details>
<summary><strong>More Visual Highlights — Network Architecture, Mesoscopic Disordered Scaling (up to 2.25M Spins) & External-Field Control</strong></summary>

<br>

#### Equivariant `SpinFlowNet` Architecture & Two-Stage Geodesic Training
<p align="center">
  <img src="assets/fig02_flow4spin_architecture.png" alt="Flow4Spin Equivariant Architecture and Two-Stage Training" width="96%">
</p>

#### Zero-Shot Quenched-Disorder Scaling (18² → 1500²) & Jamming Relief
<p align="center">
  <img src="assets/fig03_frustrated_chiral_glass.png" alt="Zero-Shot Quenched-Disorder Scaling and Topological Jamming Relief" width="96%">
</p>

#### Zero-Shot External-Field Texture Control (Tweezers, Gradients, Soliton Lattices & Tilted Fields)
<p align="center">
  <img src="assets/fig04_field_controlled_textures.png" alt="Zero-Shot External-Field Spin Texture Control" width="96%">
</p>

</details>

---

## Installation

```bash
git clone https://github.com/SuthPhy2Ai/Flow4Spin.git
cd Flow4Spin

# Core package + pytest + optional cluster-SDP solvers (cvxpy, clarabel)
pip install -e ".[dev]"
```

| Optional Extra | Command | Purpose |
| :--- | :--- | :--- |
| `dev` | `pip install -e ".[dev]"` | Unit/regression tests (`pytest`) + cluster-SDP (`cvxpy`, `clarabel`) |
| `docs` | `pip install -e ".[docs]"` | Build the interactive Jupyter Book in [`doc/`](doc/) |
| `figures` | `pip install -e ".[figures]"` | Reproduce all 13 publication figures (including 3D PyVista/Hofmann panels) |
| `spirit` | `pip install -e ".[spirit]"` | Optional external Spirit LLG/MC baseline wrapper |

---

## Quick Start

### Python API: Ground-State Discovery + Exact ℤ[i] Certification

```python
from flow4spin import Flow4SpinSolver, SpinFlowProposal, build_commensurate_skyrmion_2d

# 1. Build a 2D commensurate chiral skyrmion Hamiltonian (28 x 32, N = 896 spins)
problem = build_commensurate_skyrmion_2d(28, 32, J_fm=1.0, D=1.0, Bz=0.45, dmi_type="neel")

# 2. Load the frozen pretrained SO(3)-equivariant checkpoint
proposal = SpinFlowProposal.from_pretrained(
    "checkpoints/flow4spin_v4_seed42.pt",
    device="cpu",
    gpu_polish_steps=80,
)
solver = Flow4SpinSolver(proposal, num_samples=8, certify_right_leg=True)

# 3. Solve primal ground state and compute exact floating-point-free dual bound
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

### Verification & Figure Generation

```bash
# Run automated regression & provenance test suite
FLOW4SPIN_TEST=on pytest -v

# Run 14-check physics, numerical, and provenance diagnostic suite
python scripts/run_diagnostics.py --test on

# Reproduce all 13 publication figures (6 Main + 7 SI; strictly read-only on locked data)
python scripts/figures/generate_all_figures.py --out-dir figures/
```

---

## Interactive Tutorials

All four notebooks under [`doc/`](doc/) are pre-executed with authentic outputs and embedded plots so they render directly on GitHub, and can be built locally as a standalone **Jupyter Book** (`pip install -e ".[docs]" && jupyter-book build doc/`):

| Chapter | Notebook | Highlights |
| :---: | :--- | :--- |
| **01** | [`01_dataset_inspection.ipynb`](doc/01_dataset_inspection.ipynb) | Inspect the 224-instance certified `v4.1` dataset, verify OOD holdout separation and $\mathbb{Z}[i]$ optimality gaps, and parse DFT+TB2J exchange graphs (`CuO`). |
| **02** | [`02_training_workflow.ipynb`](doc/02_training_workflow.ipynb) | Run a live Stage-A Riemannian CFM + Stage-B differentiable energy-rollout training loop with $\mathrm{SO}(3)$ augmentation and plot loss curves. |
| **03** | [`03_inference_and_certification.ipynb`](doc/03_inference_and_certification.ipynb) | Zero-shot inference on a 10%-vacancy `fcc-Pd/Fe/Ir(111)` monolayer, $Q=-3$ three-tip magnetic tweezers, and exact $\mathbb{Z}[i]$ Bareiss certification on `CrSBr`. |
| **04** | [`04_figure_reproduction.ipynb`](doc/04_figure_reproduction.ipynb) | Audit SHA-256 provenance via `VerifiedDataStore`, plot mesoscopic scaling & 15-supercell DFT gaps, and run read-only figure generation. |

---

## Curated Datasets

Complete schemas, per-family statistics, OOD holdout guards, and SHA-256 checksums are documented in the Dataset Card ([`dataset/README.md`](dataset/README.md)).

| Artifact | Path | Description |
| :--- | :--- | :--- |
| **Pretrained Checkpoint** | `checkpoints/flow4spin_v4_seed42.pt` | Frozen `SpinFlowNet` weights (`295,634` params, `v4.0.0`) + training log |
| **Certified Synthetic Dataset** | `dataset/synthetic_certified_224/` | `224` small periodic lattices ($48 \le N \le 576$), 100% $\mathbb{Z}[i]$-certified with full audit ledger |
| **First-Principles DFT+TB2J** | `dataset/dft_tb2j/` | `11` real crystal exchange files (`BiFeO3`, `CrI3`, `CrSBr`, `CuO`, `FeO`, `FeP`, `FePS3`, `Fe`, `Mn5Si3`, `SrMnO3`, `hcpCo`) |
| **Reference & Figure Data** | `data/figure_data/`, `dataset/reference_inputs/` | `22` SHA-256-verified JSON/NPZ benchmark artifacts + `MnPS3` honeycomb exchange graph |

---

## Reproduction

<details>
<summary><strong>Repository Structure</strong></summary>

```text
Flow4Spin/
├── LICENSE                                         # MIT License
├── CITATION.cff                                    # Software citation metadata (CFF 1.2.0, v4.0.0)
├── pyproject.toml                                  # PEP-621 package & optional extras (dev, docs, figures, cluster-sdp, spirit)
├── README.md
├── assets/                                         # Optimized publication figures rendered in README
├── dataset/                                        # Curated public datasets + Dataset Card
│   ├── README.md                                   # Complete schema, SHA-256 hashes, OOD holdout spec & loading examples
│   ├── synthetic_certified_224/
│   │   ├── dataset_v4_1_certified_224.pt           # 224 certified small periodic lattices (N <= 576)
│   │   └── dataset_v4_1_audit.json                 # Complete per-instance certification & multi-solver audit
│   ├── dft_tb2j/                                   # 11 first-principles DFT+TB2J exchange outputs (*.out)
│   └── reference_inputs/
│       └── MnPS3_detailed_Jij.json                 # Immutable 2D honeycomb reference input
├── doc/                                            # Executable Jupyter Book tutorial suite (4 chapters)
├── checkpoints/
│   ├── flow4spin_v4_seed42.pt                      # Frozen pretrained Flow4Spin v4.0.0 weights (295,634 params)
│   └── flow4spin_v4_seed42.train_log.json          # Primary seed-42 training trajectory log
├── data/
│   ├── figure_data/                                # 22 SHA-256-verified JSON/NPZ benchmark datasets
│   ├── inputs/MnPS3_detailed_Jij.json              # Reference input used by benchmark scripts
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
    └── test_flow4spin_release.py                   # SO(3) equivariance, TB2J, Bareiss cert, DDP, provenance, dataset & doc tests
```

</details>

<details>
<summary><strong>Full Reproduction Pipeline (Dataset Build, DDP Training & Verified Benchmarks)</strong></summary>

#### 1. Certified Synthetic Dataset (`v4.1`) & Model Training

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

#### 2. Verified Zero-Shot Disordered, Field, DFT+TB2J & Scaling Benchmarks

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

</details>

<details>
<summary><strong>Publication Figure Inventory (13 Active Scripts: Main Figs. 1–6 + SI Figs. S1–S7)</strong></summary>

<br>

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

> **Filename compatibility note:** Historical figure script names and output prefixes (`fig11_si_downfolding_reconstruction`, `fig03_skyrmion_evolution`, `fig06_local_vs_global_order`, `figS5_field_25cases`, `figS8_so3_and_scaling_diagnostics`) are preserved verbatim for SHA-256 provenance-manifest compatibility across `provenance/RELEASE_MANIFEST_V4.json`.

</details>

---

## Citation

If you find **Flow4Spin** useful in your research, please cite this software (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{flow4spin2026,
  title   = {Flow4Spin: Primal--Dual SO(3)-Equivariant Riemannian Flow Matching and Exact Periodic Certification for Noncollinear and Frustrated Magnets},
  author  = {{Flow4Spin Contributors}},
  version = {4.0.0},
  year    = {2026},
  url     = {https://github.com/SuthPhy2Ai/Flow4Spin},
  license = {MIT}
}
```

## License

Released under the [MIT License](LICENSE).
