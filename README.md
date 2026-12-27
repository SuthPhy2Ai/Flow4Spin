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
  <a href="#license">License</a>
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

## License

Released under the [MIT License](LICENSE).
