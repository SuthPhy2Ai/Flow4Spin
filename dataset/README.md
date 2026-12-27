# Flow4Spin Curated Datasets (`dataset/`)

This directory consolidates all authoritative datasets used to train, evaluate, and certify **Flow4Spin v4.0.0**, comprising the physics-audited `v4.1` certified synthetic training set, 11 first-principles DFT+TB2J exchange files, and the 2D honeycomb reference input.

## Directory Contents

```text
dataset/
├── README.md                                   # This Dataset Card
├── synthetic_certified_224/
│   ├── dataset_v4_1_certified_224.pt           # 224 certified small periodic lattices (22.2 MB)
│   └── dataset_v4_1_audit.json                 # Complete per-instance solver & Z[i] Bareiss audit
├── dft_tb2j/                                   # 11 first-principles DFT+TB2J exchange files (*.out)
└── reference_inputs/
    └── MnPS3_detailed_Jij.json                 # 2D honeycomb reference exchange graph
```

## 1. Certified Small-System Synthetic Training Set (`dataset_v4_1_certified_224.pt`)

- **File**: `dataset/synthetic_certified_224/dataset_v4_1_certified_224.pt`
- **SHA-256**: `4b58c7a42862822b3159db8ed684cf42bf7b7fda6d20ec622b8bd5097f91403f`
- **Audit Ledger**: `dataset/synthetic_certified_224/dataset_v4_1_audit.json` (`SHA-256`: `e5d1a1e2e3b5abd149c805a6a50eb0b346b8121aa74b2d640a24070bb44f92e8`)
- **Total Instances**: **224** periodic synthetic lattices with $48 \le N \le 576$ spins (median $N = 256$), split deterministically into 190 training and 34 validation instances inside `scripts/train_flow4spin_ddp.py`.
- **Zero-Suboptimality Certification**: Every instance was solved competitively in `float64` across multiple independent solvers (trivial FM + R-LBFGS, Bloch single-$q$ spiral + R-LBFGS, 32-start uniform R-LBFGS, multi-color GPU SA-MC + over-relaxation + R-LBFGS, subcell periodic tiling, and analytical Eisenstein $C_6$ skyrmion-crystal seeds) and certified against an exact Gaussian-integer $\mathbb{Z}[i]$ Bareiss lower bound $L_{\mathrm{exact}}$.
  - **224 / 224** instances pass exact $\mathbb{Z}[i]$ Bareiss verification (`all_verified = true`).
  - **224 / 224** labels satisfy $E \le E_{\mathrm{FM}}$ and $E \le E_{1q}$ (`all_le_fm = true`, `all_le_1q = true`).
  - Maximum scale-normalized Riemannian gradient norm across all 224 labels: $\lVert\nabla_{\mathcal{M}} E\rVert_\infty / E_{\mathrm{scale}} \le 5.899 \times 10^{-7}$ (dimensionless).
- **Explicit Holdout Guard**: Exact dimensionless coupling ratios of the zero-shot `fcc-Pd/Fe/Ir(111)` benchmark monolayer (together with two additional literature monolayer parameter sets in `scripts/build_dataset_v4_certified.py`) are excluded from training with minimum $L_\infty$ separation $\ge 0.025$ (`ood_holdout_min_linf = 0.025`), ensuring 100% zero-shot evaluation on all disordered large-scale benchmarks.

### Family Composition

| Family | Count | Lattice Sizes ($N$) | Verified | Mean Gap to $L_{\mathrm{exact}}$ (%) | Max Gap (%) | $\max \lVert\nabla_{\mathcal{M}} E\rVert_\infty$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `chiral2d` | 80 | $12^2$ ($144$), $16^2$ ($256$) | 80 / 80 | 0.346 | 1.424 | $5.16 \times 10^{-7}$ |
| `frust_tri_small` | 60 | $12^2$ ($144$), $18^2$ ($324$) | 60 / 60 | 0.337 | 1.096 | $5.90 \times 10^{-7}$ |
| `frust_tri_24` | 32 | $24^2$ ($576$) | 32 / 32 | 0.321 | 0.705 | $4.34 \times 10^{-8}$ |
| `kagome` | 24 | $4^2 \times 3$ ($48$), $6^2 \times 3$ ($108$) | 24 / 24 | 0.021 | 0.486 | $1.77 \times 10^{-8}$ |
| `chiral3d` | 16 | $6^3$ ($216$), $8^3$ ($512$) | 16 / 16 | 0.356 | 1.080 | $3.75 \times 10^{-9}$ |
| `chiral3d_8c` | 12 | $8^3$ ($512$) | 12 / 12 | 0.132 | 0.507 | $3.74 \times 10^{-8}$ |
| **Total** | **224** | **$48 \le N \le 576$** | **224 / 224** | — | **1.424** | **$5.90 \times 10^{-7}$** |

### Record Schema (`dataset_v4_1_certified_224.pt`)

Top-level dictionary keys: `{"schema": str, "seed": int, "records": list[dict]}`. Each record contains:

- Graph topology & Hamiltonian: `problem_id`, `family`, `n_sites`, `repeat`, `basis_size`, `u`, `v`, `J` (`(E, 3, 3)`), `Kz` (`(N,)`), `easy_axis`, `K_tensor`, `B` (`(N, 3)`), `offset_mev`.
- Certified ground state & dual bound: `best_spins` (`(N, 3)` unit vectors on $(S^2)^N$), `best_energy_mev`, `exact_lower_mev`, `exact_verified`, `traj_states`.

### Quick Loading Example

```python
import torch

ds = torch.load(
    "dataset/synthetic_certified_224/dataset_v4_1_certified_224.pt",
    map_location="cpu",
    weights_only=False,
)
print(f"Schema: {ds['schema']} | Records: {len(ds['records'])}")
rec = ds["records"][0]
print(rec["problem_id"], rec["family"], rec["n_sites"], rec["best_energy_mev"], rec["exact_lower_mev"])
```

## 2. First-Principles DFT+TB2J Crystal Exchange Files (`dataset/dft_tb2j/`)

All 11 first-principles magnetic-force-theorem exchange outputs (`*.out`) are stored verbatim and loaded via `flow4spin.load_tb2j_tensor(..., complete_unmerged_anisotropy=True)`:

| File (`dataset/dft_tb2j/`) | Size (bytes) | SHA-256 (prefix) | TB2J Anisotropy Handling |
| :--- | :---: | :---: | :--- |
| `BiFeO3_SOC_exchange.out` | 21,370 | `e4bca6ae2a4e705d` | Merged 3-axis SOC (`merged_3axis_exact`) |
| `CrI3_VASP_SOC_exchange.out` | 62,752 | `41380ff2290a8ce1` | Merged 3-axis SOC (`merged_3axis_exact`) |
| `CrSBr_exchange.out` | 865,340 | `381770d58db79fa7` | Merged traceless 3D SOC (`merged_traceless_exact`) |
| `CuO_exchange.out` | 1,550,548 | `1988f5136cb14cda` | Isotropic exchange (`isotropic_only`) |
| `FeO_QE_exchange.out` | 231,114 | `03770d838e3e29f7` | Isotropic exchange (`isotropic_only`) |
| `FePS3_exchange.out` | 824,871 | `384cc4150fc74cef` | Unmerged single-axis `z` (`unbiased_transverse_completion_axis_z`) |
| `FeP_exchange.out` | 1,104,243 | `a8f4adec5f612e3b` | Unmerged single-axis `x` (`unbiased_transverse_completion_axis_x`) |
| `Fe_SOC_exchange.out` | 427,474 | `7c043f7ae7469875` | Unmerged single-axis `z` (`unbiased_transverse_completion_axis_z`) |
| `Mn5Si3_exchange.out` | 13,075,618 | `c20b918a68861a65` | Merged traceless 3D SOC (`merged_traceless_exact`) |
| `SrMnO3_VASP_exchange.out` | 61,327 | `026401b0af3c4396` | Isotropic exchange (`isotropic_only`) |
| `hcpCo_exchange.out` | 231,214 | `9da3dc53135f3657` | Unmerged single-axis `z` (`unbiased_transverse_completion_axis_z`) |

## 3. Reference Inputs (`dataset/reference_inputs/`)

- `MnPS3_detailed_Jij.json` (`25,141` bytes, `SHA-256`: `3d354b5fb7763c4830bb06fb2776e5bde7aa2ca1b6ccfcea4ecf5b4c5d4ef56d`): Pre-existing 2D honeycomb reference interaction graph used for crystal-to-graph downfolding visuals.

> **Note on directory layout**: Byte-identical copies of `dft_tb2j/*.out` and `MnPS3_detailed_Jij.json` are also retained at `data/tb2j_examples/` and `data/inputs/` for backward compatibility with benchmark runners, figure scripts, and automated tests.
