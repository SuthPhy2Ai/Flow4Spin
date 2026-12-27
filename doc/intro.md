# Flow4Spin Interactive Tutorials

Welcome to the **Flow4Spin v4.0.0** Jupyter Book tutorial suite for *Primal–Dual $\mathrm{SO}(3)$-Equivariant Riemannian Flow Matching and Exact Periodic Certification for Noncollinear and Frustrated Magnets*.

These four hands-on notebooks walk step-by-step through the complete scientific workflow using the curated `dataset/` directory, the frozen pretrained checkpoint (`checkpoints/flow4spin_v4_seed42.pt`), and the read-only provenance store (`data/figure_data/`).

## Tutorial Roadmap

| Chapter | Notebook | What You Will Run |
| :---: | :--- | :--- |
| **1** | [`01_dataset_inspection.ipynb`](01_dataset_inspection.ipynb) | Load `dataset/synthetic_certified_224/dataset_v4_1_certified_224.pt` and its $\mathbb{Z}[i]$ audit ledger, inspect all 6 training families and OOD holdout guards, and parse first-principles DFT+TB2J interactions (`dataset/dft_tb2j/CuO_exchange.out`). |
| **2** | [`02_training_workflow.ipynb`](02_training_workflow.ipynb) | Train a compact `SpinFlowNet` directly on a subset of `dataset/synthetic_certified_224/dataset_v4_1_certified_224.pt` through **Stage-A Riemannian Conditional Flow Matching** and **Stage-B differentiable geodesic energy rollout**, plot real loss curves, and launch full DDP training via `scripts/train_flow4spin_ddp.py`. |
| **3** | [`03_inference_and_certification.ipynb`](03_inference_and_certification.ipynb) | Load frozen `checkpoints/flow4spin_v4_seed42.pt` for zero-shot inference on (a) a 10%-vacancy frustrated `fcc-Pd/Fe/Ir(111)` monolayer vs. R-LBFGS, (b) localized three-tip magnetic tweezers writing exact $Q=-3$ skyrmions, and (c) exact Gaussian-integer $\mathbb{Z}[i]$ Bareiss certification on `dataset/dft_tb2j/CrSBr_exchange.out`. |
| **4** | [`04_figure_reproduction.ipynb`](04_figure_reproduction.ipynb) | Verify cryptographic provenance hashes via `VerifiedDataStore`, reproduce key manuscript figure panels directly from read-only locked `data/figure_data/`, and generate all 13 publication figures via `scripts/figures/generate_all_figures.py`. |

## Building This Book Locally

From the repository root:

```bash
pip install -e ".[docs]"
jupyter-book build doc/
```

The built static HTML site is written to `doc/_build/html/index.html`. To re-execute all notebooks during build, set `execute_notebooks: "auto"` in `doc/_config.yml` or pass `--execute` to `jupyter-book build`.
