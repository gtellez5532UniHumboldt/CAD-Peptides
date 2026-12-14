# CAD-Peptides

**Characterize, Analyze, Design & Predict Peptides — Modular Rational Design Platform for Amphipathic Alpha-Helical Antimicrobial (AMP) and Anticancer (ACP) Peptides**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](requirements.txt)

Developed by **Germán Alberto Téllez Ramirez** ([ORCID](https://orcid.org/0000-0002-3057-9290)) at **Corporación Universitaria Empresarial Alexander Von Humboldt**.

---

## Overview

**CAD-Peptides** (*Characterize, Analyze, Design & Predict Peptides*) is a decoupled modular Python (`src/` subpackages + backward-compatible facades) + typed multipage `Streamlit`/`Plotly` (`app.py`, `ui/session_schema.py`, `ui/sections/`) bioinformatics workbench designed to run full **Design–Build–Test–Learn (DBTL)** cycles—including autonomous single-seed **Autopilot DBTL** campaigns—for cationic amphipathic $\alpha$-helical peptides ($100^\circ/\text{residue}$, $3.6\text{ aa/turn}$), with integrated support for terminal caps, non-natural amino acids (NNAAs), D-enantiomers, BILN/HELM/SMILES inputs, uncertainty-quantified ML predictions, 3D structural validation, and multi-target wet-lab feedback.

### Modular Architecture

| Module | Source Package | Core Capabilities |
| :--- | :--- | :--- |
| **Panel 0 — Ingest & Chemistry** | `src/ingest_panel0.py` | Multi-format ingestion (`FASTA`, `MOD_INLINE` like `Ac-...[Orn]...[dK]-NH2`, `BILN`, `HELM`, `SMILES`), RDKit atomic descriptors, membrane-matching sliding-window truncation (`20–23 aa` pore / `12–18 aa` carpet), and seed library diversification ($\le 5$ mutations). |
| **Module 1 — Biophysics & Developability** | `src/descriptors/` (`src/descriptors_mod1.py`), `src/developability.py` | 48 physicochemical descriptors, exact Henderson–Hasselbalch charge at physiological blood (**pH 7.4**), neutral (**pH 7.0**), and acidic tumor (**pH 6.4**) with $\Delta Z_{\text{tumor-blood}}$, Eisenberg hydrophobic moment ($\mu_H$, $\phi_{\text{polar}}$, $\phi_{\text{apolar}}$), interactive helical wheels, 3D response surfaces, clustering, and deterministic preclinical developability (proteolysis protection, AGGRESCAN aggregation, solubility, SPPS difficulty). |
| **Module 2 — Calibrated PLM + Conformal Prediction** | `src/embeddings_plm.py`, `src/ml_predictors_mod2.py`, `src/functional/` (`src/functional_mod2.py`) | Hybrid **ESM-2** (`facebook/esm2_t6_8M_UR50D`, 320d) + chiral count **RDKit Morgan/ECFP6** (`radius=3`, 128d) + biophysical features; $\le 40\%$ sequence-identity cluster-aware splits; finite-sample **Split Conformal Prediction (90% CI)**; cosine $k$-NN **Applicability Domain (AD)** (`In-Domain` / `Borderline` / `Out-of-Domain`); Cavaco proteolytic half-life ($t_{1/2}$); Derringer–Suich desirability; optional external CLI batch adapters. |
| **Module 3 — Vault, Topology & Global MSA (RasMol)** | `src/database_mod3.py` (`src/vault/`), `src/msa/` (`src/msa_alignment.py`) | Local **DuckDB** analytical vault (`PeptideVaultDB`), asynchronous DBAASP v3 / DRAMP sync + local `data/dbs_raw/` ingestion, leak-free `k-NN` + Needleman–Wunsch global identity / Levenshtein distance, frozen DB-fit **UMAP + Gaussian KDE bounded to the Convex Hull (AD)**, and **Clustal-style Global Multiple Sequence Alignment (`BLOSUM62` + `UPGMA` Gotoh + optional local `clustalo` CLI)** with canonical **RasMol** color viewer (Full & Differential modes), Percent Identity Matrix (`PIM`), Shannon conservation, and `.aln`/`.fasta`/`.html`/`.csv` exports. |
| **Panel 4 — Directed Mutagenesis & Vanguard MOEA** | `src/mutator/` (`src/mutator_panel4.py`) | Strict $\le 5$ mutation budget and zero default position locks. **Motor A:** stratified physicochemical, diastereomeric D-aa scanning, and real **ESM-2 zero-shot MLM (LLR)** evolutionary mutator. **Motor B v2:** vectorized batch **`pymoo` (`SMS-EMOA` / `NSGA-II` / `NSGA-III`)** with **ESM-2 LLR softmax mutation**, helical-face epistatic crossover, optional SPPS chemical alphabet (`D-aa` / `NNAAs`), 3-Obj / 4-Obj (Potency vs. Safety) / Free-Pareto modes, **Hypervolume** convergence + early stopping, **Pareto Knee Points**, **MAP-Elites** quality-diversity archive, and AD-guarded conservative LCB/UCB optimization; cyclic `Gen_N+1` reinjection. |
| **Panel 5 — Top-K 3D Validation & Wet-Lab Active Learning** | `src/structure/` (`src/structure_3d.py`), `src/al/` (`src/active_learning.py`) | On-demand 3D folding via local GPU/CPU **ESMFold v1** (`safetensors`), remote ESMFold API, uploaded **PEP-FOLD4 / AlphaFold3** `.pdb`, or honest idealized offline helix fallback; exact **3D-HM**, $R_g$, $d_{\text{EE}}$, geometric $\alpha$-helix %, `pLDDT`, `py3Dmol` + offline Plotly 3D viewer. Multi-target wet-lab CSV ingestion (**multi-strain MIC**, **IC50 tumor**, **CC50 healthy/PBMCs**, **HC50 hRBC**) with GM-MIC consolidation, MaxMin diverse Active Learning batch selection, and **Optuna NSGA-II** Bayesian target suggestion. |
| **Panel 6 — Autopilot DBTL & Wet-Lab Family Calibration** | `src/autopilot/` (`src/autopilot_agent.py`), `src/calibration/` (`src/wetlab_calibration.py`), `scripts/run_campaign.py` | Autonomous bottleneck-driven DBTL campaigns from a single seed (`SEED_CONTROL` + `EXPLOIT_TOP` + `EXPLORE_UNCERTAIN` synthesis batches), headless CLI runner, wet-lab feedback ingestion, and zero-pickle JSON family calibration with schema-versioned DuckDB persistence (`src/storage/`). |
| **Global Reporting, UI & Session Management** | `ui/session_schema.py`, `ui/sections/`, `src/report_exporter.py`, `src/session_manager.py` | Typed `AppSessionState`, modular `ui/sections/` multipage views, project-named v2.0 atomic JSON sessions, pool deletion/subset branching, and one-click export of an executive **PDF report** + compressed **ZIP bundle** containing CSV tables, 240-DPI PNGs, `.pdb` 3D models, session snapshot, and **100% offline interactive HTML copies of every panel** (`paneles_html/index.html` with local `plotly.min.js`). |

---

## Installation (Python 3.11 Recommended)

### 1. Core Environment (Windows PowerShell / Linux / macOS)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Alternatively, use Conda with `conda env create -f environment.yml`.)*

### 2. Optional ML, PLM (`ESM-2`), Conformal Prediction, Optuna & 3D Stack

For NVIDIA GPUs (CUDA 12.4, compatible with Pascal `sm_61`, Ampere, and Ada):
```powershell
.\.venv\Scripts\python.exe -m pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```
For CPU-only machines:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

### 3. Optional Local Offline 3D Folding (`facebook/esmfold_v1`)

Model weights (~8.4 GB) are **not** stored in this repository. To run `ESMFold v1` locally on GPU/CPU without relying on external APIs (subject to Meta AI's **`CC-BY-NC-4.0`** non-commercial license):
```powershell
.\.venv\Scripts\python.exe scripts/prepare_esmfold_safetensors.py
```

---

## Running the Application and Test Suite

Launch the interactive multipanel UI:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Run the isolated automated test suite (all tests use `tmp_path` and never modify production `data/`):
```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/
```

### Code Quality & Static Analysis

Install developer quality tools (`ruff`, `mypy`, `pytest-cov`):
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Run the CI-equivalent verification gates:
```powershell
.\.venv\Scripts\python.exe -m compileall -q app.py src ui scripts tests
.\.venv\Scripts\ruff.exe check app.py src ui scripts tests
.\.venv\Scripts\python.exe -m mypy src ui app.py scripts
.\.venv\Scripts\python.exe -m pytest -q tests/ --cov=src --cov-report=term-missing -k "not test_safe_device_detection_and_real_esm2_embeddings_with_duckdb_cache and not test_real_esm2_zero_shot_masked_llr_conservation"
```

---

## Documentation

- Full user manual, equations, and workflow reference (Spanish): [`docs/manual_usuario_y_calculos.md`](docs/manual_usuario_y_calculos.md)
- Per-module 8-section technical & scientific reference reports (Spanish): [`ref/README.md`](ref/README.md)
- Conformance validation matrix, bias taxonomy & scientific audit (`P0–P2`): [`ref/AUDIT_VALIDACION_Y_SESGOS.md`](ref/AUDIT_VALIDACION_Y_SESGOS.md)
- Ready-to-use Wet-Lab Excel template & example (`.xlsx`, 3 sheets): [`docs/plantilla_ejemplo_wetlab.xlsx`](docs/plantilla_ejemplo_wetlab.xlsx)
- Reference database setup & upstream links: [`data/dbs_raw/README.md`](data/dbs_raw/README.md)
- Academic citations & BibTeX: [`CITATIONS.md`](CITATIONS.md)
- Third-party software, model, and database licenses: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)

---

## License & Citation

- **Source Code License:** Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
- **Important Non-Commercial Notice for Optional Weights & Databases:** Optional pretrained weights for `facebook/esmfold_v1` (Meta AI) are governed by **`CC-BY-NC-4.0`**, and external peptide databases (`APD3`, `CancerPPD 2.0`, `DBAASP`) remain subject to their respective academic terms of use. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **How to Cite:** Use GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)) and cite the underlying methods in [`CITATIONS.md`](CITATIONS.md).
