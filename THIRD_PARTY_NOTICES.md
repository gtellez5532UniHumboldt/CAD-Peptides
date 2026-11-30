# Third-Party Software, Model, and Database Notices

**CAD-Peptides** is distributed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). It relies on third-party open-source packages, optional pretrained models, and public scientific databases whose copyrights, licenses, and terms of use remain with their respective owners.

---

## 1. Python Software Dependencies (All Permissive Open-Source Licenses)

All core and optional Python packages required by `requirements.txt` and `requirements-ml.txt` use permissive licenses compatible with `Apache-2.0`:

| Package | License | Upstream Project |
| :--- | :--- | :--- |
| `streamlit` | Apache-2.0 | Snowflake / Streamlit Inc. |
| `plotly` & bundled `plotly.min.js` | MIT | Plotly Technologies Inc. |
| `numpy` | BSD-3-Clause | NumPy Developers |
| `pandas` | BSD-3-Clause | Pandas Development Team |
| `scipy` | BSD-3-Clause | SciPy Developers |
| `scikit-learn` | BSD-3-Clause | scikit-learn Developers |
| `pydantic` | MIT | Pydantic Services Inc. |
| `biopython` | Biopython License (BSD-like) | Open Bioinformatics Foundation |
| `rdkit` | BSD-3-Clause | RDKit Open-Source Cheminformatics |
| `duckdb` | MIT | DuckDB Foundation |
| `httpx` | BSD-3-Clause | Encode OSS Ltd. |
| `minisom` | MIT | Giuseppe Vettigli |
| `umap-learn` | BSD-3-Clause | Leland McInnes |
| `pymoo` | Apache-2.0 | Julian Blank & Kalyanmoy Deb |
| `matplotlib` | PSF / Matplotlib License | Matplotlib Development Team |
| `reportlab` | BSD | ReportLab Inc. |
| `torch` (PyTorch) | BSD-3-Clause | PyTorch / Linux Foundation |
| `transformers` | Apache-2.0 | Hugging Face Inc. |
| `safetensors` | Apache-2.0 | Hugging Face Inc. |
| `lightgbm` | MIT | Microsoft Corporation |
| `mapie` | BSD-3-Clause | Scikit-learn-contrib / Quantmetry |
| `optuna` | MIT | Preferred Networks Inc. |
| `py3Dmol` | MIT | Nicholas Rego & David Koes (3Dmol.js) |

> **Offline Report Bundle Notice:** When generating a `.zip` report with offline HTML panels (`src/report_exporter.py`), the archive includes a local copy of `plotly.min.js` sourced from the installed `plotly` package under the **MIT License** (preserving its upstream copyright banner).

---

## 2. Optional Pretrained Models (Not Redistributed in This Repository)

No pretrained neural network weights are stored in or redistributed by this repository. Users download weights directly from HuggingFace Hub under the upstream provider's terms:

| Model | Provider | Code License | Weights License | Commercial Use Note |
| :--- | :--- | :--- | :--- | :--- |
| `facebook/esm2_t6_8M_UR50D` | Meta Platforms, Inc. (FAIR) | MIT | MIT | Permitted under MIT |
| `facebook/esmfold_v1` | Meta Platforms, Inc. (FAIR) | MIT | **CC-BY-NC-4.0** | **Non-commercial research/academic use only** |

If you deploy CAD-Peptides in a commercial setting, disable local/remote `ESMFold v1` (`backend="upload_pdb"` or `"idealized"`) and verify compliance with Meta AI's model licenses.

---

## 3. External Peptide Databases

CAD-Peptides provides connectors and local file ingestion (`data/dbs_raw/`) for public peptide repositories. Full third-party database dumps are **not** redistributed here:

- **DBAASP v3** (`https://dbaasp.org/`): Public REST API for academic/research use; cite Pirtskhalava et al. (2021).
- **DRAMP** (`http://dramp.cpu-bioinfor.org/`): Open peptide data repository; cite Shi et al. (2022).
- **APD3** (`https://aps.unmc.edu/`): Academic/non-commercial database terms; download manually from upstream and cite Wang et al. (2016).
- **CancerPPD 2.0** (`https://webs.iiitd.edu.in/raghava/cancerppd2/`): Academic/non-commercial database terms; download manually from upstream and cite Tyagi et al. (2015).

---

## 4. Optional External Predictor CLI Adapters (Trademark & Attribution Notice)

Module 2 (`src/functional_mod2.py`) includes optional local CLI wrappers for independently developed academic tools (e.g., `AntiCP 2.0`, `ToxinPred 3.0`, `HemoPI 2.0`, `PyAMPA`, `Macrel`, `xDeep-AcPEP`, `MLACP 2.0`, `amPEPpy`, `CAMPr4`, `PEP-FOLD4`).

- **CAD-Peptides does NOT bundle, copy, or redistribute source code or trained weights from any of those external tools.**
- All product names and trademarks belong to their respective academic groups and institutions.
- When an external CLI tool is not installed by the user, the UI explicitly labels the prediction backend as local calibrated PLM+Conformal or local QSAR baseline (`get_connectors_status()`).
