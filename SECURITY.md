# Security & Research Data Privacy Policy

## Reporting Security Vulnerabilities

If you discover a security vulnerability in CAD-Peptides (such as unsafe file parsing, command injection in optional CLI wrappers, or dependency vulnerabilities), please report it responsibly via a private GitHub Security Advisory or by contacting the maintainer directly rather than opening a public issue.

## Research Data & Unpublished Sequences Privacy

CAD-Peptides is designed to run **locally** on your workstation:
- Local analytical vaults (`data/peptide_vault.duckdb`), wet-lab assay logs (`data/wetlab_assays.duckdb`), saved sessions (`data/sessions/`), and cached model outputs (`data/cache/`, `data/models/`) are excluded from version control via `.gitignore`.
- **Unpublished / Patent-Pending Sequences:** Avoid enabling remote third-party folding APIs (`ESMFold API`) when analyzing confidential sequences; use **local offline ESMFold** (`facebook/esmfold_v1` in `safetensors`), local **ESM-2**, or local PDB uploads instead.
- Never commit API tokens, institutional credentials, or unpublished wet-lab assay datasets to public repositories.
