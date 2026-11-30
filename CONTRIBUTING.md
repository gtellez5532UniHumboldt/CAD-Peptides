# Contributing to CAD-Peptides

Thank you for your interest in contributing to **CAD-Peptides**!

## Development Guidelines

1. **Architecture Separation:** Keep all bioinformatics, cheminformatics, ML, and reporting logic inside pure-Python modules under `src/`, decoupled from Streamlit UI code in `app.py`.
2. **Cross-Platform Compatibility:** Use `pathlib.Path` for all file operations and avoid OS-specific shell commands inside Python modules.
3. **Graceful Degradation:** Wrap optional ML, CLI, or network integrations in clear `try/except` fallbacks and always label heuristic/idealized fallbacks honestly.
4. **License Compliance:** All new dependencies must be compatible with **Apache-2.0** (avoid introducing GPL/AGPL-licensed required packages). Cite any newly integrated scientific equations, models, or databases in [`CITATIONS.md`](CITATIONS.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
5. **Testing:** Every new feature or bug fix must include isolated `pytest` tests using `tmp_path` and mocked HTTP calls (never mutating `data/`). Run the full suite before opening a pull request:
   ```bash
   python -m pytest -v tests/
   ```

## Contribution Licensing

By submitting a pull request or patch to this repository, you agree that your contribution will be licensed under the **Apache License, Version 2.0** in accordance with Section 5 of [`LICENSE`](LICENSE).
