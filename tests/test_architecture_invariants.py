"""Pruebas de invariantes arquitectónicos: límites de LOC, cero ciclos e higiene de deserialización."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Dict, List, Set, Tuple

from ui.session_schema import STATE_DEFAULT_FACTORIES, AppSessionState

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".venv", ".predictors", "__pycache__", ".git", "data", "odd"}


def _iter_py_files(base: Path) -> List[Path]:
    out: List[Path] = []
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fname in files:
            if fname.endswith(".py"):
                out.append(Path(root) / fname)
    return sorted(out)


def test_src_modules_stay_under_1000_loc() -> None:
    oversized: List[Tuple[str, int]] = []
    for path in _iter_py_files(PROJECT_ROOT / "src"):
        n_lines = len(path.read_text(encoding="utf-8").splitlines())
        if n_lines > 1000:
            oversized.append((str(path.relative_to(PROJECT_ROOT)), n_lines))
    assert not oversized, f"Módulos src/ > 1000 LOC detectados: {oversized}"


def test_ui_modules_and_pages_stay_compact() -> None:
    oversized_ui: List[Tuple[str, int]] = []
    oversized_pages: List[Tuple[str, int]] = []
    for path in _iter_py_files(PROJECT_ROOT / "ui"):
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        n_lines = len(path.read_text(encoding="utf-8").splitlines())
        if n_lines > 460:
            oversized_ui.append((rel, n_lines))
        if rel.startswith("ui/pages/") and n_lines > 100:
            oversized_pages.append((rel, n_lines))
    assert not oversized_ui, f"Módulos ui/ > 460 LOC detectados: {oversized_ui}"
    assert not oversized_pages, f"Páginas ui/pages/ > 100 LOC detectadas: {oversized_pages}"


def _collect_module_paths() -> List[Tuple[str, Path]]:
    mods: List[Tuple[str, Path]] = []
    for base_name in ("src", "ui"):
        for path in _iter_py_files(PROJECT_ROOT / base_name):
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            mod = rel[:-3].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[: -len(".__init__")]
            mods.append((mod, path))
    return mods


def _extract_top_level_imports(path: Path, known_mods: Set[str]) -> Set[str]:
    edges: Set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            edges.update(alias.name for alias in node.names if alias.name in known_mods)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module in known_mods:
                edges.add(node.module)
            for alias in node.names:
                cand = f"{node.module}.{alias.name}"
                if cand in known_mods:
                    edges.add(cand)
    return edges


def test_zero_top_level_import_cycles_across_src_and_ui() -> None:
    mods = _collect_module_paths()
    known_mods = {m for m, _ in mods}
    graph: Dict[str, Set[str]] = {mod: _extract_top_level_imports(path, known_mods) for mod, path in mods}

    vis: Dict[str, int] = {}
    stack: Set[str] = set()
    cycles: List[Tuple[str, str]] = []

    def _dfs(u: str) -> None:
        vis[u] = 1
        stack.add(u)
        for v in sorted(graph[u]):
            if v in stack:
                cycles.append((u, v))
            elif v not in vis:
                _dfs(v)
        stack.remove(u)

    for m in sorted(graph):
        if m not in vis:
            _dfs(m)
    assert not cycles, f"Ciclos de importación top-level detectados: {cycles}"


def test_no_unsafe_deserialization_in_core_src() -> None:
    violations: List[str] = []
    for path in _iter_py_files(PROJECT_ROOT / "src"):
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if "pickle.load" in text and not rel.startswith("src/predictor_runners/"):
            violations.append(f"pickle.load prohibido en {rel}")
        if "joblib.load" in text and rel != "src/storage/artifacts.py":
            violations.append(f"joblib.load sin envoltorio SHA-256 en {rel}")
    assert not violations, f"Violaciones de deserialización segura: {violations}"


def test_session_schema_covers_core_domain_keys() -> None:
    required_default_keys = {
        "project_name",
        "vault_version",
        "infill_target_point",
        "infill_target_version",
        "selected_peptide_ids",
        "active_generations",
        "conformal_plm_suite",
        "mod3_topology_cache",
        "mod3_last_knn_hits",
        "p4_motor_a_results",
        "p4_motor_b_results",
        "p5_structure_3d_reports",
        "p5_al_candidates",
        "p5_bo_result",
        "p6_last_autopilot_result",
    }
    assert required_default_keys.issubset(set(STATE_DEFAULT_FACTORIES.keys()))

    required_properties = {
        "peptide_pool",
        "filtered_pool",
        "selected_peptide_ids",
        "filter_config",
        "monomer_dict",
        "vault_db",
        "vault_version",
        "infill_target_point",
        "infill_target_version",
        "mod3_topology_cache",
        "p5_structure_3d_reports",
    }
    for prop_name in required_properties:
        assert isinstance(getattr(AppSessionState, prop_name, None), property), (
            f"Falta propiedad tipada en AppSessionState: {prop_name}"
        )
