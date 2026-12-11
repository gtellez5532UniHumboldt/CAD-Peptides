"""
Tests de regresión para higiene de código, cota de lazos cerrados y utilidades deduplicadas.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.constants import AA_TO_IDX, CLEAN_AA_SET, STANDARD_AAS
from src.database_mod3 import PeptideVaultDB
from src.descriptors_mod1 import STANDARD_AAS as MOD1_STANDARD_AAS
from src.ingest_panel0 import get_reference_control_records, load_monomer_dictionary
from src.mutator_panel4 import (
    ALL_CANONICAL_AAS,
    compute_positional_conservation_guide,
    run_infill_mutator_nsga2,
)
from src.predictor_runners._common import read_fasta


def test_shared_canonical_constants_are_consistent() -> None:
    assert len(STANDARD_AAS) == 20
    assert CLEAN_AA_SET == frozenset(STANDARD_AAS)
    assert len(AA_TO_IDX) == 20
    assert MOD1_STANDARD_AAS == STANDARD_AAS
    assert ALL_CANONICAL_AAS == STANDARD_AAS


def test_native_infill_mutator_terminates_cleanly_with_single_editable_pos_and_zero_max_mut() -> None:
    monomer_dict = load_monomer_dictionary()
    c1 = {r.name: r for r in get_reference_control_records(monomer_dict)}["C1"]
    locked = list(range(2, c1.descriptors.length + 1))

    res = run_infill_mutator_nsga2(
        seed_record=c1,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=8.0,
        target_y=0.75,
        max_mutations=0,
        locked_positions=locked,
        pop_size=12,
        n_generations=3,
        use_pymoo=False,
        use_esm2_llr=False,
        monomer_dict=monomer_dict,
    )
    assert isinstance(res, dict)
    assert res["n_unique_evaluated"] >= 1
    assert all(1 <= c.hamming_distance <= 1 for c in res["all_candidates"])


def test_positional_conservation_guide_skips_empty_merci_motifs() -> None:
    monomer_dict = load_monomer_dictionary()
    c1 = {r.name: r for r in get_reference_control_records(monomer_dict)}["C1"]
    orig_motifs = list(c1.functional.merci_acp_motifs or [])
    try:
        c1.functional.merci_acp_motifs = ["", "GFLK"]
        df_guide = compute_positional_conservation_guide(c1, use_esm2=False)
        assert len(df_guide) == c1.descriptors.length
    finally:
        c1.functional.merci_acp_motifs = orig_motifs


def test_vault_get_existing_sequences_alias(tmp_path: Path) -> None:
    vault = PeptideVaultDB(db_path=tmp_path / "vault_test.duckdb")
    vault.initialize_schema()
    assert vault.get_existing_sequences() == vault.get_Existing_sequences()


def test_predictor_runners_common_read_fasta_and_standalone_imports(tmp_path: Path) -> None:
    fa = tmp_path / "sample.fasta"
    fa.write_text(">pep1 desc\nGFLKAI\nKHVGK\n\n>pep2\nKWKLFKKIEK\n", encoding="utf-8")
    parsed = read_fasta(fa)
    assert parsed == [("pep1", "GFLKAIKHVGK"), ("pep2", "KWKLFKKIEK")]

    # Verificar que los runners standalone resuelven `from _common import read_fasta` con sys.path[0]=src/predictor_runners
    for script in ("run_toxinpred3.py", "run_hemopi2.py", "run_pyampa.py"):
        proc = subprocess.run(
            [sys.executable, f"src/predictor_runners/{script}", "--help"],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script} failed --help: {proc.stderr}"


def test_update_selected_peptide_ids_dedup_and_no_noop_rerun() -> None:
    from types import SimpleNamespace

    from ui.state import update_selected_peptide_ids

    reruns: list[bool] = []
    fake_st = SimpleNamespace(session_state={}, rerun=lambda: reruns.append(True))

    changed1 = update_selected_peptide_ids(["id_1", "id_1", "id_2"], source_tracker_key="_prev_t", st_mod=fake_st)
    assert changed1 is True
    assert fake_st.session_state["selected_peptide_ids"] == ["id_1", "id_2"]
    assert len(reruns) == 1

    # Repetir misma selección no debe disparar st.rerun()
    changed2 = update_selected_peptide_ids(["id_1", "id_2"], source_tracker_key="_prev_t", st_mod=fake_st)
    assert changed2 is False
    assert len(reruns) == 1


def test_mtl_model_loaded_and_unload_cycle() -> None:
    from src.acp_mtl_predictor import _MTL_SINGLETON, is_mtl_model_loaded, unload_mtl_model

    unload_mtl_model()
    assert is_mtl_model_loaded() is False
    _MTL_SINGLETON["dummy"] = object()
    assert is_mtl_model_loaded() is True
    unload_mtl_model()
    assert is_mtl_model_loaded() is False
