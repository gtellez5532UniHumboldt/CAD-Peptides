"""
Pruebas TDD para Ola 3 (P2: H-13, H-14) y Ola 4 (P3: H-17).
"""

from __future__ import annotations

import hashlib

import pytest

from src.descriptors_mod1 import enrich_peptide_record, plot_chemical_space_2d
from src.functional_mod2 import plot_viability_quadrants
from src.ingest_panel0 import (
    load_monomer_dictionary,
    parse_batch_input,
    parse_modified_sequence_string,
)
from src.models import FilterConfig, MutantCandidate, PeptideRecord
from src.mutator_panel4 import reinject_mutants_into_pool


def _make_rec(idx: int, raw_seq: str = "GFLKAIKHVGKAVGKAALKAVKK", fmt: str = "AUTO") -> PeptideRecord:
    mon_dict = load_monomer_dictionary()
    can_seq, chem_info = parse_modified_sequence_string(raw_seq, input_format=fmt, monomer_dict=mon_dict)
    rec = PeptideRecord(
        id=f"rec_{idx}",
        name=f"Pep_{idx}",
        raw_sequence=raw_seq,
        canonical_sequence=can_seq,
        chem_info=chem_info,
    )
    enrich_peptide_record(rec, monomer_dict=mon_dict, filter_cfg=FilterConfig())
    return rec


def test_h13_plots_suppress_text_overload_when_pool_exceeds_15() -> None:
    recs = [_make_rec(i) for i in range(20)]
    sel = [recs[0].id, recs[5].id]

    fig_2d = plot_chemical_space_2d(recs, selected_ids=sel)
    texts_2d = [t for t in (fig_2d.data[0].text or []) if str(t).strip()]
    assert len(texts_2d) <= 2

    fig_quad = plot_viability_quadrants(recs, filter_cfg=FilterConfig(), selected_ids=sel)
    texts_quad = [t for t in (fig_quad.data[0].text or []) if str(t).strip()]
    assert len(texts_quad) <= 2

    # Sin selección, también debe limitar a Top-5 para evitar superposición
    fig_2d_nosel = plot_chemical_space_2d(recs, selected_ids=[])
    texts_2d_nosel = [t for t in (fig_2d_nosel.data[0].text or []) if str(t).strip()]
    assert len(texts_2d_nosel) <= 5


def test_h14_deterministic_smiles_signature_and_nnaa_index_and_parse_errors() -> None:
    mon_dict = load_monomer_dictionary()
    smiles = "CC(=O)NCC(=O)O"
    _can, chem = parse_modified_sequence_string(smiles, input_format="SMILES", monomer_dict=mon_dict)
    expected_sig = f"SMILES:{hashlib.sha256(smiles.encode('utf-8')).hexdigest()[:12]}"
    assert chem.modification_signature == expected_sig

    # Token desconocido [BADTOK] descartado no debe desplazar índice 1-based de [Orn]
    can_nnaa, chem_nnaa = parse_modified_sequence_string("G[BADTOK]K[Orn]L", monomer_dict=mon_dict)
    assert can_nnaa == "GKKL"
    assert chem_nnaa.non_natural_positions == {3: "Orn"}

    # Errores de parseo reportados explícitamente en errors_out
    errs: list[str] = []
    recs = parse_batch_input("INVALID_SMILES(((", input_format="SMILES", monomer_dict=mon_dict, errors_out=errs)
    assert recs == []
    assert len(errs) == 1


def test_h14_reinject_mutants_deduplicates_by_canonical_and_mod_signature() -> None:
    pool = [_make_rec(0, "Ac-GFLK[Orn]IK-NH2", fmt="MOD_INLINE")]
    equiv = _make_rec(1, "ac-G-F-L-K-Orn-I-K-nh2", fmt="BILN")
    cand = MutantCandidate(
        record=equiv,
        parent_id=pool[0].id,
        parent_name=pool[0].name,
        parent_sequence=pool[0].canonical_sequence,
        mutations=[],
        mutated_positions=[],
        hamming_distance=0,
    )
    added = reinject_mutants_into_pool(pool, [cand])
    assert added == 0
    assert len(pool) == 1


def test_h17_sync_plotly_selection_uses_customdata_id_and_supports_deselect(monkeypatch) -> None:
    """H-17: sync_plotly_selection prioriza customdata ID sobre point_index y soporta deselección."""
    from types import SimpleNamespace
    import ui.components as components

    rerun_calls: list[bool] = []
    fake_st = SimpleNamespace(
        session_state={},
        rerun=lambda: rerun_calls.append(True),
    )
    monkeypatch.setattr(components, "st", fake_st)

    # point_index=0 apunta a "id_A", pero customdata trae "id_B" (p. ej. multi-traza)
    components.sync_plotly_selection(
        event_state={"selection": {"points": [{"point_index": 0, "customdata": ["Péptido B", "id_B"]}]}},
        id_list=["id_A", "id_B"],
        widget_key="test_chart",
    )
    assert fake_st.session_state["selected_peptide_ids"] == ["id_B"]
    assert len(rerun_calls) == 1

    # Al limpiar la selección en el mismo gráfico, limpia selected_peptide_ids y recarga
    components.sync_plotly_selection(
        event_state={"selection": {"points": []}},
        id_list=["id_A", "id_B"],
        widget_key="test_chart",
    )
    assert fake_st.session_state["selected_peptide_ids"] == []
    assert len(rerun_calls) == 2
