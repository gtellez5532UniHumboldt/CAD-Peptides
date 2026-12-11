"""
Unit and integration tests for Global Multiple Sequence Alignment (Clustal-style)
and canonical RasMol visualization (src/msa_alignment.py + ZIP exporter).
"""

from __future__ import annotations

import io
import zipfile

import numpy as np

from src.ingest_panel0 import get_reference_control_records, load_monomer_dictionary
from src.models import FilterConfig
from src.msa_alignment import (
    RASMOL_AA_COLORS,
    MSASequenceInput,
    compute_clustal_conservation,
    plot_msa_conservation_profile,
    plot_msa_identity_matrix,
    render_rasmol_alignment_html,
    run_global_msa,
)
from src.report_exporter import build_global_report_bundle


def test_progressive_blosum62_msa_preserves_residues_and_aligns_variable_lengths():
    """Variable-length peptides (22, 23, 27 aa + DB hits) align to uniform length with lossless degapping."""
    m = load_monomer_dictionary()
    ctrls = get_reference_control_records(m)
    entries = [
        MSASequenceInput(
            id=r.id,
            name=r.name,
            sequence=r.canonical_sequence,
            group_label=f"Gen_{r.generation}",
            origin_type="pool",
            non_natural_positions={5: "Orn"} if r.name == "C1" else {},
        )
        for r in ctrls
    ] + [
        MSASequenceInput(
            id="db_mag2",
            name="Magainin-2",
            sequence="GIGKFLHSAKKFGKAFVGEIMNS",
            group_label="APD3",
            origin_type="database",
        ),
        MSASequenceInput(
            id="db_aur12",
            name="Aurein-1.2",
            sequence="GLFDIIKKIAESF",
            group_label="APD3",
            origin_type="database",
        ),
    ]

    res = run_global_msa(entries, backend="progressive_blosum62", order_by_guide_tree=True, refine_iterations=1)

    assert len(res.entries) == len(entries)
    assert len(res.aligned_sequences) == len(entries)
    assert res.alignment_length >= 27
    assert len(res.consensus_sequence) == res.alignment_length
    assert len(res.clustal_symbols) == res.alignment_length
    assert len(res.column_conservation) == res.alignment_length

    # Degapping every aligned sequence must reconstruct its exact original sequence
    for entry, aln_s in zip(res.entries, res.aligned_sequences, strict=False):
        assert len(aln_s) == res.alignment_length
        assert aln_s.replace("-", "") == entry.sequence

    # Percent Identity Matrix must be symmetric with 100.0 diagonal
    pim = res.identity_matrix
    assert pim.shape == (len(entries), len(entries))
    assert np.allclose(np.diag(pim), 100.0)
    assert np.allclose(pim, pim.T)
    assert 0.0 < res.mean_pairwise_identity_pct < 100.0

    # Clustal ALN & Aligned FASTA export contracts
    assert res.clustal_aln_text.startswith("CLUSTAL")
    assert res.aligned_fasta_text.count(">") == len(entries)


def test_msa_identical_and_known_indel_alignment_accuracy():
    """Identical sequences give 100% '*' conservation; known 2-aa deletion aligns with high identity."""
    ident_entries = [
        MSASequenceInput(id="s1", name="P1", sequence="GFLKAIKHVGKAVGKAALKAVKK", group_label="Gen_0"),
        MSASequenceInput(id="s2", name="P2", sequence="GFLKAIKHVGKAVGKAALKAVKK", group_label="Gen_1"),
    ]
    res_id = run_global_msa(ident_entries)
    assert res_id.clustal_symbols == "*" * len("GFLKAIKHVGKAVGKAALKAVKK")
    assert res_id.mean_pairwise_identity_pct == 100.0

    indel_entries = [
        MSASequenceInput(id="a", name="Full", sequence="GFLKAIKHVGKAVGKAALKAVKK", group_label="Gen_0"),
        MSASequenceInput(id="b", name="Del2", sequence="GFLKKHVGKAVGKAALKAVKK", group_label="Gen_1"),
    ]
    res_indel = run_global_msa(indel_entries)
    assert res_indel.alignment_length == 23
    assert res_indel.identity_matrix[0, 1] >= 85.0
    assert "--" in res_indel.aligned_sequences[0] or "--" in res_indel.aligned_sequences[1]


def test_clustal_consensus_symbols_strong_weak_and_variable():
    """Verifies exact Clustal Gonnet PAM250 consensus symbols (*, :, ., space)."""
    # Col 1: K,K -> '*' | Col 2: K,R -> ':' (strong QHRK) | Col 3: C,A -> '.' (weak CSA) | Col 4: W,D -> ' '
    aligned = ["KKCW", "KRAD"]
    cons, syms, scores, gaps = compute_clustal_conservation(aligned)
    assert syms == "*:. "
    assert gaps == [0.0, 0.0, 0.0, 0.0]
    assert scores[0] == 1.0
    assert len(cons) == 4


def test_rasmol_html_renderer_modes_hex_colors_and_plotly_charts():
    """Verifies official RasMol hex codes, NNAA modification marker, diff mode, and Plotly figures."""
    entries = [
        MSASequenceInput(
            id="p1",
            name="Cand_A",
            sequence="DEKRFLVIGAWPHSTC",
            group_label="Gen_1",
            origin_type="pool",
            non_natural_positions={3: "dK"},
        ),
        MSASequenceInput(
            id="d1",
            name="Ref_DB",
            sequence="DEKRFLVIGAWPQSTC",
            group_label="DBAASP",
            origin_type="database",
        ),
    ]
    res = run_global_msa(entries, order_by_guide_tree=False)

    html_full = render_rasmol_alignment_html(res, mode="full", show_legend=True)
    # Check exact official RasMol hex codes
    for aa in ("D", "K", "L", "F", "W", "S", "N", "C", "G", "A", "H", "P"):
        if aa in "DEKRFLVIGAWPHSTCQ":
            assert RASMOL_AA_COLORS[aa][0] in html_full
    assert "mod-aa" in html_full
    assert "[dK]" in html_full
    assert "Colores RasMol" in html_full
    assert "Gen_1" in html_full and "DBAASP" in html_full

    html_diff = render_rasmol_alignment_html(res, mode="diff", reference_idx=0)
    assert "·" in html_diff  # Identical residues dimmed in diff mode

    fig_pim = plot_msa_identity_matrix(res)
    fig_cons = plot_msa_conservation_profile(res)
    assert len(fig_pim.data) == 1
    assert len(fig_cons.data) == 1


def test_clustalo_cli_graceful_fallback_and_zip_export_integration():
    """Missing clustalo CLI falls back gracefully; ZIP report packages alineamiento_msa/ when provided."""
    m = load_monomer_dictionary()
    ctrls = get_reference_control_records(m)
    entries = [
        MSASequenceInput(id=r.id, name=r.name, sequence=r.canonical_sequence, group_label=f"Gen_{r.generation}")
        for r in ctrls
    ]
    res_fb = run_global_msa(entries, backend="clustalo_cli")
    assert len(res_fb.aligned_sequences) == len(entries)
    assert res_fb.alignment_length >= 27

    _, zip_bytes, manifest = build_global_report_bundle(
        project_name="Proyecto_MSA_Test",
        records=ctrls,
        filter_cfg=FilterConfig(),
        msa_result=res_fb,
        include_interactive_html=False,
        include_panel_html=False,
    )
    assert manifest["has_msa_alignment"] is True
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "alineamiento_msa/alineamiento_clustal.aln" in names
        assert "alineamiento_msa/alineamiento.fasta" in names
        assert "alineamiento_msa/matriz_identidad_pim.csv" in names
        assert "alineamiento_msa/visor_rasmol_offline.html" in names
        assert "#145AFF" in zf.read("alineamiento_msa/visor_rasmol_offline.html").decode("utf-8")
