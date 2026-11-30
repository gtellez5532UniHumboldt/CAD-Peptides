"""
Pruebas aisladas para Fase 3 — Validación Estructural 3D Top-K y 3D-HM (src/structure_3d.py).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from src.ingest_panel0 import get_reference_control_records, parse_batch_input
from src.structure_3d import (
    HAS_PY3DMOL,
    analyze_pdb_structure,
    build_3dmol_viewer_html,
    build_idealized_alpha_helix_pdb,
    fetch_esmfold_pdb,
    plot_structure_3d_plotly,
    predict_structure_3d,
)


def test_idealized_helix_3d_metrics_and_amphipathicity() -> None:
    controls = {r.name: r for r in get_reference_control_records()}
    c1_rec = controls["C1"]

    rep_amp = predict_structure_3d(c1_rec, backend="idealized", allow_network=False)
    assert rep_amp.is_fallback is True
    assert rep_amp.source_backend == "Idealized_AlphaHelix_3D_Fallback"
    assert rep_amp.mean_plddt is None  # Modelo idealizado nunca simula pLDDT
    assert rep_amp.n_residues == len(c1_rec.canonical_sequence)
    assert rep_amp.helix_content_3d_pct >= 75.0
    assert rep_amp.hydrophobic_moment_3d >= 0.45
    assert rep_amp.radius_of_gyration_a > 5.0
    assert rep_amp.end_to_end_distance_a > 20.0
    assert any("idealizado" in w.lower() for w in rep_amp.warnings)

    # Poli-Ala simétrica debe tener momento hidrofóbico 3D muy bajo frente a C1 anfipático
    poly_ala_pdb = build_idealized_alpha_helix_pdb("AAAAAAAAAAAAAAAAAAAAAAA")
    rep_ala = analyze_pdb_structure(
        poly_ala_pdb, sequence="AAAAAAAAAAAAAAAAAAAAAAA", is_fallback=True
    )
    assert rep_ala.hydrophobic_moment_3d < 0.12
    assert rep_amp.hydrophobic_moment_3d > rep_ala.hydrophobic_moment_3d + 0.35

    fig = plot_structure_3d_plotly(rep_amp, color_by="hydrophobicity")
    assert len(fig.data) >= 3
    if HAS_PY3DMOL:
        html = build_3dmol_viewer_html(rep_amp, color_scheme="hydrophobicity")
        assert "3Dmol" in html or "<div" in html


def test_uploaded_pdb_plddt_normalization_and_nnaa_warning() -> None:
    # Crear PDB sintético con B-factor en escala ESMFold [0, 1] (0.86 -> 86.0)
    base_pdb = build_idealized_alpha_helix_pdb("GFLKAIKHVGKAVGKAALKAVKK")
    esm_like_lines = []
    for line in base_pdb.splitlines():
        if line.startswith("ATOM"):
            line = line[:60] + f"{0.86:6.2f}" + line[66:]
        esm_like_lines.append(line)
    esm_like_pdb = "\n".join(esm_like_lines) + "\n"

    mod_rec = parse_batch_input(">ModPep\nGFLK[Orn]IKHVGKAVGKAAL[dK]AVKK-NH2")[0]
    rep = predict_structure_3d(
        record=mod_rec,
        uploaded_pdb_text=esm_like_pdb,
        uploaded_source_label="Uploaded_PDB_PEPFOLD4",
    )
    assert rep.is_fallback is False
    assert rep.source_backend == "Uploaded_PDB_PEPFOLD4"
    assert rep.mean_plddt is not None and 85.0 <= rep.mean_plddt <= 87.0
    assert any("no canónica" in w.lower() or "d-aa" in w.lower() for w in rep.warnings)


def test_esmfold_mocked_fetch_and_disk_cache(tmp_path: Path) -> None:
    seq = "GFLKAIKHVGKAVGKAALKAVKK"
    fake_pdb = build_idealized_alpha_helix_pdb(seq).replace("  0.00", " 88.50")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = fake_pdb

    mock_client = MagicMock()
    mock_client.__enter__.return_value.post.return_value = mock_resp

    cache_dir = tmp_path / "structures_3d"
    with patch("src.structure_3d.httpx.Client", return_value=mock_client):
        pdb_1, status_1, cpath_1 = fetch_esmfold_pdb(seq, cache_dir=cache_dir, allow_network=True)

    assert pdb_1 is not None
    assert "descargado" in status_1.lower()
    assert cpath_1 is not None and cpath_1.exists()

    # Segunda llamada completamente offline debe leer del caché local sin usar red
    pdb_2, status_2, cpath_2 = fetch_esmfold_pdb(seq, cache_dir=cache_dir, allow_network=False)
    assert pdb_2 == pdb_1
    assert "caché" in status_2.lower()
    assert cpath_2 == cpath_1


def test_local_esmfold_backend_and_disk_cache_mocked(tmp_path: Path) -> None:
    from src.structure_3d import LocalESMFoldEngine

    controls = {r.name: r for r in get_reference_control_records()}
    c1_rec = controls["C1"]
    base_pdb = build_idealized_alpha_helix_pdb(c1_rec.canonical_sequence)
    fake_pdb = "\n".join(
        (line[:60] + f"{91.20:6.2f}" + line[66:]) if line.startswith("ATOM") else line
        for line in base_pdb.splitlines()
    ) + "\n"

    mock_eng = MagicMock(spec=LocalESMFoldEngine)
    mock_cache_file = tmp_path / "esmfold_local_mock.pdb"
    mock_cache_file.write_text(fake_pdb, encoding="utf-8")
    mock_eng.fold_sequence.return_value = (fake_pdb, "ESMFold Local (CUDA, cacheado)", mock_cache_file)

    rep = predict_structure_3d(
        record=c1_rec,
        backend="esmfold_local",
        cache_dir=tmp_path,
        allow_network=False,
        local_engine=mock_eng,
    )
    assert rep.is_fallback is False
    assert "ESMFold Local" in rep.source_backend
    assert rep.mean_plddt is not None and 90.0 <= rep.mean_plddt <= 92.0
    assert rep.hydrophobic_moment_3d >= 0.45
    mock_eng.fold_sequence.assert_called_once()

