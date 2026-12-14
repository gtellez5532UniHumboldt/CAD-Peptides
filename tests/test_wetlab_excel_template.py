"""Pruebas para la plantilla Excel (.xlsx) de resultados experimentales wet-lab."""

from __future__ import annotations

import io
from pathlib import Path

import openpyxl
import pytest

from src.active_learning import (
    HAS_OPENPYXL,
    WetLabAssayLog,
    build_wetlab_example_workbook_bytes,
    excel_bytes_to_csv_text,
    ingest_wetlab_results_to_vault,
    parse_wetlab_assay_csv,
    summarize_wetlab_by_peptide,
)
from src.database_mod3 import PeptideVaultDB
from src.ingest_panel0 import parse_batch_input

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.unit
def test_wetlab_example_workbook_sheets_and_roundtrip(tmp_path: Path) -> None:
    assert HAS_OPENPYXL is True
    xlsx_bytes = build_wetlab_example_workbook_bytes()
    assert len(xlsx_bytes) > 2000

    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), read_only=True)
    try:
        assert wb.sheetnames == ["Formato_Largo_MultiBlanco", "Formato_Ancho_Resumen", "Instrucciones"]
    finally:
        wb.close()

    # Auto-selección por defecto lee Formato_Largo_MultiBlanco (30 filas = 5 péptidos x 6 ensayos)
    csv_long = excel_bytes_to_csv_text(xlsx_bytes)
    recs_long, warns_long = parse_wetlab_assay_csv(csv_long)
    assert not warns_long
    assert len(recs_long) == 30
    assert any(r.is_censored and r.value_operator == ">" for r in recs_long)
    assert {r.campaign_id for r in recs_long} == {"camp_ejemplo_cruzioseptinas"}
    assert {r.round_num for r in recs_long} == {1}

    # Conversión explícita de la hoja ancha
    csv_wide = excel_bytes_to_csv_text(xlsx_bytes, sheet_name="Formato_Ancho_Resumen")
    recs_wide, warns_wide = parse_wetlab_assay_csv(csv_wide)
    assert not warns_wide
    assert len(recs_wide) == 5
    n4_21 = next(r for r in recs_wide if r.name == "N4-21")
    assert n4_21.endpoint_operators.get("hc50") == ">"

    # Ingesta aislada en DuckDB y resumen consolidado GM-MIC / SI
    vault = PeptideVaultDB(db_path=tmp_path / "vault_xl.duckdb")
    log_path = tmp_path / "wetlab_xl.duckdb"
    res = ingest_wetlab_results_to_vault(
        assay_records=recs_long,
        vault=vault,
        assay_log_path=log_path,
        retrain_suite=False,
    )
    assert res["logged_count"] == 30
    assert res["consolidated_peptides"] == 5
    summary = summarize_wetlab_by_peptide(WetLabAssayLog(db_path=log_path).load_dataframe())
    assert len(summary) == 5


@pytest.mark.unit
def test_wetlab_excel_custom_records_and_static_repo_example() -> None:
    recs = parse_batch_input("SeedCustom: Ac-GFLK[Orn]IK-NH2\nVar1: GFLKAIKHVGKAVGKAALKAVKK")
    custom_bytes = build_wetlab_example_workbook_bytes(
        records=recs,
        batch_id="LAB-42",
        campaign_id="camp_custom",
        round_num=2,
        targeting_mode="AMP_FOCUSED",
    )
    csv_custom = excel_bytes_to_csv_text(custom_bytes)
    assert "SeedCustom" in csv_custom
    assert "IC50_TUMOR" not in csv_custom  # AMP_FOCUSED omite ensayos tumorales en plantilla

    static_xlsx = PROJECT_ROOT / "docs" / "plantilla_ejemplo_wetlab.xlsx"
    assert static_xlsx.exists()
    static_csv = excel_bytes_to_csv_text(static_xlsx.read_bytes())
    parsed_static, warns_static = parse_wetlab_assay_csv(static_csv)
    assert not warns_static
    assert len(parsed_static) == 30
