"""Generación y lectura de plantillas Excel (`.xlsx`) para retroalimentación experimental *wet-lab*."""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.models import PeptideRecord

try:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    HAS_OPENPYXL = True
except ImportError:
    openpyxl = None
    Alignment = None
    Font = None
    PatternFill = None
    get_column_letter = None
    DataValidation = None
    HAS_OPENPYXL = False


_DEFAULT_EXAMPLE_SPECIMENS: Tuple[Tuple[str, str, Dict[str, Tuple[str, str]], str], ...] = (
    (
        "CZS5-C",
        "GFLGPLLKLAAKAAKAAAKAAAKAAAK",
        {
            "E. coli ATCC 25922": ("16.0", "Ejemplo control WT (27 aa): hemolítico/inactivo selectivo"),
            "S. aureus ATCC 29213": ("32.0", "Microdilución caldo Mueller-Hinton"),
            "P. aeruginosa PAO1": (">64", "Concentración mínima inhibitoria censurada"),
            "MCF-7": ("42.0", "Viabilidad MTT 24 h"),
            "PBMCs": ("55.0", "Citotoxicidad células mononucleares sanas"),
            "hRBC": ("85.4", "Hemólisis eritrocitos humanos 1%"),
        },
        "Control WT largo (27 aa); sirve como ancla de referencia negativa.",
    ),
    (
        "N4-2",
        "GFLKAIKHVGKAVGKAALKAVKK",
        {
            "E. coli ATCC 25922": ("4.0", "Microdilución caldo Mueller-Hinton"),
            "S. aureus ATCC 29213": ("8.0", "Microdilución caldo Mueller-Hinton"),
            "P. aeruginosa PAO1": ("16.0", "Microdilución caldo Mueller-Hinton"),
            "MCF-7": ("9.5", "Viabilidad MTT 24 h"),
            "PBMCs": (">128", "Sin citotoxicidad hasta máxima dosis evaluada"),
            "hRBC": ("157.2", "Baja hemólisis eritrocitaria"),
        },
        "Análogo optimizado 23 aa de alta potencia dual.",
    ),
    (
        "N4-4",
        "GFLKSIKHVGKAVGKAALKAVKK",
        {
            "E. coli ATCC 25922": ("4.0", "Microdilución caldo Mueller-Hinton"),
            "S. aureus ATCC 29213": ("6.0", "Microdilución caldo Mueller-Hinton"),
            "P. aeruginosa PAO1": ("12.0", "Microdilución caldo Mueller-Hinton"),
            "MCF-7": ("8.2", "Viabilidad MTT 24 h"),
            "PBMCs": (">128", "Donante sano MTT 24 h"),
            "hRBC": ("164.2", "Margen hemolítico favorable"),
        },
        "Variante polar S5 con buen índice de selectividad.",
    ),
    (
        "N4-21",
        "GFLKVPKHVGKAVGKAALKAVKK",
        {
            "E. coli ATCC 25922": ("8.0", "Microdilución caldo Mueller-Hinton"),
            "S. aureus ATCC 29213": ("8.0", "Microdilución caldo Mueller-Hinton"),
            "P. aeruginosa PAO1": ("16.0", "Microdilución caldo Mueller-Hinton"),
            "MCF-7": ("11.0", "Viabilidad MTT 24 h"),
            "PBMCs": (">128", "Donante sano MTT 24 h"),
            "hRBC": (">160", "Ensayo hemolítico sin lisis al 50%"),
        },
        "Variante con bisagra Pro6 reduciendo hemólisis.",
    ),
    (
        "N8-11_Mod",
        "Ac-GFLKHWKHLGKGLGKALKAF[dK]K-NH2",
        {
            "E. coli ATCC 25922": ("2.0", "Ejemplo con tapa Ac-/-NH2 y [dK]"),
            "S. aureus ATCC 29213": ("4.0", "Microdilución caldo Mueller-Hinton"),
            "P. aeruginosa PAO1": ("8.0", "Microdilución caldo Mueller-Hinton"),
            "MCF-7": ("6.5", "Viabilidad MTT 24 h"),
            "PBMCs": (">128", "Excelente ventana terapéutica"),
            "hRBC": (">180", "Hemólisis mínima"),
        },
        "Ejemplo de notación modificada (Ac-, [dK], -NH2).",
    ),
)


def _require_openpyxl() -> None:
    if not HAS_OPENPYXL or openpyxl is None:
        raise RuntimeError(
            "Se requiere `openpyxl>=3.1.0` para generar o leer plantillas Excel (.xlsx). "
            "Instálalo con `pip install openpyxl`."
        )


def _build_instructions_sheet(ws: Any) -> None:
    headers = ("Campo / Regla", "Valores admitidos / Ejemplo", "Descripción y lógica de ingesta")
    rows = [
        (
            "Hojas de datos soportadas",
            "Formato_Largo_MultiBlanco (recomendada) | Formato_Ancho_Resumen",
            "Al subir el archivo .xlsx en Panel 5, Panel 6 o CLI, CAD-Peptides detecta automáticamente "
            "`Formato_Largo_MultiBlanco` (o la primera hoja con columna `raw_sequence`).",
        ),
        (
            "campaign_id / round_num / batch_id",
            "camp_ejemplo_cruzioseptinas | 1 | DBTL-R1",
            "Identificadores de trazabilidad para aislar calibración por familia en `FamilyCalibrator` y "
            "agrupar mediciones en `data/wetlab_assays.duckdb`.",
        ),
        (
            "raw_sequence",
            "GFLKAIKHVGKAVGKAALKAVKK o Ac-GFLK[Orn]IK[dK]-NH2",
            "Acepta FASTA estándar o sintaxis modificada (`Ac-`, `For-`, `Myr-`, `-NH2`, `-OMe`, `[Orn]`, `[Aib]`, `[dK]`).",
        ),
        (
            "assay_type (Formato Largo)",
            "MIC | IC50_TUMOR | CC50_HEALTHY | HC50",
            "`MIC`: cepas bacterianas (consolida GM-MIC); `IC50_TUMOR`: líneas celulares tumorales; "
            "`CC50_HEALTHY`: PBMCs/células sanas; `HC50`: eritrocitos humanos (hRBC).",
        ),
        (
            "value / valores con censura o rango",
            "8.0 | >128 | >=256 | <0.25 | <=0.5 | 4-8",
            "Se conservan los operadores de censura (`>`, `<`) para pérdida Tobit L1 en Panel 6 y resumen experimental.",
        ),
        (
            "unit (Unidades soportadas)",
            "uM | ug/mL",
            "Si el ensayo está en `ug/mL` (o `µg/mL`), el sistema convierte automáticamente a `µM` usando la masa exacta.",
        ),
        (
            "Nota sobre ejemplos precargados",
            "Reemplazar antes de ingestar datos reales",
            "Las filas precargadas ilustran el formato correcto; sustitúyelas con tus mediciones reales antes de subir en producción.",
        ),
    ]
    ws.append(list(headers))
    for r in rows:
        ws.append(list(r))
    _style_header_in_place(ws, len(headers), (34, 48, 84))


def _style_header_in_place(ws: Any, n_cols: int, col_widths: Sequence[int]) -> None:
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    body_align = Alignment(vertical="top", wrap_text=True)
    for col_idx, width in enumerate(col_widths, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = header_align
        ws.column_dimensions[get_column_letter(col_idx)].width = width
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=n_cols):
        for cell in row:
            cell.alignment = body_align
    ws.freeze_panes = "A2"
    ws.row_dimensions[1].height = 24


def _build_rows_from_records(
    records: Sequence[PeptideRecord],
    batch_id: str,
    campaign_id: str,
    round_num: int,
    targeting_mode: str,
) -> Tuple[List[List[Any]], List[List[Any]]]:
    long_rows: List[List[Any]] = []
    wide_rows: List[List[Any]] = []
    mode_u = (targeting_mode or "MIXED_DUAL").strip().upper()
    assays: List[Tuple[str, str]] = [
        ("MIC", "E. coli ATCC 25922"),
        ("MIC", "S. aureus ATCC 29213"),
        ("MIC", "P. aeruginosa PAO1"),
        ("HC50", "hRBC"),
        ("CC50_HEALTHY", "PBMCs"),
    ]
    if mode_u != "AMP_FOCUSED":
        assays.extend([("IC50_TUMOR", "MCF-7"), ("IC50_TUMOR", "HeLa")])

    for rec in records:
        raw_seq = rec.raw_sequence or rec.canonical_sequence
        for a_type, tgt in assays:
            long_rows.append(
                [campaign_id, int(round_num), batch_id, rec.name, raw_seq, a_type, tgt, "", "uM", "Completar con dato experimental"]
            )
        wide_rows.append(
            [batch_id, rec.name, raw_seq, "", "", "", "", "E. coli / MCF-7 / PBMCs / hRBC", "Completar con promedio o >cota"]
        )
    return long_rows, wide_rows


def _build_default_example_rows(
    batch_id: str,
    campaign_id: str,
    round_num: int,
) -> Tuple[List[List[Any]], List[List[Any]]]:
    long_rows: List[List[Any]] = []
    wide_rows: List[List[Any]] = []
    targets = (
        ("MIC", "E. coli ATCC 25922"),
        ("MIC", "S. aureus ATCC 29213"),
        ("MIC", "P. aeruginosa PAO1"),
        ("IC50_TUMOR", "MCF-7"),
        ("CC50_HEALTHY", "PBMCs"),
        ("HC50", "hRBC"),
    )
    for name, raw_seq, vals, wide_note in _DEFAULT_EXAMPLE_SPECIMENS:
        for a_type, tgt in targets:
            val, note = vals[tgt]
            long_rows.append([campaign_id, int(round_num), batch_id, name, raw_seq, a_type, tgt, val, "uM", note])
        wide_rows.append(
            [
                batch_id,
                name,
                raw_seq,
                vals["E. coli ATCC 25922"][0],
                vals["MCF-7"][0],
                vals["PBMCs"][0],
                vals["hRBC"][0],
                "E. coli / MCF-7 / PBMCs / hRBC",
                wide_note,
            ]
        )
    return long_rows, wide_rows


def build_wetlab_example_workbook_bytes(
    records: Optional[Sequence[PeptideRecord]] = None,
    batch_id: str = "DBTL-R1",
    campaign_id: str = "camp_ejemplo_cruzioseptinas",
    round_num: int = 1,
    targeting_mode: str = "MIXED_DUAL",
) -> bytes:
    """
    Construye un libro Excel (`.xlsx`) de ejemplo o plantilla lista para llenar con 3 hojas:
    `Instrucciones`, `Formato_Largo_MultiBlanco` y `Formato_Ancho_Resumen`.
    """
    _require_openpyxl()
    wb = openpyxl.Workbook()
    ws_long = wb.active
    ws_long.title = "Formato_Largo_MultiBlanco"
    ws_wide = wb.create_sheet("Formato_Ancho_Resumen")
    ws_inst = wb.create_sheet("Instrucciones")

    long_headers = (
        "campaign_id",
        "round_num",
        "batch_id",
        "name",
        "raw_sequence",
        "assay_type",
        "target_name",
        "value",
        "unit",
        "notes",
    )
    wide_headers = (
        "batch_id",
        "name",
        "raw_sequence",
        "mic_um",
        "ic50_um",
        "cc50_healthy_um",
        "hc50_um",
        "target_organisms",
        "notes",
    )

    if records:
        long_rows, wide_rows = _build_rows_from_records(records, batch_id, campaign_id, round_num, targeting_mode)
    else:
        long_rows, wide_rows = _build_default_example_rows(batch_id, campaign_id, round_num)

    ws_long.append(list(long_headers))
    for r in long_rows:
        ws_long.append(r)
    _style_header_in_place(ws_long, len(long_headers), (26, 11, 14, 15, 34, 15, 22, 12, 9, 36))
    ws_long.auto_filter.ref = f"A1:J{max(2, ws_long.max_row)}"

    dv_assay = DataValidation(type="list", formula1='"MIC,IC50_TUMOR,CC50_HEALTHY,HC50"', allow_blank=True)
    dv_unit = DataValidation(type="list", formula1='"uM,ug/mL"', allow_blank=True)
    ws_long.add_data_validation(dv_assay)
    ws_long.add_data_validation(dv_unit)
    max_dv_row = max(50, ws_long.max_row + 20)
    dv_assay.add(f"F2:F{max_dv_row}")
    dv_unit.add(f"I2:I{max_dv_row}")

    ws_wide.append(list(wide_headers))
    for r in wide_rows:
        ws_wide.append(r)
    _style_header_in_place(ws_wide, len(wide_headers), (14, 15, 34, 12, 12, 17, 12, 28, 38))
    ws_wide.auto_filter.ref = f"A1:I{max(2, ws_wide.max_row)}"

    _build_instructions_sheet(ws_inst)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _select_excel_sheet(wb: Any, sheet_name: Optional[str]) -> Any:
    if sheet_name:
        if sheet_name not in wb.sheetnames:
            raise ValueError(f"La hoja '{sheet_name}' no existe en el libro Excel ({wb.sheetnames}).")
        return wb[sheet_name]
    for preferred in ("Formato_Largo_MultiBlanco", "Formato_Ancho_Resumen"):
        if preferred in wb.sheetnames:
            return wb[preferred]
    for name in wb.sheetnames:
        ws = wb[name]
        first_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), ())
        headers = {str(v or "").strip().lower() for v in first_row}
        if "raw_sequence" in headers or "sequence" in headers or "secuencia" in headers:
            return ws
    return wb[wb.sheetnames[0]]


def excel_bytes_to_csv_text(excel_bytes: bytes, sheet_name: Optional[str] = None) -> str:
    """Convierte la hoja de datos de un `.xlsx` en texto CSV compatible con `parse_wetlab_assay_csv`."""
    _require_openpyxl()
    if not excel_bytes:
        return ""
    wb = openpyxl.load_workbook(io.BytesIO(excel_bytes), data_only=True, read_only=True)
    try:
        ws = _select_excel_sheet(wb, sheet_name)
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        for row in ws.iter_rows(values_only=True):
            cleaned = ["" if v is None else str(v).strip() for v in row]
            if any(cleaned):
                writer.writerow(cleaned)
        return out.getvalue()
    finally:
        wb.close()
