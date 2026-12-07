"""
Módulo de Active Learning Multiobjetivo y Ciclo Wet-Lab DBTL (src/active_learning.py).

Implementa la Fase 3 (Cierre del ciclo computacional-experimental Design–Build–Test–Learn):
1. Ingestión y auditoría de resultados experimentales *wet-lab* (CSV con ensayos MIC, IC50, HC50):
   - Soporta rangos (`4-8 uM`), inecuaciones (`>120 uM`) y conversión automática `µg/mL -> µM`.
   - Registra historial auditable por lote (`batch_id`) en DuckDB (`data/wetlab_assays.duckdb`),
     inserta/actualiza en `PeptideVaultDB` y dispara el reentrenamiento/recalibración de
     `ConformalPLMPredictorSuite` bajo demanda.
2. Selección de lotes de síntesis por Active Learning (`rank_candidates_active_learning`):
   - Combina explotación conservadora (LCB / Deseabilidad), incertidumbre epistémica
     (ancho de intervalos Conformales 90%), guardia de Dominio de Aplicabilidad (AD) y
     selección diversa MaxMin para evitar sintetizar clones casi idénticos.
3. Optimización Bayesiana Multiobjetivo de blancos biofísicos (`suggest_bayesian_descriptor_targets`):
   - Utiliza `Optuna` (`NSGAIISampler`) sobre un modelo sustituto entrenado con la evidencia
     experimental acumulada (base de datos + ensayos wet-lab) para proponer coordenadas objetivo
     `(X*, Y*)` directamente enviables al Motor B (Panel 4).
"""

from __future__ import annotations

import csv
import io
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.database_mod3 import (
    PeptideVaultDB,
    _extract_sequence_and_mod_signature,
    _safe_float,
    compute_entry_m1_descriptors,
    normalize_activity_category,
)
from src.descriptors_mod1 import compute_descriptors
from src.models import FilterConfig, PeptideRecord

logger = logging.getLogger(__name__)

try:
    import duckdb  # type: ignore

    HAS_DUCKDB = True
except ImportError:
    HAS_DUCKDB = False

try:
    import optuna  # type: ignore

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WETLAB_DB_PATH = PROJECT_ROOT / "data" / "wetlab_assays.duckdb"

BAYESIAN_TARGET_FEATURES: Tuple[str, ...] = (
    "net_charge_ph7_4",
    "mu_h",
    "hydrophobic_ratio",
    "aliphatic_index",
    "boman_index",
)

AL_STRATEGIES: Dict[str, Dict[str, Any]] = {
    "balanced": {
        "label": "⚖️ Balanceado (UCB / Explotación + Incertidumbre)",
        "w_exploit": 0.62,
        "w_uncert": 0.38,
        "ood_weight": 0.45,
    },
    "exploitation": {
        "label": "🛡️ Explotación Segura (Priorizar LCB y Alta Confianza)",
        "w_exploit": 0.85,
        "w_uncert": 0.15,
        "ood_weight": 0.35,
    },
    "exploration": {
        "label": "🔭 Exploración Informativa (Reducir Incertidumbre Conformal)",
        "w_exploit": 0.30,
        "w_uncert": 0.70,
        "ood_weight": 0.85,
    },
}


@dataclass
class WetLabAssayRecord:
    """Registro validado de un ensayo experimental *wet-lab* importado al ciclo DBTL."""

    batch_id: str
    name: str
    raw_sequence: str
    canonical_sequence: str
    modification_signature: str = "CANONICAL"
    reported_mic_um: Optional[float] = None
    reported_ic50_um: Optional[float] = None
    reported_cc50_healthy_um: Optional[float] = None
    reported_hc50_um: Optional[float] = None
    assay_type: str = "WIDE_SUMMARY"  # MIC | IC50_TUMOR | CC50_HEALTHY | HC50 | WIDE_SUMMARY
    target_name: str = ""
    measured_value_um: Optional[float] = None
    target_organisms: str = ""
    activity_category: str = "AMP"
    notes: str = ""
    recorded_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )
    value_operator: str = "="  # '=', '>', '<'
    is_censored: bool = False
    campaign_id: str = ""
    round_num: int = 0
    seed_id: str = ""


@dataclass
class ActiveLearningCandidate:
    """Evaluación de un candidato dentro de la selección de lote de Active Learning."""

    record_id: str
    name: str
    sequence: str
    generation: int
    exploit_score: float
    uncertainty_score: float
    ad_status: str
    ad_distance: float
    acquisition_score: float
    diversity_gain: float = 1.0
    selected_for_batch: bool = False
    batch_rank: Optional[int] = None
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_rank": self.batch_rank if self.batch_rank is not None else "-",
            "selected": "✅ Sí" if self.selected_for_batch else "No",
            "id": self.record_id,
            "name": self.name,
            "generation": f"Gen_{self.generation}",
            "acquisition_score": round(self.acquisition_score, 3),
            "exploit_score": round(self.exploit_score, 3),
            "uncertainty_score": round(self.uncertainty_score, 3),
            "diversity_gain": round(self.diversity_gain, 3),
            "ad_status": self.ad_status,
            "ad_distance": round(self.ad_distance, 3),
            "sequence": self.sequence,
            "rationale": self.rationale,
        }


@dataclass
class BayesianTargetSuggestion:
    """Coordenada biofísica sugerida por Optuna NSGA-II para guiar la siguiente ronda de diseño."""

    suggestion_id: str
    predicted_potency: float
    predicted_hc50_um: float
    ad_support_score: float
    target_descriptors: Dict[str, float]
    rationale: str = ""


class WetLabAssayLog:
    """Bitácora persistente en DuckDB de ensayos *wet-lab* por ronda DBTL."""

    def __init__(self, db_path: Path = DEFAULT_WETLAB_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self):
        if HAS_DUCKDB:
            return duckdb.connect(str(self.db_path))
        import sqlite3

        return sqlite3.connect(str(self.db_path.with_suffix(".sqlite")))

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS wetlab_assays (
                    assay_key TEXT PRIMARY KEY,
                    batch_id TEXT,
                    name TEXT,
                    raw_sequence TEXT,
                    canonical_sequence TEXT,
                    modification_signature TEXT,
                    assay_type TEXT,
                    target_name TEXT,
                    measured_value_um DOUBLE,
                    reported_mic_um DOUBLE,
                    reported_ic50_um DOUBLE,
                    reported_cc50_healthy_um DOUBLE,
                    reported_hc50_um DOUBLE,
                    target_organisms TEXT,
                    activity_category TEXT,
                    notes TEXT,
                    recorded_at TEXT,
                    value_operator TEXT DEFAULT '=',
                    is_censored BOOLEAN DEFAULT FALSE,
                    campaign_id TEXT DEFAULT '',
                    round_num INTEGER DEFAULT 0,
                    seed_id TEXT DEFAULT ''
                )
                """
            )
            # Migración idempotente para bases existentes creadas antes del soporte multi-blanco y censura
            for col_name, col_type in (
                ("assay_type", "TEXT"),
                ("target_name", "TEXT"),
                ("measured_value_um", "DOUBLE"),
                ("reported_cc50_healthy_um", "DOUBLE"),
                ("value_operator", "TEXT"),
                ("is_censored", "BOOLEAN"),
                ("campaign_id", "TEXT"),
                ("round_num", "INTEGER"),
                ("seed_id", "TEXT"),
            ):
                try:
                    if HAS_DUCKDB:
                        conn.execute(
                            f"ALTER TABLE wetlab_assays ADD COLUMN IF NOT EXISTS {col_name} {col_type}"
                        )
                    else:
                        existing_cols = {
                            row[1] for row in conn.execute("PRAGMA table_info(wetlab_assays)").fetchall()
                        }
                        if col_name not in existing_cols:
                            conn.execute(f"ALTER TABLE wetlab_assays ADD COLUMN {col_name} {col_type}")
                except Exception:
                    logger.debug("Migración de columna %s omitida en wetlab_assays", col_name, exc_info=True)
            if not HAS_DUCKDB:
                conn.commit()
        finally:
            conn.close()

    def log_records(self, records: Sequence[WetLabAssayRecord]) -> int:
        if not records:
            return 0
        conn = self._connect()
        inserted = 0
        try:
            for r in records:
                a_type = (r.assay_type or "WIDE_SUMMARY").strip().upper()
                t_key = (r.target_name or r.target_organisms or "general").strip().lower()
                key = f"{r.batch_id}::{r.canonical_sequence}::{r.modification_signature}::{a_type}::{t_key}"
                conn.execute(
                    """
                    INSERT OR REPLACE INTO wetlab_assays (
                        assay_key, batch_id, name, raw_sequence, canonical_sequence,
                        modification_signature, assay_type, target_name, measured_value_um,
                        reported_mic_um, reported_ic50_um, reported_cc50_healthy_um,
                        reported_hc50_um, target_organisms, activity_category, notes, recorded_at,
                        value_operator, is_censored, campaign_id, round_num, seed_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        r.batch_id,
                        r.name,
                        r.raw_sequence,
                        r.canonical_sequence,
                        r.modification_signature,
                        a_type,
                        r.target_name or r.target_organisms,
                        r.measured_value_um,
                        r.reported_mic_um,
                        r.reported_ic50_um,
                        r.reported_cc50_healthy_um,
                        r.reported_hc50_um,
                        r.target_organisms,
                        r.activity_category,
                        r.notes,
                        r.recorded_at,
                        r.value_operator or "=",
                        bool(r.is_censored),
                        r.campaign_id or "",
                        int(r.round_num or 0),
                        r.seed_id or "",
                    ),
                )
                inserted += 1
            if not HAS_DUCKDB:
                conn.commit()
        finally:
            conn.close()
        return inserted

    def load_dataframe(self) -> pd.DataFrame:
        conn = self._connect()
        try:
            if HAS_DUCKDB:
                return conn.execute(
                    "SELECT * FROM wetlab_assays ORDER BY recorded_at DESC"
                ).fetchdf()
            return pd.read_sql_query(
                "SELECT * FROM wetlab_assays ORDER BY recorded_at DESC", conn
            )
        finally:
            conn.close()


_HEALTHY_CELL_HINTS: Tuple[str, ...] = (
    "pbmc",
    "hacat",
    "hek293",
    "hek-293",
    "fibroblast",
    "normal",
    "healthy",
    "vero",
    "mrc-5",
    "mrc5",
    "raw264",
    "nhdf",
    "hff",
    "sana",
)


def _normalize_assay_type(raw_type: str, target_name: str = "") -> str:
    """Normaliza el tipo de ensayo experimental en formato largo."""
    t = (raw_type or "").strip().upper().replace("-", "_").replace(" ", "_")
    targ_low = (target_name or "").strip().lower()
    is_healthy_target = any(h in targ_low for h in _HEALTHY_CELL_HINTS)

    if any(k in t for k in ("HC50", "HEMO", "HRBC", "RBC", "ERYTHRO")):
        return "HC50"
    if any(k in t for k in ("CC50", "PBMC", "HEALTHY", "NORMAL", "CYTOTOX")):
        return "CC50_HEALTHY"
    if any(k in t for k in ("MIC", "MBC", "ANTIBACT", "ANTIMICROB", "AMP", "FUNG")):
        return "MIC"
    if any(k in t for k in ("IC50", "TUMOR", "CANCER", "ACP", "ANTITUMOR")):
        return "CC50_HEALTHY" if is_healthy_target else "IC50_TUMOR"
    if is_healthy_target:
        return "CC50_HEALTHY"
    if "rbc" in targ_low or "eritroc" in targ_low or "hemo" in targ_low:
        return "HC50"
    return "MIC"


def _geometric_mean(values: Sequence[float]) -> Optional[float]:
    pos = [float(v) for v in values if v is not None and float(v) > 0.0]
    if not pos:
        return None
    return round(float(math.exp(sum(math.log(v) for v in pos) / len(pos))), 3)


def _infer_category_from_assays(
    raw_cat: str,
    mic_um: Optional[float],
    ic50_um: Optional[float],
    hc50_um: Optional[float],
    cc50_healthy_um: Optional[float] = None,
) -> str:
    if raw_cat and raw_cat.strip():
        return normalize_activity_category(raw_cat)
    safety_vals = [v for v in (hc50_um, cc50_healthy_um) if v is not None and v > 0.0]
    if safety_vals and min(safety_vals) < 60.0:
        return "Hemolytic/Toxic"
    amp_active = mic_um is not None and mic_um <= 32.0
    acp_active = ic50_um is not None and ic50_um <= 32.0
    if amp_active and acp_active:
        return "Dual AMP+ACP"
    if acp_active:
        return "ACP"
    return "AMP"


def _parse_censored_value(raw_val: Any, mw_da: Optional[float] = None) -> Tuple[Optional[float], str, bool]:
    """Detecta operadores de censura ('>', '>=', '<', '<=') y convierte la magnitud a µM."""
    txt = "" if raw_val is None else str(raw_val).strip()
    op = "="
    if txt.startswith(">=") or txt.startswith(">") or txt.startswith("≥"):
        op = ">"
    elif txt.startswith("<=") or txt.startswith("<") or txt.startswith("≤"):
        op = "<"
    val_um = _safe_float(raw_val, mw_da=mw_da)
    return val_um, op, (op != "=")


def parse_wetlab_assay_csv(
    csv_text: str,
    default_batch_id: str = "DBTL-R1",
) -> Tuple[List[WetLabAssayRecord], List[str]]:
    """
    Parsea un archivo CSV de resultados experimentales *wet-lab* soportando dos formatos
    detectados automáticamente:
      1. **Formato Largo Multi-Blanco (recomendado para multi-cepa + PBMCs + hemólisis):**
         1 fila = 1 ensayo péptido × blanco con columnas `assay_type` (`MIC`, `IC50_TUMOR`,
         `CC50_HEALTHY`, `HC50`), `target_name` (ej. `E. coli`, `S. aureus`, `PBMCs`, `MCF-7`,
         `hRBC`), `value` y opcionalmente `unit` (`uM` o `ug/mL`).
      2. **Formato Ancho Resumen (1 fila por péptido):**
         Columnas `mic_um`, `ic50_um`, `cc50_healthy_um` (o `cc50_pbmcs_um`), `hc50_um`.
    En ambos formatos convierte rangos (`4-8 uM`), preserva operadores de censura (`>120 uM`,
    `<2 uM`) y calcula la masa molecular exacta con modificaciones para `µg/mL -> µM`.
    """
    records: List[WetLabAssayRecord] = []
    warnings: List[str] = []
    text = (csv_text or "").strip()
    if not text:
        return records, ["El archivo CSV está vacío."]

    # Detectar delimitador (, o ; o \t)
    sample = text[:2048]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        delimiter = dialect.delimiter
    except Exception:
        delimiter = ";" if sample.count(";") > sample.count(",") else ","

    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        return records, ["No se detectaron encabezados en el CSV."]

    from src.ingest_panel0 import load_monomer_dictionary, parse_modified_sequence_string

    m_dict = load_monomer_dictionary()

    norm_headers = {str(h).strip().lower().replace(" ", "_") for h in reader.fieldnames if h is not None}
    is_long_format = bool(
        norm_headers.intersection({"assay_type", "assay", "endpoint", "tipo_ensayo"})
        and norm_headers.intersection({"value", "value_um", "measured_value", "measurement", "result", "valor"})
    )

    def _pick(row_norm: Dict[str, str], keys: Sequence[str]) -> str:
        for k in keys:
            if k in row_norm and row_norm[k] is not None and str(row_norm[k]).strip() != "":
                return str(row_norm[k]).strip()
        return ""

    def _pick_assay(row_norm: Dict[str, str], keys: Sequence[str]) -> str:
        for k in keys:
            if k in row_norm and row_norm[k] is not None and str(row_norm[k]).strip() != "":
                val = str(row_norm[k]).strip()
                if k.endswith("_ug_ml") and "ml" not in val.lower() and "um" not in val.lower() and "µm" not in val.lower():
                    return f"{val} ug/mL"
                return val
        return ""

    for idx, raw_row in enumerate(reader, start=2):
        row_norm = {
            str(k).strip().lower().replace(" ", "_"): (v or "").strip()
            for k, v in raw_row.items()
            if k is not None
        }
        raw_seq = _pick(row_norm, ("raw_sequence", "sequence", "seq", "peptide_sequence"))
        if not raw_seq:
            warnings.append(f"Fila {idx}: secuencia vacía; omitida.")
            continue

        try:
            can_seq_parsed, chem_info = parse_modified_sequence_string(raw_seq, monomer_dict=m_dict)
            can_seq, mod_sig = _extract_sequence_and_mod_signature(raw_seq)
            if can_seq_parsed and len(can_seq_parsed) >= 5:
                can_seq = can_seq_parsed
            if chem_info.modification_signature:
                mod_sig = chem_info.modification_signature
            mw_da = (
                float(chem_info.exact_mw_atomic)
                if chem_info.exact_mw_atomic and chem_info.exact_mw_atomic > 0.0
                else compute_descriptors(can_seq, monomer_dict=m_dict).mw
            )
        except Exception:
            can_seq, mod_sig = _extract_sequence_and_mod_signature(raw_seq)
            mw_da = compute_descriptors(can_seq, monomer_dict=m_dict).mw if can_seq else 0.0

        if len(can_seq) < 5:
            warnings.append(f"Fila {idx}: secuencia canónica demasiado corta ('{raw_seq}'); omitida.")
            continue

        name = _pick(row_norm, ("name", "peptide_name", "peptide", "id")) or f"WetLab_{idx}"
        batch_id = _pick(row_norm, ("batch_id", "batch", "round", "ronda")) or default_batch_id
        campaign_id = _pick(row_norm, ("campaign_id", "campaign"))
        seed_id = _pick(row_norm, ("seed_id", "seed", "parent_seed"))
        round_str = _pick(row_norm, ("round_num", "round_number"))
        try:
            round_num = int(re.sub(r"[^0-9]", "", round_str)) if round_str else 0
        except ValueError:
            round_num = 0
        target_name = _pick(
            row_norm,
            ("target_name", "target", "organism", "target_organisms", "organisms", "cell_line", "strain", "blanco"),
        )
        raw_cat = _pick(row_norm, ("activity_category", "category", "activity"))
        notes = _pick(row_norm, ("notes", "assay_notes", "comments"))

        if is_long_format:
            raw_type = _pick(row_norm, ("assay_type", "assay", "endpoint", "tipo_ensayo"))
            raw_val = _pick(row_norm, ("value", "value_um", "measured_value", "measurement", "result", "valor"))
            unit_str = _pick(row_norm, ("unit", "units", "unidad"))
            if raw_val and unit_str and ("ml" not in raw_val.lower() and "um" not in raw_val.lower() and "µm" not in raw_val.lower()):
                raw_val = f"{raw_val} {unit_str}"

            val_um, val_op, is_cens = _parse_censored_value(raw_val, mw_da=mw_da)
            if val_um is None:
                warnings.append(f"Fila {idx} ('{name}' / '{target_name}'): valor numérico vacío o inválido; omitida.")
                continue

            a_type = _normalize_assay_type(raw_type, target_name=target_name)
            eff_target = target_name or {
                "MIC": "Microorganism",
                "IC50_TUMOR": "Tumor_Cell",
                "CC50_HEALTHY": "PBMCs/Healthy_Cell",
                "HC50": "hRBC",
            }.get(a_type, "General")

            mic_val = val_um if a_type == "MIC" else None
            ic50_val = val_um if a_type == "IC50_TUMOR" else None
            cc50_val = val_um if a_type == "CC50_HEALTHY" else None
            hc50_val = val_um if a_type == "HC50" else None

            cat = _infer_category_from_assays(raw_cat, mic_val, ic50_val, hc50_val, cc50_val)
            records.append(
                WetLabAssayRecord(
                    batch_id=batch_id,
                    name=name,
                    raw_sequence=raw_seq,
                    canonical_sequence=can_seq,
                    modification_signature=mod_sig,
                    assay_type=a_type,
                    target_name=eff_target,
                    measured_value_um=val_um,
                    reported_mic_um=mic_val,
                    reported_ic50_um=ic50_val,
                    reported_cc50_healthy_um=cc50_val,
                    reported_hc50_um=hc50_val,
                    target_organisms=eff_target,
                    activity_category=cat,
                    notes=notes,
                    value_operator=val_op,
                    is_censored=is_cens,
                    campaign_id=campaign_id,
                    round_num=round_num,
                    seed_id=seed_id,
                )
            )
        else:
            raw_mic_s = _pick_assay(row_norm, ("mic_um", "reported_mic_um", "mic", "mic_ug_ml"))
            raw_ic_s = _pick_assay(row_norm, ("ic50_um", "ic50_tumor_um", "reported_ic50_um", "ic50", "ic50_ug_ml"))
            raw_cc_s = _pick_assay(
                row_norm,
                ("cc50_healthy_um", "cc50_pbmcs_um", "pbmcs_cc50_um", "cc50_um", "cc50", "cc50_ug_ml"),
            )
            raw_hc_s = _pick_assay(row_norm, ("hc50_um", "reported_hc50_um", "hc50", "hc50_ug_ml"))

            mic_val, mic_op, mic_c = _parse_censored_value(raw_mic_s, mw_da=mw_da)
            ic50_val, ic_op, ic_c = _parse_censored_value(raw_ic_s, mw_da=mw_da)
            cc50_val, cc_op, cc_c = _parse_censored_value(raw_cc_s, mw_da=mw_da)
            hc50_val, hc_op, hc_c = _parse_censored_value(raw_hc_s, mw_da=mw_da)

            if mic_val is None and ic50_val is None and cc50_val is None and hc50_val is None:
                warnings.append(
                    f"Fila {idx} ('{raw_seq[:12]}...'): sin valores numéricos de MIC, IC50, CC50 ni HC50; importada solo con categoría."
                )

            primary_op = next((o for v, o in ((mic_val, mic_op), (ic50_val, ic_op), (hc50_val, hc_op), (cc50_val, cc_op)) if v is not None), "=")
            any_cens = bool(mic_c or ic_c or cc_c or hc_c)
            cat = _infer_category_from_assays(raw_cat, mic_val, ic50_val, hc50_val, cc50_val)
            records.append(
                WetLabAssayRecord(
                    batch_id=batch_id,
                    name=name,
                    raw_sequence=raw_seq,
                    canonical_sequence=can_seq,
                    modification_signature=mod_sig,
                    assay_type="WIDE_SUMMARY",
                    target_name=target_name or "WideSummary",
                    measured_value_um=mic_val or ic50_val or cc50_val or hc50_val,
                    reported_mic_um=mic_val,
                    reported_ic50_um=ic50_val,
                    reported_cc50_healthy_um=cc50_val,
                    reported_hc50_um=hc50_val,
                    target_organisms=target_name,
                    activity_category=cat,
                    notes=notes,
                    value_operator=primary_op,
                    is_censored=any_cens,
                    campaign_id=campaign_id,
                    round_num=round_num,
                    seed_id=seed_id,
                )
            )

    return records, warnings


def summarize_wetlab_by_peptide(df_log: pd.DataFrame) -> pd.DataFrame:
    """
    Consolida la bitácora multi-blanco (`wetlab_assays`) en una tabla resumen por péptido:
      - `GM-MIC (µM)`: media geométrica de todas las cepas antimicrobianas medidas.
      - `GM-IC50 Tumor (µM)`: media geométrica de líneas tumorales.
      - `CC50 Cél. Sanas / PBMCs (µM)`: mínimo (peor caso conservador) en células sanas.
      - `HC50 Hemólisis (µM)`: mínimo en eritrocitos humanos (hRBC).
      - `Techo Seguridad (µM)`: `min(HC50, CC50_PBMCs)`.
      - `SI Experimental`: `Techo Seguridad / min(GM-MIC, GM-IC50)`.
    """
    if df_log is None or df_log.empty:
        return pd.DataFrame()

    rows_out: List[Dict[str, Any]] = []
    grouped = df_log.groupby(["canonical_sequence", "modification_signature"], dropna=False)
    for (can_seq, mod_sig), grp in grouped:
        pep_name = str(grp["name"].dropna().iloc[0]) if not grp["name"].dropna().empty else str(can_seq)[:10]
        mic_vals: List[float] = []
        mic_targets: List[str] = []
        ic50_vals: List[float] = []
        ic50_targets: List[str] = []
        cc50_vals: List[float] = []
        cc50_targets: List[str] = []
        hc50_vals: List[float] = []

        for _, r in grp.iterrows():
            t_lbl = str(r.get("target_name") or r.get("target_organisms") or "").strip()
            m_v = _safe_float(r.get("reported_mic_um"))
            i_v = _safe_float(r.get("reported_ic50_um"))
            c_v = _safe_float(r.get("reported_cc50_healthy_um"))
            h_v = _safe_float(r.get("reported_hc50_um"))
            if m_v is not None and m_v > 0:
                mic_vals.append(m_v)
                if t_lbl:
                    mic_targets.append(f"{t_lbl} ({m_v:.1f})")
            if i_v is not None and i_v > 0:
                ic50_vals.append(i_v)
                if t_lbl:
                    ic50_targets.append(f"{t_lbl} ({i_v:.1f})")
            if c_v is not None and c_v > 0:
                cc50_vals.append(c_v)
                if t_lbl:
                    cc50_targets.append(f"{t_lbl} ({c_v:.1f})")
            if h_v is not None and h_v > 0:
                hc50_vals.append(h_v)

        gm_mic = _geometric_mean(mic_vals)
        gm_ic50 = _geometric_mean(ic50_vals)
        min_cc50 = round(min(cc50_vals), 2) if cc50_vals else None
        min_hc50 = round(min(hc50_vals), 2) if hc50_vals else None
        safety_vals = [v for v in (min_hc50, min_cc50) if v is not None]
        safety_ceil = round(min(safety_vals), 2) if safety_vals else None
        pot_vals = [v for v in (gm_mic, gm_ic50) if v is not None and v > 0]
        si_exp = round(safety_ceil / min(pot_vals), 2) if (safety_ceil is not None and pot_vals) else None

        rows_out.append(
            {
                "Péptido": pep_name,
                "Secuencia": str(can_seq),
                "Modificación": str(mod_sig or "CANONICAL"),
                "Nº Ensayos": int(len(grp)),
                "GM-MIC (µM)": gm_mic,
                "Perfil MIC (Cepas)": ", ".join(dict.fromkeys(mic_targets)) or "-",
                "GM-IC50 Tumor (µM)": gm_ic50,
                "Líneas Tumor": ", ".join(dict.fromkeys(ic50_targets)) or "-",
                "CC50 Sanas/PBMCs (µM)": min_cc50,
                "Células Sanas": ", ".join(dict.fromkeys(cc50_targets)) or "-",
                "HC50 Hemólisis (µM)": min_hc50,
                "Techo Seguridad (µM)": safety_ceil,
                "SI Experimental": si_exp,
            }
        )
    return pd.DataFrame(rows_out)


def ingest_wetlab_results_to_vault(
    assay_records: Sequence[WetLabAssayRecord],
    vault: PeptideVaultDB,
    assay_log_path: Path = DEFAULT_WETLAB_DB_PATH,
    retrain_suite: bool = False,
    model_path: Optional[Path] = None,
    engine: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Registra todas las mediciones individuales *wet-lab* (multi-cepa, líneas tumorales,
    PBMCs/células sanas y hemólisis) en `WetLabAssayLog`, consolida por péptido con media
    geométrica (`GM-MIC`, `GM-IC50`) y techo conservador de seguridad (`min(HC50, CC50_PBMCs)`),
    actualiza `PeptideVaultDB` y opcionalmente recalibra `ConformalPLMPredictorSuite`.
    """
    if not assay_records:
        return {
            "logged_count": 0,
            "consolidated_peptides": 0,
            "vault_inserted": 0,
            "vault_updated": 0,
            "suite_retrained": False,
            "suite_metadata": {},
        }

    log_db = WetLabAssayLog(db_path=assay_log_path)
    logged = log_db.log_records(assay_records)

    # Consolidar por péptido (secuencia canónica + firma de modificación) usando todo el historial del log
    # para ese péptido, evitando perder cepas previas al subir nuevos ensayos del mismo candidato.
    full_log_df = log_db.load_dataframe()
    touched_keys = {(r.canonical_sequence, r.modification_signature) for r in assay_records}
    batch_lookup = {(r.canonical_sequence, r.modification_signature): r for r in assay_records}

    db_entries = []
    for idx, (can_seq, mod_sig) in enumerate(sorted(touched_keys), start=1):
        ref_rec = batch_lookup[(can_seq, mod_sig)]
        sub_df = full_log_df[
            (full_log_df["canonical_sequence"] == can_seq)
            & (full_log_df["modification_signature"] == mod_sig)
        ]

        mic_vals: List[float] = []
        ic50_vals: List[float] = []
        cc50_vals: List[float] = []
        hc50_vals: List[float] = []
        mic_targs: List[str] = []
        ic50_targs: List[str] = []
        cc50_targs: List[str] = []

        for _, row_l in sub_df.iterrows():
            t_lbl = str(row_l.get("target_name") or row_l.get("target_organisms") or "").strip()
            mv = _safe_float(row_l.get("reported_mic_um"))
            iv = _safe_float(row_l.get("reported_ic50_um"))
            cv = _safe_float(row_l.get("reported_cc50_healthy_um"))
            hv = _safe_float(row_l.get("reported_hc50_um"))
            if mv is not None and mv > 0:
                mic_vals.append(mv)
                if t_lbl and t_lbl != "WideSummary":
                    mic_targs.append(t_lbl)
            if iv is not None and iv > 0:
                ic50_vals.append(iv)
                if t_lbl and t_lbl != "WideSummary":
                    ic50_targs.append(t_lbl)
            if cv is not None and cv > 0:
                cc50_vals.append(cv)
                if t_lbl and t_lbl != "WideSummary":
                    cc50_targs.append(f"{t_lbl}={cv:.1f}uM")
            if hv is not None and hv > 0:
                hc50_vals.append(hv)

        gm_mic = _geometric_mean(mic_vals)
        gm_ic50 = _geometric_mean(ic50_vals)
        min_cc50 = round(min(cc50_vals), 2) if cc50_vals else None
        min_hc50 = round(min(hc50_vals), 2) if hc50_vals else None
        safety_vals = [v for v in (min_hc50, min_cc50) if v is not None]
        safety_ceiling_um = round(min(safety_vals), 2) if safety_vals else None

        summary_parts: List[str] = []
        if mic_targs:
            uniq_m = list(dict.fromkeys(mic_targs))
            summary_parts.append(f"MIC({len(uniq_m)}): {', '.join(uniq_m[:5])}")
        if ic50_targs:
            uniq_i = list(dict.fromkeys(ic50_targs))
            summary_parts.append(f"IC50_Tumor({len(uniq_i)}): {', '.join(uniq_i[:4])}")
        if cc50_targs:
            summary_parts.append(f"CC50_Sanas: {', '.join(dict.fromkeys(cc50_targs))}")
        if min_hc50 is not None:
            summary_parts.append(f"HC50_hRBC={min_hc50:.1f}uM")
        target_summary = " | ".join(summary_parts) or (ref_rec.target_organisms or "Wet-Lab Assay")

        eff_cat = _infer_category_from_assays(
            raw_cat="" if len(sub_df) > 1 else ref_rec.activity_category,
            mic_um=gm_mic,
            ic50_um=gm_ic50,
            hc50_um=min_hc50,
            cc50_healthy_um=min_cc50,
        )

        db_id = f"WL-{ref_rec.batch_id}-{idx:03d}"
        entry = compute_entry_m1_descriptors(
            db_id=db_id,
            name=ref_rec.name,
            sequence=ref_rec.raw_sequence,
            source_db=f"WetLab_{ref_rec.batch_id}",
            activity_category=eff_cat,
            target_organisms=target_summary,
            reported_mic_um=gm_mic,
            reported_ic50_um=gm_ic50,
            reported_hc50_um=safety_ceiling_um,
            modification_signature=mod_sig,
        )
        db_entries.append(entry)

    count_before = vault.count_entries()
    total_upserted = int(vault.upsert_entries(db_entries))
    count_after = vault.count_entries()
    ins = max(0, count_after - count_before)
    upd = max(0, total_upserted - ins)

    retrained = False
    suite_meta: Dict[str, Any] = {}
    if retrain_suite:
        from src.ml_predictors_mod2 import get_or_train_conformal_suite

        suite = get_or_train_conformal_suite(
            vault=vault,
            model_path=model_path,
            engine=engine,
            force_retrain=True,
        )
        retrained = bool(suite.is_fitted)
        suite_meta = dict(suite.metadata)

    return {
        "logged_count": logged,
        "consolidated_peptides": len(db_entries),
        "vault_inserted": ins,
        "vault_updated": upd,
        "suite_retrained": retrained,
        "suite_metadata": suite_meta,
    }


def apply_wetlab_evidence_to_pool(
    pool_records: Sequence[PeptideRecord],
    assay_records: Sequence[WetLabAssayRecord],
    filter_cfg: Optional[FilterConfig] = None,
) -> int:
    """
    Reconcilia los ensayos *wet-lab* recién ingestados contra los candidatos equivalentes
    ya presentes en el `peptide_pool` activo. Preserva un snapshot previo (`prediction_snapshot_pre_wetlab`),
    actualiza métricas experimentales (`HC50`, `MIC`, `IC50`, `SI`) y recalcula deseabilidad y filtros.
    """
    if not pool_records or not assay_records:
        return 0

    from src.functional_mod2 import apply_viability_filters_to_pool

    cfg = filter_cfg or FilterConfig()
    mode = getattr(cfg, "targeting_mode", "MIXED_DUAL")

    grouped: Dict[Tuple[str, str], List[WetLabAssayRecord]] = {}
    by_seq_only: Dict[str, List[WetLabAssayRecord]] = {}
    for ar in assay_records:
        c_seq = (ar.canonical_sequence or "").strip().upper()
        if not c_seq:
            continue
        m_sig = (ar.modification_signature or "CANONICAL").strip()
        grouped.setdefault((c_seq, m_sig), []).append(ar)
        if m_sig == "CANONICAL":
            by_seq_only.setdefault(c_seq, []).append(ar)

    updated = 0
    touched_records: List[PeptideRecord] = []
    for rec in pool_records:
        c_seq = (rec.canonical_sequence or "").strip().upper()
        m_sig = (rec.chem_info.modification_signature or "CANONICAL").strip()
        matched = grouped.get((c_seq, m_sig))
        if not matched and m_sig == "CANONICAL":
            matched = by_seq_only.get(c_seq)
        if not matched:
            continue

        if rec.functional.prediction_snapshot_pre_wetlab is None:
            rec.functional.prediction_snapshot_pre_wetlab = {
                "acp_score": rec.functional.acp_score,
                "amp_ensemble_prob": rec.functional.amp_ensemble_prob,
                "hc50_um": rec.functional.hc50_um,
                "estimated_mic_um": rec.functional.estimated_mic_um,
                "estimated_ic50_um": rec.functional.estimated_ic50_um,
                "desirability_score": rec.functional.desirability_score,
                "selectivity_index": rec.functional.selectivity_index,
                "channel_predictions": dict(rec.functional.channel_predictions),
            }

        mic_vals = [float(a.reported_mic_um) for a in matched if a.reported_mic_um and a.reported_mic_um > 0]
        ic50_vals = [float(a.reported_ic50_um) for a in matched if a.reported_ic50_um and a.reported_ic50_um > 0]
        cc50_vals = [float(a.reported_cc50_healthy_um) for a in matched if a.reported_cc50_healthy_um and a.reported_cc50_healthy_um > 0]
        hc50_vals = [float(a.reported_hc50_um) for a in matched if a.reported_hc50_um and a.reported_hc50_um > 0]

        gm_mic_raw = _geometric_mean(mic_vals)
        gm_ic50_raw = _geometric_mean(ic50_vals)
        gm_mic = round(float(gm_mic_raw), 3) if gm_mic_raw is not None else None
        gm_ic50 = round(float(gm_ic50_raw), 3) if gm_ic50_raw is not None else None
        min_cc50 = round(min(cc50_vals), 2) if cc50_vals else None
        min_hc50 = round(min(hc50_vals), 2) if hc50_vals else None
        safety_candidates = [v for v in (min_hc50, min_cc50) if v is not None]
        safety_ceil = round(min(safety_candidates), 2) if safety_candidates else None

        rec.functional.experimental_reference = {
            "source": "WetLab",
            "batch_id": matched[-1].batch_id,
            "n_assays": len(matched),
            "gm_mic_um": gm_mic,
            "gm_ic50_um": gm_ic50,
            "hc50_um": min_hc50,
            "cc50_healthy_um": min_cc50,
            "safety_ceiling_um": safety_ceil,
        }
        rec.functional.is_experimental_ref = True
        if safety_ceil is not None:
            rec.functional.hc50_um = round(float(safety_ceil), 1)
        if gm_mic is not None and gm_mic > 0:
            rec.functional.estimated_mic_um = round(float(gm_mic), 2)
        if gm_ic50 is not None and gm_ic50 > 0:
            rec.functional.estimated_ic50_um = round(float(gm_ic50), 2)

        eff_pot = (
            rec.functional.estimated_mic_um
            if mode == "AMP_FOCUSED"
            else (
                rec.functional.estimated_ic50_um
                if mode == "ACP_FOCUSED"
                else min(rec.functional.estimated_mic_um, rec.functional.estimated_ic50_um)
            )
        )
        if eff_pot > 0:
            rec.functional.selectivity_index = round(float(rec.functional.hc50_um / eff_pot), 2)
        touched_records.append(rec)
        updated += 1

    if touched_records:
        apply_viability_filters_to_pool(touched_records, filter_cfg=cfg)
    return updated


def generate_wetlab_assay_template_csv(
    records: Sequence[PeptideRecord],
    batch_id: str = "DBTL-R1",
    template_format: str = "wide",
    mic_targets: Sequence[str] = ("E. coli ATCC 25922", "S. aureus ATCC 29213", "P. aeruginosa PAO1"),
    tumor_targets: Sequence[str] = ("MCF-7",),
    healthy_targets: Sequence[str] = ("PBMCs",),
) -> str:
    """
    Genera una plantilla CSV descargable lista para laboratorio húmedo:
      - `template_format="long"` (multi-cepa + PBMCs + hemólisis): 1 fila por ensayo péptido × blanco.
      - `template_format="wide"` (resumen 1 fila por péptido): incluye `mic_um`, `ic50_um`,
        `cc50_healthy_um` y `hc50_um`.
    """
    buf = io.StringIO()
    writer = csv.writer(buf)
    if template_format.strip().lower() == "long":
        writer.writerow(
            [
                "batch_id",
                "name",
                "raw_sequence",
                "assay_type",
                "target_name",
                "value",
                "unit",
                "notes",
            ]
        )
        for r in records:
            seq_str = r.raw_sequence or r.canonical_sequence
            for org in mic_targets:
                writer.writerow([batch_id, r.name, seq_str, "MIC", org, "", "uM", "Microdilución en caldo"])
            for cell in tumor_targets:
                writer.writerow([batch_id, r.name, seq_str, "IC50_TUMOR", cell, "", "uM", "Viabilidad celular tumoral"])
            for hcell in healthy_targets:
                writer.writerow([batch_id, r.name, seq_str, "CC50_HEALTHY", hcell, "", "uM", "Citotoxicidad células sanas"])
            writer.writerow([batch_id, r.name, seq_str, "HC50", "hRBC", "", "uM", "Hemólisis eritrocitos humanos"])
        return buf.getvalue()

    writer.writerow(
        [
            "batch_id",
            "name",
            "raw_sequence",
            "canonical_sequence",
            "mic_um",
            "ic50_um",
            "cc50_healthy_um",
            "hc50_um",
            "target_organisms",
            "activity_category",
            "notes",
        ]
    )
    for r in records:
        writer.writerow(
            [
                batch_id,
                r.name,
                r.raw_sequence or r.canonical_sequence,
                r.canonical_sequence,
                "",
                "",
                "",
                "",
                "E. coli / S. aureus / MCF-7 / PBMCs / hRBC",
                "",
                f"Pred ACP={r.functional.acp_score:.2f} | HC50={r.functional.hc50_um:.1f} uM | AD={r.functional.ad_status}",
            ]
        )
    return buf.getvalue()


def rank_candidates_active_learning(
    records: Sequence[PeptideRecord],
    batch_size: int = 5,
    strategy: str = "balanced",
    targeting_mode: str = "MIXED_DUAL",
    engine: Optional[Any] = None,
) -> List[ActiveLearningCandidate]:
    """
    Prioriza candidatos del pool activo para síntesis experimental *wet-lab* mediante
    Active Learning multiobjetivo:
      - Explotación: deseabilidad conservadora (LCB/UCB si existe evaluación PLM+Conformal)
        o deseabilidad estándar D + bonificación de viabilidad/desarrollabilidad.
      - Incertidumbre epistémica: ancho normalizado de los intervalos Conformales 90%
        (`ACP`, `AMP`, `HC50`).
      - Guardia AD: penaliza candidatos `Out-of-Domain` para impedir desperdicio en alucinaciones.
      - Diversidad de lote (MaxMin greedy): selecciona `batch_size` candidatos diversos en
        espacio de embeddings PLM o descriptores M1 estandarizados.
    """
    valid = [r for r in records if r.canonical_sequence]
    if not valid:
        return []

    cfg = AL_STRATEGIES.get(strategy, AL_STRATEGIES["balanced"])
    w_exp = float(cfg["w_exploit"])
    w_unc = float(cfg["w_uncert"])
    ood_w = float(cfg["ood_weight"])

    scored: List[ActiveLearningCandidate] = []
    for r in valid:
        f = r.functional
        has_conformal = bool(f.plm_model_id) and (f.acp_ci_high > f.acp_ci_low or f.hc50_ci_high > f.hc50_ci_low)

        if has_conformal and f.conservative_desirability > 0:
            base_d = float(0.65 * f.desirability_score + 0.35 * f.conservative_desirability)
        else:
            base_d = float(f.desirability_score)
        dev = r.developability
        dev_mult = 1.0
        if not dev.developability_pass:
            dev_mult *= 0.84
        if dev.max_aggregation_window > 1.0:
            dev_mult *= 0.88
        if dev.solubility_score < 0.30:
            dev_mult *= 0.90
        if dev.spps_difficulty_score > 60.0:
            dev_mult *= 0.88

        struct_mult = 1.0
        has_real_3d = r.helical.structure_3d_is_fallback is False
        if has_real_3d:
            if r.helical.mean_plddt_3d is not None and r.helical.mean_plddt_3d < 65.0:
                struct_mult *= 0.82
            if r.helical.helix_content_3d_pct is not None and r.helical.helix_content_3d_pct < 35.0:
                struct_mult *= 0.85

        viab_bonus = 0.08 if f.passes_exclusion_filters else -0.05
        exploit = float(np.clip(base_d * dev_mult * struct_mult + viab_bonus, 0.0, 1.0))

        disagree_term = 0.25 * min(1.0, float(f.epistemic_disagreement) * 2.5)
        if has_conformal:
            w_acp = max(0.0, (f.acp_ci_high - f.acp_ci_low) / 3.0)
            w_amp = max(0.0, f.amp_ci_high - f.amp_ci_low)
            w_hc = max(0.0, (f.hc50_ci_high - f.hc50_ci_low) / 250.0)
            if targeting_mode == "AMP_FOCUSED":
                base_u = 0.50 * w_amp + 0.35 * w_hc + 0.15 * w_acp
            elif targeting_mode == "ACP_FOCUSED":
                base_u = 0.50 * w_acp + 0.35 * w_hc + 0.15 * w_amp
            else:
                base_u = 0.35 * w_acp + 0.35 * w_amp + 0.30 * w_hc
            uncert = float(np.clip(0.80 * base_u + disagree_term, 0.0, 1.0))
        else:
            # Incertidumbre proxy cuando aún no se ejecutó Conformal (desacuerdo entre predictores redundantes)
            acp_spread = float(
                np.std([f.anticp2_prob, f.mlacp2_prob, f.xdeep_acpep_prob, f.acp_bc_prob, f.ennaact_prob])
            )
            amp_spread = float(
                np.std([f.amp_probability, f.macrel_amp_prob, f.ampeppy_prob, f.campr4_prob, f.dbaasp_pga_prob])
            )
            uncert = float(np.clip(2.2 * (acp_spread + amp_spread) + disagree_term, 0.05, 0.95))

        ad_stat = str(f.ad_status or "Not Evaluated")
        if ad_stat == "In-Domain":
            ad_mult = 1.00
        elif ad_stat == "Borderline":
            ad_mult = 0.96
        elif ad_stat == "Out-of-Domain":
            ad_mult = ood_w
        else:
            ad_mult = 0.90

        acq = float(np.clip((w_exp * exploit + w_unc * uncert) * ad_mult, 0.0, 1.0))

        reasons = [
            f"Explotación={exploit:.2f}",
            f"Incertidumbre={uncert:.2f}",
            f"AD={ad_stat}",
            "Dev=OK" if dev.developability_pass else "Dev=Alerta",
            (
                f"3D=pLDDT {r.helical.mean_plddt_3d:.0f}"
                if (has_real_3d and r.helical.mean_plddt_3d is not None)
                else "3D=Pendiente"
            ),
        ]
        if not has_conformal:
            reasons.append("Sin Conformal (usar Módulo 2 PLM para mayor precisión)")

        scored.append(
            ActiveLearningCandidate(
                record_id=r.id,
                name=r.name,
                sequence=r.canonical_sequence,
                generation=r.generation,
                exploit_score=round(exploit, 4),
                uncertainty_score=round(uncert, 4),
                ad_status=ad_stat,
                ad_distance=round(float(f.ad_distance), 4),
                acquisition_score=round(acq, 4),
                rationale=" | ".join(reasons),
            )
        )

    # Representación vectorial para selección diversa MaxMin
    feat_mat = None
    if engine is not None:
        try:
            emb, _ = engine.embed_sequences([r.canonical_sequence for r in valid])
            feat_mat = emb
        except Exception:
            feat_mat = None

    if feat_mat is None:
        raw_feats = np.array(
            [
                [
                    r.descriptors.net_charge_ph7_4,
                    r.helical.mu_h,
                    r.descriptors.hydrophobic_ratio,
                    r.descriptors.aliphatic_index,
                    r.descriptors.boman_index,
                    r.descriptors.length,
                ]
                for r in valid
            ],
            dtype=float,
        )
        if len(valid) >= 2:
            feat_mat = StandardScaler().fit_transform(raw_feats)
        else:
            feat_mat = raw_feats

    # Matriz de distancias euclidianas normalizadas en [0, 1]
    n = len(valid)
    diffs = feat_mat[:, None, :] - feat_mat[None, :, :]
    dist_mat = np.linalg.norm(diffs, axis=-1)
    max_d = float(np.max(dist_mat)) if float(np.max(dist_mat)) > 1e-6 else 1.0
    dist_norm = dist_mat / max_d

    k_select = min(max(1, int(batch_size)), n)
    remaining = set(range(n))
    selected_idxs: List[int] = []

    for rank_pos in range(1, k_select + 1):
        best_i = -1
        best_val = -1.0
        best_div = 1.0
        for i in remaining:
            if not selected_idxs:
                div_gain = 1.0
            else:
                div_gain = float(min(dist_norm[i, j] for j in selected_idxs))
            combined = scored[i].acquisition_score * (0.65 + 0.35 * div_gain)
            if combined > best_val:
                best_val = combined
                best_i = i
                best_div = div_gain
        if best_i >= 0:
            remaining.remove(best_i)
            selected_idxs.append(best_i)
            scored[best_i].selected_for_batch = True
            scored[best_i].batch_rank = rank_pos
            scored[best_i].diversity_gain = round(float(best_div), 3)

    # Ordenar: primero lote seleccionado por batch_rank, luego el resto por acquisition_score
    scored.sort(
        key=lambda c: (
            0 if c.selected_for_batch else 1,
            c.batch_rank if c.batch_rank is not None else 9999,
            -c.acquisition_score,
        )
    )
    return scored


def suggest_bayesian_descriptor_targets(
    vault_df: pd.DataFrame,
    targeting_mode: str = "MIXED_DUAL",
    n_trials: int = 60,
    n_suggestions: int = 5,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Optimización Bayesiana Multiobjetivo (`Optuna` `NSGAIISampler`) sobre un modelo
    sustituto entrenado con la evidencia experimental acumulada en `PeptideVaultDB`
    (incluyendo rondas *wet-lab* ingresadas).

    Maximiza simultáneamente:
      1. Potencia experimental esperada (derivada de MIC/IC50 y categoría según `targeting_mode`).
      2. Seguridad eritrocitaria esperada (`HC50` en µM).
      3. Soporte de Dominio de Aplicabilidad (proximidad a registros experimentales reales).
    """
    cols = [c for c in BAYESIAN_TARGET_FEATURES if c in vault_df.columns]
    if vault_df.empty or len(vault_df) < 8 or len(cols) < 3:
        return {
            "suggestions": [],
            "optimizer_backend": "Sin suficientes registros experimentales (n < 8)",
            "n_experimental_rows": len(vault_df),
            "n_wetlab_rows": 0,
        }

    X_raw = vault_df[cols].fillna(0.0).to_numpy(dtype=float)
    y_pot = np.zeros(len(vault_df), dtype=float)
    y_hc50 = np.full(len(vault_df), np.nan, dtype=float)
    hc50_mask = np.zeros(len(vault_df), dtype=bool)
    n_wetlab = 0

    for i, (_, row) in enumerate(vault_df.iterrows()):
        src = str(row.get("source_db", ""))
        if src.lower().startswith("wetlab"):
            n_wetlab += 1
        cat = str(row.get("activity_category", "AMP"))
        mic = _safe_float(row.get("reported_mic_um"))
        ic50 = _safe_float(row.get("reported_ic50_um"))
        hc50 = _safe_float(row.get("reported_hc50_um"))

        if targeting_mode == "AMP_FOCUSED":
            base_p = {"Dual AMP+ACP": 0.90, "AMP": 0.92, "ACP": 0.45, "Hemolytic/Toxic": 0.10}.get(cat, 0.50)
            if mic is not None:
                base_p = float(np.clip(1.0 - math.log1p(mic) / 4.8, 0.05, 0.99))
        elif targeting_mode == "ACP_FOCUSED":
            base_p = {"Dual AMP+ACP": 0.90, "ACP": 0.92, "AMP": 0.45, "Hemolytic/Toxic": 0.10}.get(cat, 0.50)
            if ic50 is not None:
                base_p = float(np.clip(1.0 - math.log1p(ic50) / 5.0, 0.05, 0.99))
        else:
            base_p = {"Dual AMP+ACP": 0.94, "ACP": 0.80, "AMP": 0.72, "Hemolytic/Toxic": 0.10}.get(cat, 0.50)
            vals = []
            if mic is not None:
                vals.append(float(np.clip(1.0 - math.log1p(mic) / 4.8, 0.05, 0.99)))
            if ic50 is not None:
                vals.append(float(np.clip(1.0 - math.log1p(ic50) / 5.0, 0.05, 0.99)))
            if vals:
                base_p = float(0.40 * base_p + 0.60 * float(np.mean(vals)))

        y_pot[i] = base_p
        if hc50 is not None and hc50 > 0:
            y_hc50[i] = float(np.clip(hc50, 10.0, 420.0))
            hc50_mask[i] = True
        elif cat == "Hemolytic/Toxic":
            y_hc50[i] = 35.0
            hc50_mask[i] = True

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Dar más peso a ensayos WetLab reales del propio laboratorio en el ajuste sustituto
    sample_weights = np.array(
        [5.0 if str(s).lower().startswith("wetlab") else 1.0 for s in vault_df["source_db"]],
        dtype=float,
    )

    rf_pot = RandomForestRegressor(n_estimators=60, max_depth=6, random_state=random_seed)
    rf_pot.fit(X_scaled, y_pot, sample_weight=sample_weights)

    rf_hc: Optional[RandomForestRegressor] = None
    if int(np.sum(hc50_mask)) >= 6:
        rf_hc = RandomForestRegressor(n_estimators=60, max_depth=6, random_state=random_seed)
        rf_hc.fit(
            X_scaled[hc50_mask],
            np.log1p(y_hc50[hc50_mask]),
            sample_weight=sample_weights[hc50_mask],
        )

    nn_ad = NearestNeighbors(n_neighbors=min(5, len(X_scaled)), metric="euclidean")
    nn_ad.fit(X_scaled)
    self_d, _ = nn_ad.kneighbors(X_scaled, n_neighbors=min(4, len(X_scaled)))
    ref_d = float(np.percentile(self_d[:, -1], 80)) if self_d.shape[1] > 1 else 2.0

    # Límites empíricos [p05, p95] para buscar estrictamente dentro de la física observada
    bounds: Dict[str, Tuple[float, float]] = {}
    for j, c in enumerate(cols):
        lo = float(np.percentile(X_raw[:, j], 5))
        hi = float(np.percentile(X_raw[:, j], 95))
        if hi <= lo + 1e-4:
            hi = lo + 0.5
        bounds[c] = (lo, hi)

    def _eval_vec(vec_dict: Dict[str, float]) -> Tuple[float, float, float]:
        x_arr = np.array([[vec_dict[c] for c in cols]], dtype=float)
        x_s = scaler.transform(x_arr)
        pot = float(np.clip(rf_pot.predict(x_s)[0], 0.0, 1.0))
        if rf_hc is not None:
            hc = float(np.clip(math.expm1(float(rf_hc.predict(x_s)[0])), 10.0, 420.0))
        else:
            # Respaldo biofísico sin etiquetas sintéticas cuando no hay suficientes HC50 medidos
            hr_v = float(vec_dict.get("hydrophobic_ratio", 0.44))
            bom_v = float(vec_dict.get("boman_index", 0.2))
            hc = float(np.clip(240.0 - 420.0 * max(-0.08, hr_v - 0.40) + min(40.0, bom_v * 35.0), 15.0, 350.0))
        dists, _ = nn_ad.kneighbors(x_s, n_neighbors=min(3, len(X_scaled)))
        mean_d = float(np.mean(dists))
        ad_supp = float(np.clip(1.0 - mean_d / max(1.0, 2.0 * ref_d), 0.0, 1.0))
        return pot, hc, ad_supp

    pareto_items: List[Tuple[Dict[str, float], float, float, float]] = []
    if HAS_OPTUNA:
        sampler = optuna.samplers.NSGAIISampler(seed=random_seed)
        study = optuna.create_study(
            directions=["maximize", "maximize", "maximize"],
            sampler=sampler,
        )

        def _objective(trial: Any) -> Tuple[float, float, float]:
            cand = {
                c: trial.suggest_float(c, bounds[c][0], bounds[c][1])
                for c in cols
            }
            return _eval_vec(cand)

        study.optimize(_objective, n_trials=max(20, int(n_trials)), show_progress_bar=False)
        for tr in study.best_trials:
            pot, hc, ad_s = (float(tr.values[0]), float(tr.values[1]), float(tr.values[2]))
            pareto_items.append((dict(tr.params), pot, hc, ad_s))
        backend_label = f"Optuna NSGAIISampler ({len(study.trials)} ensayos, {n_wetlab} registros wet-lab)"
    else:
        rng = np.random.default_rng(random_seed)
        for _ in range(max(30, int(n_trials))):
            cand = {c: float(rng.uniform(bounds[c][0], bounds[c][1])) for c in cols}
            pot, hc, ad_s = _eval_vec(cand)
            pareto_items.append((cand, pot, hc, ad_s))
        backend_label = f"Búsqueda Aleatoria Sustituta ({n_trials} muestras; Optuna no instalado)"

    # Ordenar por puntaje multiobjetivo combinado y deduplicar puntos cercanos
    pareto_items.sort(
        key=lambda item: -(0.45 * item[1] + 0.35 * min(1.0, item[2] / 250.0) + 0.20 * item[3])
    )
    suggestions: List[BayesianTargetSuggestion] = []
    chosen_scaled: List[np.ndarray] = []

    for params, pot, hc, ad_s in pareto_items:
        x_s = scaler.transform(np.array([[params[c] for c in cols]], dtype=float))[0]
        if any(float(np.linalg.norm(x_s - prev)) < 0.45 for prev in chosen_scaled):
            continue
        chosen_scaled.append(x_s)
        rounded = {c: round(float(params[c]), 3) for c in cols}
        idx_s = len(suggestions) + 1
        suggestions.append(
            BayesianTargetSuggestion(
                suggestion_id=f"BO-{idx_s:02d}",
                predicted_potency=round(pot, 3),
                predicted_hc50_um=round(hc, 1),
                ad_support_score=round(ad_s, 3),
                target_descriptors=rounded,
                rationale=(
                    f"Óptimo Pareto Bayesiano [{targeting_mode}]: Potencia={pot:.2f}, "
                    f"HC50~{hc:.0f} µM, Soporte AD={ad_s:.2f} | "
                    f"Carga={rounded.get('net_charge_ph7_4', 0.0):+.2f}, μH={rounded.get('mu_h', 0.0):.2f}, "
                    f"HR={rounded.get('hydrophobic_ratio', 0.0):.2f}."
                ),
            )
        )
        if len(suggestions) >= n_suggestions:
            break

    return {
        "suggestions": suggestions,
        "optimizer_backend": backend_label,
        "n_experimental_rows": len(vault_df),
        "n_wetlab_rows": n_wetlab,
    }


def plot_active_learning_pareto(
    candidates: Sequence[ActiveLearningCandidate],
) -> go.Figure:
    """
    Visualiza el balance Explotación (LCB) vs. Incertidumbre Epistémica (Ancho Conformal)
    destacando el lote diverso seleccionado para síntesis *wet-lab*.
    """
    fig = go.Figure()
    if not candidates:
        return fig

    ad_colors = {
        "In-Domain": "#10B981",
        "Borderline": "#F59E0B",
        "Out-of-Domain": "#EF4444",
        "Not Evaluated": "#94A3B8",
    }

    non_sel = [c for c in candidates if not c.selected_for_batch]
    sel = [c for c in candidates if c.selected_for_batch]

    if non_sel:
        fig.add_trace(
            go.Scatter(
                x=[c.exploit_score for c in non_sel],
                y=[c.uncertainty_score for c in non_sel],
                mode="markers",
                name="Pool Restante",
                marker=dict(
                    size=10,
                    color=[ad_colors.get(c.ad_status, "#94A3B8") for c in non_sel],
                    opacity=0.68,
                    line=dict(color="#0F172A", width=1),
                ),
                text=[c.name for c in non_sel],
                customdata=[[c.ad_status, c.acquisition_score] for c in non_sel],
                hovertemplate=(
                    "<b>%{text}</b><br>Explotación: %{x:.3f}<br>Incertidumbre: %{y:.3f}<br>"
                    "AD: %{customdata[0]} | Adquisición: %{customdata[1]:.3f}<extra></extra>"
                ),
            )
        )

    if sel:
        fig.add_trace(
            go.Scatter(
                x=[c.exploit_score for c in sel],
                y=[c.uncertainty_score for c in sel],
                mode="markers+text",
                name=f"🧪 Lote Seleccionado Wet-Lab ({len(sel)})",
                text=[f"#{c.batch_rank} {c.name}" for c in sel],
                textposition="top center",
                textfont=dict(size=11, color="#38BDF8"),
                marker=dict(
                    symbol="star",
                    size=18,
                    color=[ad_colors.get(c.ad_status, "#38BDF8") for c in sel],
                    line=dict(color="#FFFFFF", width=2.0),
                ),
                customdata=[[c.ad_status, c.acquisition_score, c.diversity_gain] for c in sel],
                hovertemplate=(
                    "<b>🧪 %{text}</b><br>Explotación: %{x:.3f}<br>Incertidumbre: %{y:.3f}<br>"
                    "AD: %{customdata[0]} | Adquisición: %{customdata[1]:.3f} | Diversidad: %{customdata[2]:.2f}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(
            text="Active Learning DBTL: Explotación Conservadora (LCB) vs. Incertidumbre Epistémica (Conformal)",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis=dict(title="Explotación Conservadora (Deseabilidad LCB)", range=[-0.02, 1.05]),
        yaxis=dict(title="Incertidumbre Epistémica (Ancho Conformal 90%)", range=[-0.02, 1.05]),
        template="plotly_dark",
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=80, b=40),
    )
    return fig
