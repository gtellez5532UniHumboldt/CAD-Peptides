"""Almacén persistente DuckDB/SQLite para bitácoras experimentales wet-lab DBTL."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from src.storage.migrations import Migration, apply_migrations, safe_add_columns

try:
    import duckdb

    HAS_DUCKDB = True
except ImportError:
    duckdb = None
    HAS_DUCKDB = False

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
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
    assay_type: str = "WIDE_SUMMARY"
    target_name: str = ""
    measured_value_um: Optional[float] = None
    target_organisms: str = ""
    activity_category: str = "AMP"
    notes: str = ""
    recorded_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )
    value_operator: str = "="
    is_censored: bool = False
    campaign_id: str = ""
    round_num: int = 0
    seed_id: str = ""
    endpoint_operators: Dict[str, str] = field(default_factory=dict)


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


_WETLAB_EXTRA_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("assay_type", "TEXT"),
    ("target_name", "TEXT"),
    ("measured_value_um", "DOUBLE"),
    ("reported_cc50_healthy_um", "DOUBLE"),
    ("value_operator", "TEXT"),
    ("is_censored", "BOOLEAN"),
    ("campaign_id", "TEXT"),
    ("round_num", "INTEGER"),
    ("seed_id", "TEXT"),
)


def _apply_wetlab_v1(conn: Any, is_duckdb: bool) -> None:
    _ = is_duckdb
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


def _apply_wetlab_v2(conn: Any, is_duckdb: bool) -> None:
    safe_add_columns(
        conn,
        "wetlab_assays",
        _WETLAB_EXTRA_COLUMNS,
        is_duckdb=is_duckdb,
        allowed_tables=("wetlab_assays",),
    )


_WETLAB_MIGRATIONS: Tuple[Migration, ...] = (
    Migration(version=1, name="create_wetlab_assays_table", apply=_apply_wetlab_v1),
    Migration(version=2, name="add_multitarget_censoring_and_campaign_cols", apply=_apply_wetlab_v2),
)


class WetLabAssayLog:
    """Bitácora persistente en DuckDB de ensayos *wet-lab* por ronda DBTL."""

    def __init__(self, db_path: Path = DEFAULT_WETLAB_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> Any:
        if HAS_DUCKDB and duckdb is not None:
            return duckdb.connect(str(self.db_path))
        import sqlite3

        return sqlite3.connect(str(self.db_path.with_suffix(".sqlite")))

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            apply_migrations(conn, _WETLAB_MIGRATIONS, is_duckdb=HAS_DUCKDB)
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
                return conn.execute("SELECT * FROM wetlab_assays ORDER BY recorded_at DESC").fetchdf()
            return pd.read_sql_query("SELECT * FROM wetlab_assays ORDER BY recorded_at DESC", conn)
        finally:
            conn.close()
