"""
Almacén analítico local (DuckDB / SQLite3 WAL) y precálculo de descriptores M1 para secuencias de referencia.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.constants import CLEAN_AA_SET
from src.descriptors_mod1 import compute_descriptors, compute_helical_vector
from src.models import DatabasePeptideEntry
from src.storage.migrations import (
    Migration,
    apply_migrations,
    build_in_placeholders,
    safe_add_columns,
    validate_sql_identifier,
)

logger = logging.getLogger(__name__)

# Intentar importar duckdb opcional; fallback transparente a sqlite3
try:
    import duckdb

    HAS_DUCKDB = True
except Exception:
    duckdb = None
    HAS_DUCKDB = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DBS_RAW_DIR = PROJECT_ROOT / "data" / "dbs_raw"
DEFAULT_DUCKDB_PATH = PROJECT_ROOT / "data" / "peptide_vault.duckdb"
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "data" / "peptide_vault.sqlite"

# Descriptores del Módulo 1 almacenados en la base de datos y usados para k-NN / UMAP / SOM
DB_DESCRIPTOR_COLUMNS: List[str] = [
    "length",
    "mw",
    "net_charge_ph7_4",
    "charge_density",
    "pi",
    "mu_h",
    "phi_apolar_deg",
    "phi_polar_deg",
    "hydrophobic_ratio",
    "aliphatic_index",
    "boman_index",
    "gravy",
    "hydrophobicity_eisenberg",
    "instability_index",
    "aromaticity",
    "flexibility_avg",
    "shannon_entropy",
    "helix_propensity_pct",
    "half_life_min",
]

DEFAULT_KNN_FEATURES: List[str] = [
    "net_charge_ph7_4",
    "mu_h",
    "hydrophobic_ratio",
    "aliphatic_index",
    "boman_index",
    "gravy",
    "helix_propensity_pct",
    "aromaticity",
]

ACTIVITY_CATEGORY_COLORS: Dict[str, str] = {
    "Dual AMP+ACP": "#10B981",
    "ACP": "#8B5CF6",
    "AMP": "#3B82F6",
    "Hemolytic/Toxic": "#EF4444",
}

_VAULT_COLUMNS: Tuple[str, ...] = (
    "entry_key",
    "sequence",
    "modification_signature",
    "db_id",
    "name",
    "source_db",
    "activity_category",
    "target_organisms",
    "reported_mic_um",
    "reported_ic50_um",
    "reported_hc50_um",
    "length",
    "mw",
    "net_charge_ph7_4",
    "charge_density",
    "pi",
    "mu_h",
    "phi_apolar_deg",
    "phi_polar_deg",
    "hydrophobic_ratio",
    "aliphatic_index",
    "boman_index",
    "gravy",
    "hydrophobicity_eisenberg",
    "instability_index",
    "aromaticity",
    "flexibility_avg",
    "shannon_entropy",
    "helix_propensity_pct",
    "half_life_min",
)


def _clean_canonical_sequence(seq: str) -> str:
    """Filtra una secuencia dejando únicamente los 20 aminoácidos canónicos en mayúsculas."""
    if not seq:
        return ""
    return "".join([ch for ch in seq.strip().upper() if ch in CLEAN_AA_SET])


def _extract_sequence_and_mod_signature(raw_seq: str) -> Tuple[str, str]:
    """
    Extrae el esqueleto canónico y una firma determinista de modificaciones si la secuencia
    contiene extremos (Ac-, -NH2) o corchetes ([Orn], [dK], etc.).
    """
    if not raw_seq:
        return "", "CANONICAL"
    text = raw_seq.strip()
    has_mods = ("-" in text) or ("[" in text) or ("{" in text)
    if has_mods:
        try:
            from src.ingest_panel0 import parse_modified_sequence_string

            can_seq, chem_info = parse_modified_sequence_string(text, input_format="AUTO")
            if can_seq:
                return can_seq, chem_info.modification_signature or "CANONICAL"
        except Exception:
            logger.debug("Fallback to canonical sequence extraction for %r", text, exc_info=True)
    return _clean_canonical_sequence(text), "CANONICAL"


def normalize_activity_category(raw_cat: str) -> str:
    """Normaliza la etiqueta de actividad reportada en una de las 4 categorías estándar."""
    if not raw_cat:
        return "AMP"
    text = raw_cat.strip().upper()
    negated_tox = any(
        neg in text
        for neg in ("NON-HEMO", "NON HEMO", "LOW HEMO", "WEAK HEMO", "NO HEMO", "NON-TOX", "NON TOX", "LOW TOX", "SAFE")
    )
    if ("HEMO" in text or "TOX" in text or "CYTOTOX" in text) and not negated_tox:
        return "Hemolytic/Toxic"
    has_acp = any(k in text for k in ("ACP", "ANTICANCER", "ANTITUMOR", "CANCER", "TUMOR", "DUAL"))
    has_amp = any(k in text for k in ("AMP", "ANTIMICROBIAL", "ANTIBACTERIAL", "GRAM", "DUAL"))
    if "DUAL" in text or (has_acp and has_amp):
        return "Dual AMP+ACP"
    if has_acp:
        return "ACP"
    return "AMP"


def _safe_float(val: Any, mw_da: Optional[float] = None) -> Optional[float]:
    """
    Convierte un valor numérico experimental a µM manejando rangos, inecuaciones
    y conversión automática de µg/mL cuando se proporciona `mw_da > 0`.
    """
    if val is None:
        return None
    if isinstance(val, (int, float)):
        if math.isnan(float(val)) or math.isinf(float(val)):
            return None
        return float(val)
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", "null", "na", "n/a", "-"):
        return None

    is_ug_ml = bool(re.search(r"(ug|µg|mcg)\s*/\s*ml", s, flags=re.IGNORECASE))
    range_match = re.search(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)", s)
    if range_match:
        num = 0.5 * (float(range_match.group(1)) + float(range_match.group(2)))
    else:
        num_match = re.search(r"(-?\d+(?:\.\d+)?)", s)
        if not num_match:
            return None
        num = float(num_match.group(1))

    if is_ug_ml and mw_da and mw_da > 0.0:
        num = (num * 1000.0) / float(mw_da)

    return round(float(num), 3)


def compute_entry_m1_descriptors(
    db_id: str,
    name: str,
    sequence: str,
    source_db: str,
    activity_category: str,
    target_organisms: str = "",
    reported_mic_um: Optional[float] = None,
    reported_ic50_um: Optional[float] = None,
    reported_hc50_um: Optional[float] = None,
    modification_signature: Optional[str] = None,
) -> DatabasePeptideEntry:
    """Calcula los descriptores fisicoquímicos y helicoidales del Módulo 1 para una entrada DB."""
    from src.ingest_panel0 import load_monomer_dictionary, parse_modification_signature
    from src.models import ChemicalModInfo

    clean_seq, inferred_sig = _extract_sequence_and_mod_signature(sequence)
    mod_sig = modification_signature or inferred_sig
    n_mod, c_mod, nnaas = parse_modification_signature(mod_sig)
    m_dict = load_monomer_dictionary()
    chem = ChemicalModInfo(n_term_mod=n_mod, c_term_mod=c_mod, non_natural_positions=nnaas)
    desc = compute_descriptors(
        clean_seq,
        n_term_mod=n_mod,
        c_term_mod=c_mod,
        non_natural_positions=nnaas,
        monomer_dict=m_dict,
    )
    hel = compute_helical_vector(
        clean_seq,
        chem_info=chem,
        non_natural_positions=nnaas,
        monomer_dict=m_dict,
    )
    norm_cat = normalize_activity_category(activity_category)

    return DatabasePeptideEntry(
        db_id=str(db_id).strip() or f"DB-{abs(hash(clean_seq + mod_sig)) % 100000:05d}",
        name=str(name).strip() or f"Pep-{clean_seq[:6]}",
        sequence=clean_seq,
        source_db=str(source_db).strip() or "LocalDB",
        activity_category=norm_cat,
        modification_signature=mod_sig,
        target_organisms=str(target_organisms).strip(),
        reported_mic_um=_safe_float(reported_mic_um, mw_da=desc.mw),
        reported_ic50_um=_safe_float(reported_ic50_um, mw_da=desc.mw),
        reported_hc50_um=_safe_float(reported_hc50_um, mw_da=desc.mw),
        length=desc.length,
        mw=round(desc.mw, 2),
        net_charge_ph7_4=round(desc.net_charge_ph7_4, 2),
        charge_density=round(desc.charge_density, 3),
        pi=round(desc.pi, 2),
        mu_h=round(hel.mu_h, 3),
        phi_apolar_deg=round(hel.phi_apolar_deg, 1),
        phi_polar_deg=round(hel.phi_polar_deg, 1),
        hydrophobic_ratio=round(desc.hydrophobic_ratio, 3),
        aliphatic_index=round(desc.aliphatic_index, 2),
        boman_index=round(desc.boman_index, 3),
        gravy=round(desc.gravy, 3),
        hydrophobicity_eisenberg=round(desc.hydrophobicity_eisenberg, 3),
        instability_index=round(desc.instability_index, 2),
        aromaticity=round(desc.aromaticity, 3),
        flexibility_avg=round(desc.flexibility_avg, 3),
        shannon_entropy=round(desc.shannon_entropy, 3),
        helix_propensity_pct=round(hel.helix_propensity_pct, 1),
        half_life_min=round(desc.half_life_min, 2),
    )


_VAULT_DDL = """
CREATE TABLE IF NOT EXISTS reference_peptides (
    entry_key TEXT PRIMARY KEY,
    sequence TEXT NOT NULL,
    modification_signature TEXT DEFAULT 'CANONICAL',
    db_id TEXT,
    name TEXT,
    source_db TEXT,
    activity_category TEXT,
    target_organisms TEXT,
    reported_mic_um DOUBLE,
    reported_ic50_um DOUBLE,
    reported_hc50_um DOUBLE,
    length INTEGER,
    mw DOUBLE,
    net_charge_ph7_4 DOUBLE,
    charge_density DOUBLE,
    pi DOUBLE,
    mu_h DOUBLE,
    phi_apolar_deg DOUBLE,
    phi_polar_deg DOUBLE,
    hydrophobic_ratio DOUBLE,
    aliphatic_index DOUBLE,
    boman_index DOUBLE,
    gravy DOUBLE,
    hydrophobicity_eisenberg DOUBLE,
    instability_index DOUBLE,
    aromaticity DOUBLE,
    flexibility_avg DOUBLE,
    shannon_entropy DOUBLE,
    helix_propensity_pct DOUBLE,
    half_life_min DOUBLE
);
"""


def _apply_vault_v1(conn: Any, is_duckdb: bool) -> None:
    ddl = _VAULT_DDL if is_duckdb else _VAULT_DDL.replace("DOUBLE", "REAL")
    conn.execute(ddl)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ref_pep_cat ON reference_peptides(activity_category);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ref_pep_src ON reference_peptides(source_db);")


def _apply_vault_v2(conn: Any, is_duckdb: bool) -> None:
    if is_duckdb:
        return
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(reference_peptides);").fetchall()}
    if "entry_key" not in cols:
        safe_add_columns(
            conn,
            "reference_peptides",
            (("entry_key", "TEXT"), ("modification_signature", "TEXT")),
            is_duckdb=False,
            allowed_tables=("reference_peptides",),
        )
        conn.execute(
            "UPDATE reference_peptides SET entry_key = sequence || '::CANONICAL' WHERE entry_key IS NULL;"
        )
        conn.execute(
            "UPDATE reference_peptides SET modification_signature = 'CANONICAL' WHERE modification_signature IS NULL;"
        )


_VAULT_MIGRATIONS: Tuple[Migration, ...] = (
    Migration(version=1, name="create_reference_peptides_table_and_indexes", apply=_apply_vault_v1),
    Migration(version=2, name="ensure_entry_key_and_modification_signature", apply=_apply_vault_v2),
)


class PeptideVaultDB:
    """Gestor de base de datos analítica local (DuckDB real / SQLite3 WAL) con precálculo M1."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        raw_dir: Optional[Path] = None,
    ) -> None:
        self.raw_dir = Path(raw_dir) if raw_dir else DBS_RAW_DIR
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        if db_path is not None:
            self.db_path = Path(db_path)
        else:
            self.db_path = DEFAULT_DUCKDB_PATH if HAS_DUCKDB else DEFAULT_SQLITE_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.use_duckdb = bool(HAS_DUCKDB and self.db_path.suffix.lower() == ".duckdb")
        self.backend_name = "DuckDB" if self.use_duckdb else "SQLite3 (WAL)"

        if self.use_duckdb:
            self._migrate_legacy_sqlite_if_needed()
        self.initialize_schema()

    def _is_sqlite_file(self, path: Path) -> bool:
        if not path.exists() or path.stat().st_size < 16:
            return False
        try:
            with path.open("rb") as fh:
                return fh.read(16) == b"SQLite format 3\x00"
        except OSError:
            return False

    def _migrate_legacy_sqlite_if_needed(self) -> None:
        """Si `self.db_path` (`.duckdb`) era un archivo SQLite heredado, lo respalda y migra a DuckDB."""
        if not self._is_sqlite_file(self.db_path):
            return
        legacy_rows: List[Dict[str, Any]] = []
        sconn: Optional[sqlite3.Connection] = None
        try:
            sconn = sqlite3.connect(str(self.db_path))
            sconn.row_factory = sqlite3.Row
            cur = sconn.execute("SELECT * FROM reference_peptides;")
            legacy_rows = [dict(r) for r in cur.fetchall()]
        except Exception:
            logger.warning("Failed reading legacy SQLite vault at %s; starting empty DuckDB", self.db_path, exc_info=True)
            legacy_rows = []
        finally:
            if sconn is not None:
                sconn.close()

        bak_path = self.db_path.with_suffix(".legacy_sqlite.bak")
        shutil.move(str(self.db_path), str(bak_path))
        self.initialize_schema()
        if legacy_rows:
            self.ingest_raw_records(legacy_rows, force_recalculate=True)

    def _get_sqlite_conn(self) -> sqlite3.Connection:
        """Abre una conexión SQLite3 en modo WAL con timeout seguro para Windows."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _get_duckdb_conn(self) -> Any:
        """Abre una conexión DuckDB nativa hacia `self.db_path`."""
        return duckdb.connect(str(self.db_path))

    def initialize_schema(self) -> None:
        """Crea la tabla `reference_peptides`, índices y registra migraciones `schema_version`."""
        if self.use_duckdb:
            with self._get_duckdb_conn() as conn:
                apply_migrations(conn, _VAULT_MIGRATIONS, is_duckdb=True)
        else:
            with self._get_sqlite_conn() as conn:
                apply_migrations(conn, _VAULT_MIGRATIONS, is_duckdb=False)

    def count_entries(self) -> int:
        """Retorna el número total de entradas deduplicadas en la bóveda local."""
        if self.use_duckdb:
            with self._get_duckdb_conn() as conn:
                row = conn.execute("SELECT COUNT(*) FROM reference_peptides;").fetchone()
                return int(row[0]) if row else 0
        with self._get_sqlite_conn() as conn:
            cur = conn.execute("SELECT COUNT(*) FROM reference_peptides;")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def get_existing_sequences(self) -> set[str]:
        """Devuelve el conjunto de claves `entry_key` ya presentes en la bóveda."""
        if self.use_duckdb:
            with self._get_duckdb_conn() as conn:
                rows = conn.execute("SELECT entry_key FROM reference_peptides;").fetchall()
                return {str(r[0]) for r in rows}
        with self._get_sqlite_conn() as conn:
            cur = conn.execute("SELECT entry_key FROM reference_peptides;")
            return {str(r[0]) for r in cur.fetchall()}

    # Backward-compatible alias for legacy callers
    get_Existing_sequences = get_existing_sequences

    def upsert_entries(self, entries: Sequence[DatabasePeptideEntry]) -> int:
        """Inserta o actualiza un lote de entradas con sus descriptores M1 precalculados."""
        if not entries:
            return 0
        validated_cols = [validate_sql_identifier(col, allowlist=_VAULT_COLUMNS) for col in _VAULT_COLUMNS]
        placeholders = build_in_placeholders(len(validated_cols))
        cols_sql = ", ".join(validated_cols)
        sql_head = f"INSERT INTO reference_peptides ({cols_sql}) VALUES ({placeholders})"  # noqa: S608  # validated static allowlist
        sql = (
            sql_head
            + """
        ON CONFLICT(entry_key) DO UPDATE SET
            sequence = excluded.sequence,
            modification_signature = excluded.modification_signature,
            db_id = CASE
                WHEN reference_peptides.source_db LIKE 'WetLab%' THEN reference_peptides.db_id
                ELSE excluded.db_id
            END,
            name = CASE
                WHEN reference_peptides.source_db LIKE 'WetLab%' THEN reference_peptides.name
                ELSE excluded.name
            END,
            source_db = CASE
                WHEN reference_peptides.source_db LIKE 'WetLab%' THEN reference_peptides.source_db
                ELSE excluded.source_db
            END,
            activity_category = CASE
                WHEN reference_peptides.source_db LIKE 'WetLab%' THEN reference_peptides.activity_category
                WHEN (reference_peptides.activity_category = 'AMP' AND excluded.activity_category = 'ACP')
                  OR (reference_peptides.activity_category = 'ACP' AND excluded.activity_category = 'AMP')
                  THEN 'Dual AMP+ACP'
                WHEN reference_peptides.activity_category = 'Dual AMP+ACP' THEN 'Dual AMP+ACP'
                ELSE excluded.activity_category
            END,
            target_organisms = CASE
                WHEN reference_peptides.source_db LIKE 'WetLab%' THEN reference_peptides.target_organisms
                ELSE excluded.target_organisms
            END,
            reported_mic_um = CASE
                WHEN reference_peptides.source_db LIKE 'WetLab%' AND excluded.source_db NOT LIKE 'WetLab%'
                  THEN COALESCE(reference_peptides.reported_mic_um, excluded.reported_mic_um)
                ELSE COALESCE(excluded.reported_mic_um, reference_peptides.reported_mic_um)
            END,
            reported_ic50_um = CASE
                WHEN reference_peptides.source_db LIKE 'WetLab%' AND excluded.source_db NOT LIKE 'WetLab%'
                  THEN COALESCE(reference_peptides.reported_ic50_um, excluded.reported_ic50_um)
                ELSE COALESCE(excluded.reported_ic50_um, reference_peptides.reported_ic50_um)
            END,
            reported_hc50_um = CASE
                WHEN reference_peptides.source_db LIKE 'WetLab%' AND excluded.source_db NOT LIKE 'WetLab%'
                  THEN COALESCE(reference_peptides.reported_hc50_um, excluded.reported_hc50_um)
                ELSE COALESCE(excluded.reported_hc50_um, reference_peptides.reported_hc50_um)
            END,
            length = excluded.length,
            mw = excluded.mw,
            net_charge_ph7_4 = excluded.net_charge_ph7_4,
            charge_density = excluded.charge_density,
            pi = excluded.pi,
            mu_h = excluded.mu_h,
            phi_apolar_deg = excluded.phi_apolar_deg,
            phi_polar_deg = excluded.phi_polar_deg,
            hydrophobic_ratio = excluded.hydrophobic_ratio,
            aliphatic_index = excluded.aliphatic_index,
            boman_index = excluded.boman_index,
            gravy = excluded.gravy,
            hydrophobicity_eisenberg = excluded.hydrophobicity_eisenberg,
            instability_index = excluded.instability_index,
            aromaticity = excluded.aromaticity,
            flexibility_avg = excluded.flexibility_avg,
            shannon_entropy = excluded.shannon_entropy,
            helix_propensity_pct = excluded.helix_propensity_pct,
            half_life_min = excluded.half_life_min;
        """
        )
        rows_data = [
            (
                f"{e.sequence}::{e.modification_signature or 'CANONICAL'}",
                e.sequence,
                e.modification_signature or "CANONICAL",
                e.db_id,
                e.name,
                e.source_db,
                e.activity_category,
                e.target_organisms,
                e.reported_mic_um,
                e.reported_ic50_um,
                e.reported_hc50_um,
                e.length,
                e.mw,
                e.net_charge_ph7_4,
                e.charge_density,
                e.pi,
                e.mu_h,
                e.phi_apolar_deg,
                e.phi_polar_deg,
                e.hydrophobic_ratio,
                e.aliphatic_index,
                e.boman_index,
                e.gravy,
                e.hydrophobicity_eisenberg,
                e.instability_index,
                e.aromaticity,
                e.flexibility_avg,
                e.shannon_entropy,
                e.helix_propensity_pct,
                e.half_life_min,
            )
            for e in entries
            if len(e.sequence) >= 5
        ]
        if not rows_data:
            return 0
        if self.use_duckdb:
            with self._get_duckdb_conn() as conn:
                conn.executemany(sql, rows_data)
        else:
            with self._get_sqlite_conn() as conn:
                conn.executemany(sql, rows_data)
                conn.commit()
        return len(rows_data)

    def ingest_raw_records(
        self,
        raw_records: Sequence[Dict[str, Any]],
        force_recalculate: bool = False,
        enrich_existing: bool = False,
    ) -> int:
        """Deduplica por `(sequence, modification_signature)`, calcula M1 y guarda en la bóveda."""
        existing = set() if force_recalculate else self.get_existing_sequences()
        entries_to_upsert: List[DatabasePeptideEntry] = []

        for row in raw_records:
            raw_seq = str(row.get("sequence", row.get("Sequence", ""))).strip()
            clean_seq, inferred_sig = _extract_sequence_and_mod_signature(raw_seq)
            mod_sig = str(row.get("modification_signature") or inferred_sig)
            if len(clean_seq) < 5 or len(clean_seq) > 100:
                continue
            entry_key = f"{clean_seq}::{mod_sig}"
            mic_val = row.get("reported_mic_um", row.get("mic_um"))
            ic50_val = row.get("reported_ic50_um", row.get("ic50_um"))
            hc50_val = row.get("reported_hc50_um", row.get("hc50_um"))
            has_quant = any(v is not None and str(v).strip() != "" for v in (mic_val, ic50_val, hc50_val))
            if entry_key in existing and not force_recalculate and not (enrich_existing and has_quant):
                continue

            entry = compute_entry_m1_descriptors(
                db_id=str(row.get("db_id", row.get("id", row.get("ID", "")))),
                name=str(row.get("name", row.get("Name", row.get("peptide_name", "")))),
                sequence=raw_seq,
                source_db=str(row.get("source_db", row.get("source", "LocalDB"))),
                activity_category=str(row.get("activity_category", row.get("activity", "AMP"))),
                target_organisms=str(row.get("target_organisms", row.get("target", ""))),
                reported_mic_um=mic_val,
                reported_ic50_um=ic50_val,
                reported_hc50_um=hc50_val,
                modification_signature=mod_sig,
            )
            entries_to_upsert.append(entry)
            existing.add(entry_key)

        return self.upsert_entries(entries_to_upsert)

    def parse_file_content(
        self,
        content: str,
        filename: str,
        default_source: str = "UserUpload",
        default_category: str = "AMP",
    ) -> List[Dict[str, Any]]:
        """Parsea el contenido de un archivo .csv, .tsv o .fasta/.fa hacia registros crudos."""
        suffix = Path(filename).suffix.lower()
        records: List[Dict[str, Any]] = []

        if suffix in (".csv", ".tsv", ".txt") and not content.lstrip().startswith(">"):
            delimiter = "\t" if suffix == ".tsv" else ","
            reader = csv.DictReader(io.StringIO(content), delimiter=delimiter)
            for idx, row in enumerate(reader, start=1):
                if not row:
                    continue
                seq = (
                    row.get("sequence")
                    or row.get("Sequence")
                    or row.get("SEQUENCE")
                    or row.get("aa_sequence")
                    or ""
                )
                name = (
                    row.get("name")
                    or row.get("Name")
                    or row.get("Peptide_Name")
                    or f"Pep_{idx}"
                )
                db_id = (
                    row.get("db_id")
                    or row.get("ID")
                    or row.get("id")
                    or f"{default_source}_{idx:04d}"
                )
                source_db = row.get("source_db") or row.get("Source") or default_source
                activity = (
                    row.get("activity_category")
                    or row.get("Activity")
                    or row.get("activity")
                    or default_category
                )
                targets = row.get("target_organisms") or row.get("Target") or ""
                records.append(
                    {
                        "db_id": db_id,
                        "name": name,
                        "sequence": seq,
                        "source_db": source_db,
                        "activity_category": activity,
                        "target_organisms": targets,
                        "reported_mic_um": row.get("reported_mic_um") or row.get("MIC"),
                        "reported_ic50_um": row.get("reported_ic50_um") or row.get("IC50"),
                        "reported_hc50_um": row.get("reported_hc50_um") or row.get("HC50"),
                    }
                )
        else:
            current_header = ""
            current_seq_lines: List[str] = []
            fasta_idx = 0

            def _flush_fasta(hdr: str, seq_parts: List[str], idx_num: int) -> None:
                raw_seq = "".join(seq_parts).strip()
                if not raw_seq or "(" in raw_seq or ")" in raw_seq:
                    return
                parts = [p.strip() for p in hdr.split("|")]
                db_id = parts[0] if len(parts) >= 1 and parts[0] else f"{default_source}_{idx_num:04d}"
                name = parts[1] if len(parts) >= 2 else db_id
                cat = parts[2] if len(parts) >= 3 else default_category
                targets = parts[3] if len(parts) >= 4 else ""
                records.append(
                    {
                        "db_id": db_id,
                        "name": name,
                        "sequence": raw_seq,
                        "source_db": default_source,
                        "activity_category": cat,
                        "target_organisms": targets,
                    }
                )

            for line in content.splitlines():
                line_s = line.strip()
                if not line_s:
                    continue
                if line_s.startswith(">"):
                    if current_header or current_seq_lines:
                        fasta_idx += 1
                        _flush_fasta(current_header, current_seq_lines, fasta_idx)
                    current_header = line_s[1:].strip()
                    current_seq_lines = []
                else:
                    current_seq_lines.append(line_s)
            if current_header or current_seq_lines:
                fasta_idx += 1
                _flush_fasta(current_header, current_seq_lines, fasta_idx)

        return records

    def ingest_raw_directory(self, force_recalculate: bool = False) -> Dict[str, Any]:
        """Escanea archivos .csv, .tsv, .fasta, .fa en `data/dbs_raw/` y precalcula M1."""
        files_scanned: List[str] = []
        total_ingested = 0
        for file_path in sorted(self.raw_dir.glob("*")):
            if file_path.suffix.lower() not in (".csv", ".tsv", ".fasta", ".fa"):
                continue
            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
                records = self.parse_file_content(
                    content=content,
                    filename=file_path.name,
                    default_source=file_path.stem.split("_")[0].upper(),
                )
                added = self.ingest_raw_records(records, force_recalculate=force_recalculate)
                total_ingested += added
                files_scanned.append(f"{file_path.name} (+{added})")
            except Exception as exc:
                logger.warning("Error ingesting %s: %s", file_path.name, exc, exc_info=True)
                files_scanned.append(f"{file_path.name} (error: {exc})")

        return {
            "files_scanned": files_scanned,
            "new_entries_added": total_ingested,
            "total_in_vault": self.count_entries(),
        }

    def ensure_populated(self) -> int:
        """Garantiza que la base de datos tenga cargada al menos la colección de `data/dbs_raw/`."""
        if self.count_entries() == 0:
            self.ingest_raw_directory(force_recalculate=False)
        return self.count_entries()

    def load_dataframe(
        self,
        categories: Optional[Sequence[str]] = None,
        sources: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Carga `reference_peptides` como DataFrame filtrado opcionalmente."""
        self.ensure_populated()
        query = "SELECT * FROM reference_peptides"
        clauses: List[str] = []
        params: List[Any] = []

        if categories:
            placeholders = ",".join(["?"] * len(categories))
            clauses.append(f"activity_category IN ({placeholders})")
            params.extend(categories)
        if sources:
            placeholders = ",".join(["?"] * len(sources))
            clauses.append(f"source_db IN ({placeholders})")
            params.extend(sources)

        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY activity_category, name;"

        if self.use_duckdb:
            with self._get_duckdb_conn() as conn:
                df = conn.execute(query, params).fetchdf()
        else:
            with self._get_sqlite_conn() as conn:
                df = pd.read_sql_query(query, conn, params=params)
        return df
