"""
Módulo 3: Bases de Datos Públicas, Caché Analítico Local y Topología del Espacio Químico (src/database_mod3.py).

Implementa:
1. Cliente asíncrono (httpx.AsyncClient + asyncio) para consultar y actualizar secuencias
   desde la API REST pública de DBAASP y repositorios abiertos (DRAMP, APD3, CancerPPD, CAMPr4),
   con degradación elegante offline y escaneo automático de archivos locales (.fasta, .csv, .tsv)
   en data/dbs_raw/.
2. Almacén analítico local híbrido (DuckDB / SQLite en data/peptide_vault.duckdb y data/peptide_vault.sqlite)
   que deduplica secuencias, las categoriza por actividad reportada ('Dual AMP+ACP', 'ACP', 'AMP',
   'Hemolytic/Toxic') y precalcula por lotes todos los descriptores fisicoquímicos y helicoidales
   del Módulo 1.
3. Rastreo de vecindad (k-NN con scikit-learn NearestNeighbors sobre descriptores M1 estandarizados)
   combinado con porcentaje de identidad global (Biopython PairwiseAligner) y distancia de edición
   de Levenshtein.
4. Proyección topológica 2D del espacio químico (UMAP / t-SNE / PCA) y Mapas Autoorganizados de
   Kohonen (MiniSom) para superponer la densidad de secuencias registradas frente al pool activo
   y detectar zonas vecinas no exploradas con alto potencial (UnexploredHotspot).
"""

from __future__ import annotations

import asyncio
import csv
import io
import math
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from Bio.Align import PairwiseAligner
from scipy.spatial import ConvexHull, Delaunay
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.constants import CLEAN_AA_SET
from src.descriptors_mod1 import (
    PLOTTABLE_DESCRIPTOR_LABELS,
    compute_descriptors,
    compute_helical_vector,
)
from src.models import (
    DatabasePeptideEntry,
    NeighborHit,
    PeptideRecord,
    UnexploredHotspot,
)

# Intentar importar duckdb opcional; fallback transparente a sqlite3
try:
    import duckdb  # type: ignore

    HAS_DUCKDB = True
except Exception:
    HAS_DUCKDB = False

# Intentar importar httpx para cliente asíncrono
try:
    import httpx

    HAS_HTTPX = True
except Exception:
    HAS_HTTPX = False

# Intentar importar umap-learn opcional
try:
    import umap  # type: ignore

    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

# Intentar importar MiniSom para mapas autoorganizados de Kohonen
try:
    from minisom import MiniSom  # type: ignore

    HAS_MINISOM = True
except Exception:
    HAS_MINISOM = False


PROJECT_ROOT = Path(__file__).resolve().parent.parent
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
    "Dual AMP+ACP": "#10B981",  # Verde esmeralda (doble actividad)
    "ACP": "#8B5CF6",           # Violeta (anticancerígeno)
    "AMP": "#3B82F6",           # Azul real (antimicrobiano)
    "Hemolytic/Toxic": "#EF4444",  # Rojo (hemolítico/tóxico)
}


def _clean_canonical_sequence(seq: str) -> str:
    """Filtra una secuencia dejando únicamente los 20 aminoácidos canónicos en mayúsculas."""
    if not seq:
        return ""
    cleaned = "".join([ch for ch in seq.strip().upper() if ch in CLEAN_AA_SET])
    return cleaned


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
            pass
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
    Convierte un valor numérico experimental a µM manejando:
    - Rangos (ej. '5-10 uM' -> punto medio 7.5).
    - Inecuaciones (ej. '>120 uM', '< 4').
    - Conversión automática de µg/mL (ug/mL) a µM cuando se proporciona `mw_da > 0`.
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
    # Detectar rango numérico 'a - b' o 'a–b'
    range_match = re.search(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)", s)
    if range_match:
        num = 0.5 * (float(range_match.group(1)) + float(range_match.group(2)))
    else:
        num_match = re.search(r"(-?\d+(?:\.\d+)?)", s)
        if not num_match:
            return None
        num = float(num_match.group(1))

    if is_ug_ml and mw_da and mw_da > 0.0:
        # 1 µg/mL = 1000 µg/L; µM = (µg/L) / (g/mol) = 1000 * val / MW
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
    """
    Calcula automáticamente todos los descriptores fisicoquímicos y helicoidales del Módulo 1
    para una secuencia de base de datos y retorna un DatabasePeptideEntry completo.
    """
    clean_seq, inferred_sig = _extract_sequence_and_mod_signature(sequence)
    mod_sig = modification_signature or inferred_sig
    desc = compute_descriptors(clean_seq)
    hel = compute_helical_vector(clean_seq)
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


# =====================================================================
# 1. ALMACÉN ANALÍTICO LOCAL (DuckDB real / SQLite3 WAL) CON PRECÁLCULO M1
# =====================================================================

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


class PeptideVaultDB:
    """
    Gestor de base de datos analítica local para secuencias de referencia (APD3, DBAASP,
    CancerPPD, DRAMP, CAMPr4).
    - Usa **DuckDB real** cuando `duckdb` está instalado y `db_path` termina en `.duckdb`.
    - Usa **SQLite3 en modo WAL** cuando `db_path` termina en `.sqlite`/`.db` o como respaldo.
    - Migra automáticamente archivos `.duckdb` heredados en formato SQLite3 creando respaldo `.legacy_sqlite.bak`.
    - Nunca contamina archivos productivos cuando se instancia con una ruta temporal (`tmp_path`).
    """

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
        """Si `self.db_path` (`.duckdb`) era un archivo SQLite heredado, lo respalda y migra a DuckDB real."""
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

    def _get_duckdb_conn(self) -> "duckdb.DuckDBPyConnection":
        """Abre una conexión DuckDB nativa hacia `self.db_path`."""
        return duckdb.connect(str(self.db_path))

    def initialize_schema(self) -> None:
        """Crea la tabla `reference_peptides` (con clave `entry_key` sensible a modificaciones) e índices."""
        ddl = """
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
        if self.use_duckdb:
            with self._get_duckdb_conn() as conn:
                conn.execute(ddl)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_ref_pep_cat ON reference_peptides(activity_category);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_ref_pep_src ON reference_peptides(source_db);"
                )
        else:
            ddl_sqlite = ddl.replace("DOUBLE", "REAL")
            with self._get_sqlite_conn() as conn:
                conn.execute(ddl_sqlite)
                # Evolución segura si existía tabla SQLite sin entry_key
                cols = {r[1] for r in conn.execute("PRAGMA table_info(reference_peptides);").fetchall()}
                if "entry_key" not in cols:
                    conn.execute("ALTER TABLE reference_peptides ADD COLUMN entry_key TEXT;")
                    conn.execute("ALTER TABLE reference_peptides ADD COLUMN modification_signature TEXT DEFAULT 'CANONICAL';")
                    conn.execute("UPDATE reference_peptides SET entry_key = sequence || '::CANONICAL' WHERE entry_key IS NULL;")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_ref_pep_cat ON reference_peptides(activity_category);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_ref_pep_src ON reference_peptides(source_db);"
                )
                conn.commit()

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
        placeholders = ", ".join(["?"] * len(_VAULT_COLUMNS))
        cols_sql = ", ".join(_VAULT_COLUMNS)
        sql = f"""
        INSERT INTO reference_peptides ({cols_sql})
        VALUES ({placeholders})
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
            reported_mic_um = COALESCE(excluded.reported_mic_um, reference_peptides.reported_mic_um),
            reported_ic50_um = COALESCE(excluded.reported_ic50_um, reference_peptides.reported_ic50_um),
            reported_hc50_um = COALESCE(excluded.reported_hc50_um, reference_peptides.reported_hc50_um),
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
        """
        Recibe diccionarios crudos, deduplica por `(sequence, modification_signature)`,
        calcula los descriptores del Módulo 1 y los guarda en la bóveda local.
        Si `enrich_existing=True`, actualiza registros existentes cuando el nuevo aporte
        trae valores experimentales (MIC, IC50 o HC50).
        """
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
                # Soportar distintos nombres de columna en archivos de APD3, CancerPPD, DRAMP, DBAASP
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
            # Formato FASTA (ej. >APD_001|Magainin-2|Dual AMP+ACP|E. coli)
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
        """
        Escanea todos los archivos .csv, .tsv, .fasta, .fa en `data/dbs_raw/`,
        ingesta las secuencias y precalcula sus descriptores del Módulo 1.
        """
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
                files_scanned.append(f"{file_path.name} (error: {exc})")

        return {
            "files_scanned": files_scanned,
            "new_entries_added": total_ingested,
            "total_in_vault": self.count_entries(),
        }

    def ensure_populated(self) -> int:
        """Garantiza que la base de datos tenga cargada al menos la colección de referencia en data/dbs_raw/."""
        if self.count_entries() == 0:
            self.ingest_raw_directory(force_recalculate=False)
        return self.count_entries()

    def load_dataframe(
        self,
        categories: Optional[Sequence[str]] = None,
        sources: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Carga la tabla `reference_peptides` como un DataFrame de Pandas filtrado opcionalmente."""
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


# =====================================================================
# 2. CLIENTE ASÍNCRONO HTTP PARA DBAASP / DRAMP / APD3 / CANCERPPD
# =====================================================================


_CANCER_TARGET_HINTS = (
    "cancer",
    "carcinoma",
    "leukemia",
    "melanoma",
    "glioma",
    "sarcoma",
    "myeloma",
    "lymphoma",
    "neuroblastoma",
    "hela",
    "mcf-7",
    "mcf7",
    "mda-mb",
    "a549",
    "pc-3",
    "pc3",
    "ht-29",
    "ht29",
    "jurkat",
    "k562",
    "hepg2",
    "b16",
    "u87",
    "caco-2",
    "skov",
    "hct116",
    "hl-60",
)


def _format_dbaasp_sequence(card: Dict[str, Any]) -> str:
    """Convierte secuencia/terminales de DBAASP v3 a notación compatible con CAD-Peptides."""
    raw_seq = str(card.get("sequence") or "").strip()
    if not raw_seq:
        return ""
    tokens: List[str] = []
    for ch in raw_seq:
        if "a" <= ch <= "z":
            up = ch.upper()
            if up not in CLEAN_AA_SET:
                return ""
            tokens.append(f"[d{up}]")
        elif ch in CLEAN_AA_SET:
            tokens.append(ch)
        elif ch in (" ", "\t", "\n", "\r"):
            continue
        else:
            return ""
    seq_str = "".join(tokens)

    n_term = card.get("nTerminus") or card.get("NTerminus")
    c_term = card.get("cTerminus") or card.get("CTerminus")
    n_name = str(n_term.get("name", "") if isinstance(n_term, dict) else (n_term or "")).strip().upper()
    c_name = str(c_term.get("name", "") if isinstance(c_term, dict) else (c_term or "")).strip().upper()
    if n_name in ("ACT", "AC", "ACETYL"):
        seq_str = f"Ac-{seq_str}"
    if c_name in ("AMD", "NH2", "AMIDE"):
        seq_str = f"{seq_str}-NH2"
    return seq_str


def parse_dbaasp_peptide_card(card: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Parsea una ficha JSON de DBAASP v3 (`/peptides` o `/peptides/{id}`) extrayendo
    modificaciones terminales/D-aa y medidas experimentales MIC, IC50 y HC50 en µM.
    """
    comp_raw = card.get("complexity")
    comp_name = (
        str(comp_raw.get("name", "")).strip().lower()
        if isinstance(comp_raw, dict)
        else str(comp_raw or "monomer").strip().lower()
    )
    if comp_name and "monomer" not in comp_name:
        return None

    seq_formatted = _format_dbaasp_sequence(card)
    clean_seq, _ = _extract_sequence_and_mod_signature(seq_formatted)
    if len(clean_seq) < 5 or len(clean_seq) > 100:
        return None

    mw_approx = max(len(clean_seq) * 112.0, 500.0)
    target_groups = card.get("targetGroups") or card.get("target_groups") or []
    tg_names = [
        str(g.get("name", g) if isinstance(g, dict) else g).strip()
        for g in (target_groups if isinstance(target_groups, list) else [target_groups])
        if g
    ]
    tg_lower = {g.lower() for g in tg_names}

    mic_vals: List[float] = []
    ic50_vals: List[float] = []
    hc50_vals: List[float] = []
    cyto_fallback_hc50: List[float] = []
    species_seen: List[str] = []

    for act_item in card.get("targetActivities") or []:
        if not isinstance(act_item, dict):
            continue
        sp = act_item.get("targetSpecies") or {}
        sp_name = str(sp.get("name", sp) if isinstance(sp, dict) else sp).strip()
        if sp_name and sp_name not in species_seen and len(species_seen) < 4:
            species_seen.append(sp_name)
        mg = act_item.get("activityMeasureGroup") or {}
        mg_name = str(mg.get("name", "") if isinstance(mg, dict) else mg).upper()
        mv = str(act_item.get("activityMeasureValue") or "").upper()
        measure_txt = f"{mg_name} {mv}".strip()

        raw_num = act_item.get("activity")
        val_um: Optional[float] = None
        if raw_num is not None:
            try:
                fv = float(raw_num)
                if math.isfinite(fv) and 0.0 < fv <= 5000.0:
                    val_um = fv
            except (TypeError, ValueError):
                val_um = None
        if val_um is None:
            val_um = _safe_float(act_item.get("concentration"), mw_da=mw_approx)
        if val_um is None or val_um <= 0.0:
            continue

        sp_low = sp_name.lower()
        is_cancer_line = any(h in sp_low for h in _CANCER_TARGET_HINTS)
        if is_cancer_line and any(k in measure_txt for k in ("IC50", "EC50", "LC50", "GI50", "LD50", "IC90")):
            ic50_vals.append(val_um)
        elif any(k in measure_txt for k in ("MIC", "MBC", "IC50")) and not is_cancer_line:
            mic_vals.append(val_um)

    # DBAASP usa la clave exacta `hemoliticCytotoxicActivities` (con 'i')
    hemo_entries = (
        card.get("hemoliticCytotoxicActivities")
        or card.get("hemolyticCytotoxicActivities")
        or []
    )
    for h_item in hemo_entries:
        if not isinstance(h_item, dict):
            continue
        mg = h_item.get("activityMeasureForLysisGroup") or {}
        mg_name = str(mg.get("name", "") if isinstance(mg, dict) else mg).lower()
        mv = str(h_item.get("activityMeasureForLysisValue") or "").lower()
        lysis_txt = f"{mg_name} {mv}".strip()
        target_cell = h_item.get("targetCell") or {}
        cell_name = str(
            target_cell.get("name", target_cell) if isinstance(target_cell, dict) else target_cell
        ).lower()

        raw_num = h_item.get("activity")
        val_um = None
        if raw_num is not None:
            try:
                fv = float(raw_num)
                if math.isfinite(fv) and 0.0 < fv <= 5000.0:
                    val_um = fv
            except (TypeError, ValueError):
                val_um = None
        if val_um is None:
            val_um = _safe_float(h_item.get("concentration"), mw_da=mw_approx)
        if val_um is None or val_um <= 0.0:
            continue

        if any(k in lysis_txt for k in ("50", "hc50", "lc50", "ec50", "ic50", "mhc")):
            if "erythrocyte" in cell_name or "rbc" in cell_name or "hemol" in lysis_txt or "hc50" in lysis_txt or "mhc" in lysis_txt:
                hc50_vals.append(val_um)
            else:
                cyto_fallback_hc50.append(val_um)

    reported_mic = round(float(np.median(mic_vals)), 3) if mic_vals else None
    if reported_mic is None and card.get("reported_mic_um") is not None:
        reported_mic = _safe_float(card.get("reported_mic_um"), mw_da=mw_approx)

    reported_ic50 = round(float(np.median(ic50_vals)), 3) if ic50_vals else None
    if reported_ic50 is None and card.get("reported_ic50_um") is not None:
        reported_ic50 = _safe_float(card.get("reported_ic50_um"), mw_da=mw_approx)

    eff_hc_list = hc50_vals or cyto_fallback_hc50
    reported_hc50 = round(float(np.median(eff_hc_list)), 3) if eff_hc_list else None
    if reported_hc50 is None and card.get("reported_hc50_um") is not None:
        reported_hc50 = _safe_float(card.get("reported_hc50_um"), mw_da=mw_approx)

    has_amp_evidence = bool(
        mic_vals
        or any(k in tg_lower for k in ("gram+", "gram-", "fungus", "virus", "parasite", "microb"))
    )
    has_acp_evidence = bool(ic50_vals or "cancer" in tg_lower)

    if reported_hc50 is not None and reported_hc50 < 40.0 and not (has_amp_evidence and has_acp_evidence):
        act_cat = "Hemolytic/Toxic"
    elif has_amp_evidence and has_acp_evidence:
        act_cat = "Dual AMP+ACP"
    elif has_acp_evidence:
        act_cat = "ACP"
    elif not has_amp_evidence and reported_hc50 is not None and reported_hc50 < 65.0:
        act_cat = "Hemolytic/Toxic"
    else:
        raw_cat = " ".join(tg_names) or str(card.get("activity_category", card.get("activity", "AMP")))
        act_cat = normalize_activity_category(raw_cat)

    dbaasp_code = str(card.get("dbaaspId") or f"DBAASP_{card.get('id', '')}")
    return {
        "db_id": dbaasp_code,
        "name": str(card.get("name") or dbaasp_code),
        "sequence": seq_formatted,
        "source_db": "DBAASP",
        "activity_category": act_cat,
        "target_organisms": "; ".join(species_seen) if species_seen else (", ".join(tg_names) or "DBAASP v3"),
        "reported_mic_um": reported_mic,
        "reported_ic50_um": reported_ic50,
        "reported_hc50_um": reported_hc50,
    }


class AsyncDatabaseSyncClient:
    """
    Cliente asíncrono (`httpx.AsyncClient + asyncio`) para consultar y sincronizar
    péptidos reales desde DBAASP v3 (`/peptides` + fichas `/peptides/{id}`), APD3,
    CancerPPD 2.0 y DRAMP, guardando en PeptideVaultDB con precálculo M1.
    Reporta explícitamente `used_fallback` para total transparencia operativa.
    """

    DBAASP_API_URL = "https://dbaasp.org/peptides"
    APD3_FASTA_URL = "https://aps.unmc.edu/assets/sequences/naturalAMPs_APD2024a.fasta"
    CANCERPPD2_NATURAL_URL = "https://webs.iiitd.edu.in/raghava/cancerppd2/natural.fasta"
    CANCERPPD2_MODIFIED_URL = "https://webs.iiitd.edu.in/raghava/cancerppd2/modified.fasta"
    DRAMP_FASTA_URL = "http://dramp.cpu-bioinfor.org/downloads/download.php?filename=download_data/DRAMP_Antimicrobial_amps.fasta"
    DRAMP_FASTA_URLS = (
        "https://dramp.cpu-bioinfor.org/downloads/download.php?filename=download_data/DRAMP3.0_new/DRAMP_Antimicrobial_amps.fasta",
        DRAMP_FASTA_URL,
    )

    # Conjunto de respaldo de registros verificados de DBAASP / DRAMP / CancerPPD
    # en caso de que el entorno no tenga salida a internet o la API remota tenga timeout
    FALLBACK_REMOTE_RECORDS: List[Dict[str, Any]] = [
        {
            "db_id": "DBAASP_9101",
            "name": "Temporin-1CEa",
            "sequence": "FVDLKKIANIINSIF",
            "source_db": "DBAASP",
            "activity_category": "Dual AMP+ACP",
            "target_organisms": "S. aureus / E. coli / MCF-7",
            "reported_mic_um": 4.5,
            "reported_ic50_um": 14.2,
            "reported_hc50_um": 165.0,
        },
        {
            "db_id": "DBAASP_9102",
            "name": "L-K6",
            "sequence": "IKKILSKIKKLLK",
            "source_db": "DBAASP",
            "activity_category": "Dual AMP+ACP",
            "target_organisms": "S. aureus / P. aeruginosa / MCF-7",
            "reported_mic_um": 3.2,
            "reported_ic50_um": 9.8,
            "reported_hc50_um": 190.0,
        },
        {
            "db_id": "DBAASP_9103",
            "name": "Phylloseptin-PHa",
            "sequence": "FLSLIPHAINAVSAIAKHN",
            "source_db": "DBAASP",
            "activity_category": "Dual AMP+ACP",
            "target_organisms": "S. aureus / PC-3 / A549",
            "reported_mic_um": 4.2,
            "reported_ic50_um": 11.4,
            "reported_hc50_um": 132.0,
        },
        {
            "db_id": "DRAMP_04210",
            "name": "Dermaseptin-B4",
            "sequence": "ALWKDILKNVGKAAGKAVLNTVTDMVNQ",
            "source_db": "DRAMP",
            "activity_category": "Dual AMP+ACP",
            "target_organisms": "E. coli / S. aureus / MDA-MB-231",
            "reported_mic_um": 2.5,
            "reported_ic50_um": 8.2,
            "reported_hc50_um": 160.0,
        },
        {
            "db_id": "CancerPPD_2104",
            "name": "Aurein-2.2",
            "sequence": "GLFDIVKKVVGALGSL",
            "source_db": "CancerPPD",
            "activity_category": "ACP",
            "target_organisms": "Glioma / Melanoma / Breast",
            "reported_mic_um": 8.0,
            "reported_ic50_um": 9.5,
            "reported_hc50_um": 128.0,
        },
        {
            "db_id": "APD_03112",
            "name": "Esculentin-1a(1-21)NH2",
            "sequence": "GIFSKLAGKKIKNLLISGLKG",
            "source_db": "APD3",
            "activity_category": "Dual AMP+ACP",
            "target_organisms": "P. aeruginosa / E. coli / A549",
            "reported_mic_um": 2.0,
            "reported_ic50_um": 8.8,
            "reported_hc50_um": 152.0,
        },
    ]

    def __init__(self, vault: PeptideVaultDB, timeout_sec: float = 6.0) -> None:
        self.vault = vault
        self.timeout_sec = timeout_sec

    async def _fetch_dbaasp_async(
        self,
        client: "httpx.AsyncClient",
        limit: int = 25,
        offset: int = 0,
        target_group: Optional[str] = None,
        fetch_cards: bool = True,
        max_concurrency: int = 8,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Consulta asíncronamente DBAASP v3 (`/peptides` + tarjetas `/peptides/{id}` con HC50/MIC/IC50 reales)."""
        params: Dict[str, Any] = {
            "limit": int(limit),
            "offset": max(0, int(offset)),
            "complexity.value": "monomer",
        }
        if target_group and target_group != "All":
            params["targetGroup.value"] = target_group

        headers = {"Accept": "application/json", "User-Agent": "CAD-Peptides/2.0"}
        try:
            resp = await client.get(self.DBAASP_API_URL, params=params, headers=headers)
            if resp.status_code != 200 or not resp.content:
                return [], f"DBAASP API respondió HTTP {resp.status_code} (sin registros live)"
            payload = resp.json()
            items = payload.get("data", payload.get("peptides", []))
            if not isinstance(items, list) or not items:
                return [], "DBAASP API respondió lista vacía"

            summary_items = items[:limit]
            cards_by_id: Dict[Any, Dict[str, Any]] = {}
            if fetch_cards:
                sem = asyncio.Semaphore(max(1, int(max_concurrency)))

                async def _get_card(pid: Any) -> Tuple[Any, Optional[Dict[str, Any]]]:
                    async with sem:
                        try:
                            rc = await client.get(f"{self.DBAASP_API_URL}/{pid}", headers=headers)
                            if rc.status_code == 200 and rc.content:
                                return pid, rc.json()
                        except Exception:
                            return pid, None
                        return pid, None

                pids = [it.get("id") for it in summary_items if it.get("id") is not None]
                fetched = await asyncio.gather(*(_get_card(pid) for pid in pids))
                for pid, card_obj in fetched:
                    if isinstance(card_obj, dict):
                        cards_by_id[pid] = card_obj

            parsed: List[Dict[str, Any]] = []
            for item in summary_items:
                pid = item.get("id")
                source_obj = cards_by_id.get(pid, item)
                rec = parse_dbaasp_peptide_card(source_obj)
                if rec is not None:
                    parsed.append(rec)
            if parsed:
                n_hc = sum(1 for r in parsed if r.get("reported_hc50_um") is not None)
                return (
                    parsed,
                    f"DBAASP v3 OK ({len(parsed)} monómeros, {n_hc} con HC50 real)",
                )
            return [], "DBAASP API sin monómeros válidos tras filtrar"
        except Exception as exc:
            return [], f"DBAASP API offline/timeout ({type(exc).__name__})"

    async def _fetch_apd3_async(
        self,
        client: "httpx.AsyncClient",
        limit: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Descarga el FASTA oficial de APD3/APD6 (`naturalAMPs_APD2024a.fasta`)."""
        headers = {"Accept": "*/*"}
        try:
            resp = await client.get(self.APD3_FASTA_URL, headers=headers)
            if resp.status_code == 200 and ">" in resp.text[:500]:
                recs = self.vault.parse_file_content(
                    content=resp.text,
                    filename="apd3_natural.fasta",
                    default_source="APD3",
                    default_category="AMP",
                )
                valid_recs = [
                    r
                    for r in recs
                    if r.get("sequence") and not str(r.get("db_id", "")).lower().startswith("your search")
                ]
                if limit is not None:
                    valid_recs = valid_recs[: int(limit)]
                if valid_recs:
                    return valid_recs, f"APD3/APD6 FASTA OK ({len(valid_recs)} AMPs)"
            return [], f"APD3 respondió HTTP {resp.status_code} (sin FASTA válido)"
        except Exception as exc:
            return [], f"APD3 offline/timeout ({type(exc).__name__})"

    async def _fetch_cancerppd2_async(
        self,
        client: "httpx.AsyncClient",
        limit: Optional[int] = None,
        include_modified: bool = False,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Descarga los FASTA oficiales de CancerPPD 2.0 (`natural.fasta` y opcional `modified.fasta`)."""
        headers = {"User-Agent": "Mozilla/5.0"}
        collected: List[Dict[str, Any]] = []
        urls = [self.CANCERPPD2_NATURAL_URL] + ([self.CANCERPPD2_MODIFIED_URL] if include_modified else [])
        try:
            for url in urls:
                resp = await client.get(url, headers=headers)
                if resp.status_code == 200 and ">" in resp.text[:500]:
                    recs = self.vault.parse_file_content(
                        content=resp.text,
                        filename="cancerppd2.fasta",
                        default_source="CancerPPD",
                        default_category="ACP",
                    )
                    collected.extend(recs)
            if limit is not None:
                collected = collected[: int(limit)]
            if collected:
                return collected, f"CancerPPD 2.0 FASTA OK ({len(collected)} ACPs)"
            return [], "CancerPPD 2.0 sin registros FASTA válidos"
        except Exception as exc:
            return [], f"CancerPPD 2.0 offline/timeout ({type(exc).__name__})"

    async def _fetch_dramp_async(
        self, client: "httpx.AsyncClient", limit: int = 15
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Intenta descargar un subconjunto del FASTA abierto de DRAMP."""
        headers = {"User-Agent": "CAD-Peptides/2.0"}
        last_status = "sin respuesta"
        for url in self.DRAMP_FASTA_URLS:
            try:
                resp = await client.get(url, headers=headers)
                if resp.status_code == 200 and ">" in resp.text[:500]:
                    recs = self.vault.parse_file_content(
                        content=resp.text[:150_000],
                        filename="dramp_live.fasta",
                        default_source="DRAMP",
                        default_category="AMP",
                    )
                    if recs:
                        return recs[:limit], f"DRAMP FASTA OK ({min(len(recs), limit)} secuencias)"
                last_status = f"HTTP {resp.status_code}"
            except Exception as exc:
                last_status = type(exc).__name__
        return [], f"DRAMP offline/timeout ({last_status})"

    async def sync_all_async(
        self,
        max_remote_records: int = 30,
        enable_dramp: bool = False,
        dbaasp_offset: int = 0,
        enable_dbaasp: bool = True,
        enable_apd3: bool = False,
        enable_cancerppd: bool = False,
        dbaasp_target_group: Optional[str] = None,
        fetch_dbaasp_cards: bool = True,
    ) -> Dict[str, Any]:
        """
        Ejecuta la sincronización asíncrona con DBAASP v3 (y opcional DRAMP / APD3 / CancerPPD 2.0)
        + escaneo local en data/dbs_raw/, precalculando los descriptores M1 en la bóveda local.
        """
        messages: List[str] = []
        local_scan = self.vault.ingest_raw_directory(force_recalculate=False)
        messages.append(
            f"Escaneo local data/dbs_raw/: {len(local_scan['files_scanned'])} archivo(s), "
            f"+{local_scan['new_entries_added']} nuevas secuencias."
        )

        remote_records: List[Dict[str, Any]] = []
        any_remote = bool(enable_dbaasp or enable_dramp or enable_apd3 or enable_cancerppd)
        if HAS_HTTPX and any_remote:
            try:
                async with httpx.AsyncClient(timeout=self.timeout_sec, follow_redirects=True) as client:
                    if enable_dbaasp:
                        kwargs_db: Dict[str, Any] = {"limit": max_remote_records}
                        if dbaasp_offset > 0:
                            kwargs_db["offset"] = dbaasp_offset
                        if dbaasp_target_group and dbaasp_target_group != "All":
                            kwargs_db["target_group"] = dbaasp_target_group
                        if not fetch_dbaasp_cards:
                            kwargs_db["fetch_cards"] = False
                        dbaasp_recs, msg = await self._fetch_dbaasp_async(client, **kwargs_db)
                        messages.append(msg)
                        remote_records.extend(dbaasp_recs)
                    if enable_apd3:
                        apd_recs, a_msg = await self._fetch_apd3_async(client, limit=max_remote_records * 5)
                        messages.append(a_msg)
                        remote_records.extend(apd_recs)
                    if enable_cancerppd:
                        cp_recs, c_msg = await self._fetch_cancerppd2_async(client, limit=max_remote_records * 5)
                        messages.append(c_msg)
                        remote_records.extend(cp_recs)
                    if enable_dramp:
                        dramp_recs, d_msg = await self._fetch_dramp_async(
                            client, limit=max(5, max_remote_records // 2)
                        )
                        messages.append(d_msg)
                        remote_records.extend(dramp_recs)
            except Exception as exc:
                messages.append(f"Aviso cliente asíncrono httpx: {exc}")
        elif not HAS_HTTPX:
            messages.append("httpx no disponible; usando sincronización de respaldo local.")

        remote_live_count = len(remote_records)
        used_fallback = False
        if not remote_records:
            used_fallback = True
            remote_records = list(self.FALLBACK_REMOTE_RECORDS)
            messages.append(
                f"Fallback local activado: {len(remote_records)} registros verificados (DBAASP/DRAMP/CancerPPD/APD3)."
            )

        added_remote = self.vault.ingest_raw_records(
            remote_records,
            force_recalculate=False,
            enrich_existing=True,
        )
        total_now = self.vault.count_entries()

        return {
            "status": "completed",
            "used_fallback": used_fallback,
            "remote_live_count": remote_live_count,
            "new_local_entries": local_scan["new_entries_added"],
            "new_remote_entries": added_remote,
            "total_in_vault": total_now,
            "dbaasp_offset": max(0, int(dbaasp_offset)),
            "enable_dramp": bool(enable_dramp),
            "enable_dbaasp": bool(enable_dbaasp),
            "enable_apd3": bool(enable_apd3),
            "enable_cancerppd": bool(enable_cancerppd),
            "messages": messages,
        }

    def sync_all_blocking(
        self,
        max_remote_records: int = 30,
        enable_dramp: bool = False,
        dbaasp_offset: int = 0,
        enable_dbaasp: bool = True,
        enable_apd3: bool = False,
        enable_cancerppd: bool = False,
        dbaasp_target_group: Optional[str] = None,
        fetch_dbaasp_cards: bool = True,
    ) -> Dict[str, Any]:
        """Envoltorio síncrono seguro para ejecutar `sync_all_async` desde Streamlit o CLI."""
        coro_kwargs: Dict[str, Any] = {
            "max_remote_records": max_remote_records,
            "enable_dramp": enable_dramp,
            "dbaasp_offset": dbaasp_offset,
            "enable_dbaasp": enable_dbaasp,
            "enable_apd3": enable_apd3,
            "enable_cancerppd": enable_cancerppd,
            "dbaasp_target_group": dbaasp_target_group,
            "fetch_dbaasp_cards": fetch_dbaasp_cards,
        }
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, self.sync_all_async(**coro_kwargs))
                return future.result(timeout=max(self.timeout_sec + 25.0, 60.0))
        return asyncio.run(self.sync_all_async(**coro_kwargs))


# =====================================================================
# 3. HOMOLOGÍA (BIOPYTHON / LEVENSHTEIN) Y BÚSQUEDA DE VECINOS (k-NN)
# =====================================================================


def compute_levenshtein_distance(seq1: str, seq2: str) -> int:
    """Calcula la distancia exacta de edición de Levenshtein entre dos secuencias de aminoácidos."""
    if seq1 == seq2:
        return 0
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        c1 = seq1[i - 1]
        for j in range(1, m + 1):
            cost = 0 if c1 == seq2[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,       # eliminación
                curr[j - 1] + 1,   # inserción
                prev[j - 1] + cost # sustitución
            )
        prev, curr = curr, prev
    return prev[m]


_GLOBAL_IDENTITY_ALIGNER = PairwiseAligner()
_GLOBAL_IDENTITY_ALIGNER.mode = "global"
_GLOBAL_IDENTITY_ALIGNER.match_score = 1.0
_GLOBAL_IDENTITY_ALIGNER.mismatch_score = 0.0
_GLOBAL_IDENTITY_ALIGNER.open_gap_score = -0.5
_GLOBAL_IDENTITY_ALIGNER.extend_gap_score = -0.2


def compute_pairwise_identity_pct(seq1: str, seq2: str) -> float:
    """
    Calcula el porcentaje exacto de identidad de residuos alineados mediante alineamiento
    global Needleman-Wunsch (Biopython PairwiseAligner).
    """
    if not seq1 or not seq2:
        return 0.0
    if seq1 == seq2:
        return 100.0
    alignment = _GLOBAL_IDENTITY_ALIGNER.align(seq1, seq2)[0]
    aligned_len = max(alignment.shape[1], max(len(seq1), len(seq2)))
    matches = 0
    for (s1, e1), (s2, e2) in zip(*alignment.aligned):
        seg_len = min(e1 - s1, e2 - s2)
        for k in range(seg_len):
            if seq1[s1 + k] == seq2[s2 + k]:
                matches += 1
    pct = min(100.0, max(0.0, (matches / max(aligned_len, 1)) * 100.0))
    return round(pct, 1)


def find_nearest_neighbors(
    query_record: PeptideRecord,
    db_df: pd.DataFrame,
    k: int = 10,
    feature_cols: Optional[Sequence[str]] = None,
    metric: str = "euclidean",
) -> List[NeighborHit]:
    """
    Busca los k vecinos más cercanos a `query_record` en `db_df` usando scikit-learn
    `NearestNeighbors` sobre descriptores del Módulo 1 estandarizados ajustando el
    `StandardScaler` exclusivamente sobre `db_df` (sin fuga de escala por consulta).
    """
    if db_df.empty:
        return []

    features = [
        c for c in (feature_cols or DEFAULT_KNN_FEATURES) if c in db_df.columns
    ]
    if not features:
        features = ["net_charge_ph7_4", "mu_h", "hydrophobic_ratio", "aliphatic_index"]

    q_flat = query_record.to_flat_dict()
    q_vec = np.array([[float(q_flat.get(col, 0.0)) for col in features]], dtype=float)
    db_mat = db_df[features].fillna(0.0).to_numpy(dtype=float)

    # Ajustar el escalador únicamente sobre la base de datos de referencia (sin fuga por query)
    scaler = StandardScaler()
    db_scaled = scaler.fit_transform(db_mat)
    q_scaled = scaler.transform(q_vec)

    n_neighbors = min(max(1, k), len(db_df))
    nn_model = NearestNeighbors(n_neighbors=n_neighbors, metric=metric)
    nn_model.fit(db_scaled)
    distances, indices = nn_model.kneighbors(q_scaled)

    hits: List[NeighborHit] = []
    q_seq = query_record.canonical_sequence

    for dist_val, row_idx in zip(distances[0], indices[0]):
        row = db_df.iloc[int(row_idx)]
        db_seq = str(row["sequence"])
        lev = compute_levenshtein_distance(q_seq, db_seq)
        ident_pct = compute_pairwise_identity_pct(q_seq, db_seq)

        hits.append(
            NeighborHit(
                query_name=query_record.name,
                db_id=str(row["db_id"]),
                neighbor_name=str(row["name"]),
                sequence=db_seq,
                source_db=str(row["source_db"]),
                activity_category=str(row["activity_category"]),
                target_organisms=str(row.get("target_organisms", "")),
                descriptor_distance=round(float(dist_val), 3),
                sequence_identity_pct=ident_pct,
                levenshtein_distance=int(lev),
                mw=round(float(row["mw"]), 2),
                net_charge_ph7_4=round(float(row["net_charge_ph7_4"]), 2),
                mu_h=round(float(row["mu_h"]), 3),
                hydrophobic_ratio=round(float(row["hydrophobic_ratio"]), 3),
                aliphatic_index=round(float(row["aliphatic_index"]), 2),
                boman_index=round(float(row["boman_index"]), 2),
                reported_mic_um=_safe_float(row.get("reported_mic_um")),
                reported_ic50_um=_safe_float(row.get("reported_ic50_um")),
                reported_hc50_um=_safe_float(row.get("reported_hc50_um")),
            )
        )

    return hits


# =====================================================================
# 4. TOPOLOGÍA DEL ESPACIO QUÍMICO (UMAP / t-SNE / PCA + KOHONEN SOM)
# =====================================================================


def _stratified_subsample_vault_df(
    db_df: pd.DataFrame,
    max_rows: int = 1500,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Muestrea estratificadamente `db_df` hasta `max_rows` para mantener las proyecciones
    UMAP/KDE/SOM rápidas ante bóvedas grandes (>1,500 péptidos), priorizando registros
    con evidencia cuantitativa experimental (MIC/IC50/HC50) y repartiendo el resto por categoría.
    """
    if db_df.empty or len(db_df) <= max_rows or max_rows <= 0:
        return db_df

    rng = np.random.default_rng(random_state)
    has_quant = pd.Series(False, index=db_df.index)
    for col in ("reported_mic_um", "reported_ic50_um", "reported_hc50_um"):
        if col in db_df.columns:
            has_quant = has_quant | db_df[col].notna()
    is_wetlab = (
        db_df["source_db"].astype(str).str.startswith("WetLab")
        if "source_db" in db_df.columns
        else pd.Series(False, index=db_df.index)
    )
    priority_mask = has_quant | is_wetlab

    priority_df = db_df.loc[priority_mask]
    rest_df = db_df.loc[~priority_mask]

    priority_cap = max(1, int(max_rows * 0.65))
    chosen_parts: List[pd.DataFrame] = []
    if len(priority_df) <= priority_cap:
        chosen_parts.append(priority_df)
        rem = max_rows - len(priority_df)
    else:
        idx_p = rng.choice(priority_df.index.to_numpy(), size=priority_cap, replace=False)
        chosen_parts.append(priority_df.loc[idx_p])
        rem = max_rows - priority_cap

    if rem > 0 and not rest_df.empty:
        if len(rest_df) <= rem:
            chosen_parts.append(rest_df)
        elif "activity_category" in rest_df.columns:
            counts = rest_df["activity_category"].value_counts()
            total_rest = float(len(rest_df))
            for cat, cnt in counts.items():
                take = max(1, int(round(rem * (float(cnt) / total_rest))))
                sub = rest_df[rest_df["activity_category"] == cat]
                take = min(take, len(sub))
                sel = rng.choice(sub.index.to_numpy(), size=take, replace=False)
                chosen_parts.append(sub.loc[sel])
        else:
            sel = rng.choice(rest_df.index.to_numpy(), size=rem, replace=False)
            chosen_parts.append(rest_df.loc[sel])

    out_df = pd.concat(chosen_parts, axis=0).drop_duplicates(subset=["entry_key"] if "entry_key" in db_df.columns else None)
    if len(out_df) > max_rows:
        out_df = out_df.sample(n=max_rows, random_state=random_state)
    return out_df.reset_index(drop=True)


def compute_2d_manifold_projection(
    db_df: pd.DataFrame,
    pool_records: Sequence[PeptideRecord],
    feature_cols: Optional[Sequence[str]] = None,
    method: str = "umap",
    random_state: int = 42,
    max_db_points: int = 1500,
) -> Tuple[pd.DataFrame, str]:
    """
    Proyecta conjuntamente las secuencias de la base de datos (`db_df`) y el pool activo
    (`pool_records`) en un mapa 2D continuo usando UMAP (si está instalado), t-SNE o PCA.
    Retorna un DataFrame unificado con columnas (`proj_x`, `proj_y`, `group_type`, `activity_category`, etc.)
    y el nombre del método efectivamente utilizado.
    """
    db_proj_df = _stratified_subsample_vault_df(db_df, max_rows=max_db_points, random_state=random_state)
    features = [
        c for c in (feature_cols or DEFAULT_KNN_FEATURES) if c in db_proj_df.columns
    ]
    if len(features) < 2:
        features = ["net_charge_ph7_4", "mu_h", "hydrophobic_ratio", "aliphatic_index"]

    rows: List[Dict[str, Any]] = []
    for _, r in db_proj_df.iterrows():
        entry_dict: Dict[str, Any] = {
            "id": str(r["db_id"]),
            "name": str(r["name"]),
            "sequence": str(r["sequence"]),
            "source_db": str(r["source_db"]),
            "activity_category": str(r["activity_category"]),
            "group_type": "Database",
            "is_pool": False,
        }
        for f in features:
            entry_dict[f] = float(r.get(f, 0.0))
        rows.append(entry_dict)

    for rec in pool_records:
        flat = rec.to_flat_dict()
        entry_dict = {
            "id": rec.id,
            "name": rec.name,
            "sequence": rec.canonical_sequence,
            "source_db": f"Pool ({rec.generation})",
            "activity_category": (
                "Candidato Viable (Pool)"
                if rec.functional.passes_exclusion_filters
                else "Candidato Excluido (Pool)"
            ),
            "group_type": "ActivePool",
            "is_pool": True,
        }
        for f in features:
            entry_dict[f] = float(flat.get(f, 0.0))
        rows.append(entry_dict)

    combined_df = pd.DataFrame(rows)
    if combined_df.empty:
        return combined_df, "None"

    n_db = len(db_proj_df)
    n_pool = len(pool_records)
    db_mat = combined_df.iloc[:n_db][features].fillna(0.0).to_numpy(dtype=float)
    pool_mat = combined_df.iloc[n_db:][features].fillna(0.0).to_numpy(dtype=float) if n_pool > 0 else np.empty((0, len(features)))

    # Ajustar StandardScaler exclusivamente sobre la base de datos de referencia (coordenadas estables)
    scaler = StandardScaler()
    db_scaled = scaler.fit_transform(db_mat) if n_db > 0 else np.empty((0, len(features)))
    pool_scaled = scaler.transform(pool_mat) if n_pool > 0 else np.empty((0, len(features)))

    req_method = method.strip().lower()
    used_method = "PCA (2D)"
    coords: np.ndarray

    if req_method == "umap" and HAS_UMAP and n_db >= 6:
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=min(12, max(2, n_db - 1)),
            min_dist=0.2,
            random_state=random_state,
            n_jobs=1,
        )
        db_coords = reducer.fit_transform(db_scaled)
        if n_pool > 0:
            pool_coords = reducer.transform(pool_scaled)
            coords = np.vstack([db_coords, pool_coords])
        else:
            coords = db_coords
        used_method = "UMAP (DB-fit congelado + transform)"
    elif req_method in ("umap", "tsne") and len(combined_df) >= 6:
        mat_scaled = np.vstack([db_scaled, pool_scaled]) if n_pool > 0 else db_scaled
        perplexity = min(15.0, max(2.0, float(len(combined_df) - 1) / 3.0))
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=random_state,
        )
        coords = tsne.fit_transform(mat_scaled)
        used_method = (
            "t-SNE Conjunto (Respaldo de UMAP)"
            if req_method == "umap"
            else "t-SNE (Proyección Conjunta)"
        )
    else:
        pca = PCA(n_components=2, random_state=random_state)
        db_coords = pca.fit_transform(db_scaled)
        if n_pool > 0:
            pool_coords = pca.transform(pool_scaled)
            coords = np.vstack([db_coords, pool_coords])
        else:
            coords = db_coords
        var_pct = float(np.sum(pca.explained_variance_ratio_) * 100.0)
        used_method = f"PCA DB-fit ({var_pct:.1f}% varianza explicada)"

    combined_df["proj_x"] = np.round(coords[:, 0], 3)
    combined_df["proj_y"] = np.round(coords[:, 1], 3)
    return combined_df, used_method


def compute_som_grid_analysis(
    db_df: pd.DataFrame,
    pool_records: Sequence[PeptideRecord],
    feature_cols: Optional[Sequence[str]] = None,
    grid_size: Tuple[int, int] = (6, 6),
    num_iterations: int = 350,
    random_seed: int = 42,
    targeting_mode: str = "MIXED_DUAL",
    max_db_points: int = 1500,
) -> Dict[str, Any]:
    """
    Entrena un Mapa Autoorganizado de Kohonen (MiniSom) sobre los descriptores M1
    estandarizados de la base de datos y detecta zonas vecinas subexploradas ponderando
    evidencia experimental real (MIC, IC50, HC50) y el modo de direccionamiento activo.
    """
    db_df = _stratified_subsample_vault_df(db_df, max_rows=max_db_points, random_state=random_seed)
    features = [
        c for c in (feature_cols or DEFAULT_KNN_FEATURES) if c in db_df.columns
    ]
    if len(features) < 2:
        features = ["net_charge_ph7_4", "mu_h", "hydrophobic_ratio", "aliphatic_index"]

    nx, ny = grid_size
    db_mat = db_df[features].fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler()
    db_scaled = scaler.fit_transform(db_mat)

    if HAS_MINISOM and len(db_scaled) >= 4:
        som = MiniSom(
            x=nx,
            y=ny,
            input_len=len(features),
            sigma=1.2,
            learning_rate=0.45,
            random_seed=random_seed,
        )
        som.pca_weights_init(db_scaled)
        som.train_random(db_scaled, num_iteration=num_iterations)
        weights_scaled = som.get_weights()  # shape (nx, ny, n_features)

        def _get_bmu(vec_s: np.ndarray) -> Tuple[int, int]:
            w = som.winner(vec_s)
            return int(w[0]), int(w[1])

    else:
        pca = PCA(n_components=2, random_state=random_seed)
        pts = pca.fit_transform(db_scaled)
        x_bins = np.linspace(pts[:, 0].min() - 0.5, pts[:, 0].max() + 0.5, nx)
        y_bins = np.linspace(pts[:, 1].min() - 0.5, pts[:, 1].max() + 0.5, ny)
        weights_scaled = np.zeros((nx, ny, len(features)), dtype=float)
        for ix in range(nx):
            for iy in range(ny):
                pt_2d = np.array([[x_bins[ix], y_bins[iy]]])
                weights_scaled[ix, iy, :] = pca.inverse_transform(pt_2d)[0]

        def _get_bmu(vec_s: np.ndarray) -> Tuple[int, int]:
            diffs = np.linalg.norm(weights_scaled - vec_s, axis=2)
            idx = np.unravel_index(np.argmin(diffs), (nx, ny))
            return int(idx[0]), int(idx[1])

    occupancy_grid = np.zeros((nx, ny), dtype=int)
    cat_score_accum = np.zeros((nx, ny), dtype=float)
    node_peptides: Dict[Tuple[int, int], List[str]] = {
        (ix, iy): [] for ix in range(nx) for iy in range(ny)
    }

    if targeting_mode == "AMP_FOCUSED":
        cat_weight_map = {"Dual AMP+ACP": 0.95, "AMP": 1.0, "ACP": 0.45, "Hemolytic/Toxic": -0.75}
        target_charge, charge_span, target_hr = 5.8, 4.8, 0.44
    elif targeting_mode == "ACP_FOCUSED":
        cat_weight_map = {"Dual AMP+ACP": 0.95, "ACP": 1.0, "AMP": 0.45, "Hemolytic/Toxic": -0.75}
        target_charge, charge_span, target_hr = 6.8, 4.5, 0.45
    else:
        cat_weight_map = {"Dual AMP+ACP": 1.0, "ACP": 0.85, "AMP": 0.70, "Hemolytic/Toxic": -0.70}
        target_charge, charge_span, target_hr = 6.5, 5.0, 0.45

    db_bmus: List[Tuple[int, int]] = []
    for idx, vec_s in enumerate(db_scaled):
        bmu = _get_bmu(vec_s)
        db_bmus.append(bmu)
        occupancy_grid[bmu[0], bmu[1]] += 1
        row_db = db_df.iloc[idx]
        cat = str(row_db["activity_category"])
        ev_score = cat_weight_map.get(cat, 0.5)
        # Ponderación por evidencia experimental real (MIC / IC50 / HC50)
        mic = _safe_float(row_db.get("reported_mic_um"))
        ic50 = _safe_float(row_db.get("reported_ic50_um"))
        hc50 = _safe_float(row_db.get("reported_hc50_um"))
        if mic is not None and mic <= 10.0:
            ev_score += 0.15
        if ic50 is not None and ic50 <= 15.0:
            ev_score += 0.15
        if hc50 is not None:
            if hc50 >= 120.0:
                ev_score += 0.15
            elif hc50 < 60.0:
                ev_score -= 0.35
        cat_score_accum[bmu[0], bmu[1]] += float(np.clip(ev_score, -1.0, 1.3))
        node_peptides[bmu].append(str(row_db["name"]))

    pool_bmus: List[Dict[str, Any]] = []
    for rec in pool_records:
        flat = rec.to_flat_dict()
        vec = np.array([[float(flat.get(f, 0.0)) for f in features]], dtype=float)
        vec_s = scaler.transform(vec)[0]
        bmu = _get_bmu(vec_s)
        pool_bmus.append(
            {
                "id": rec.id,
                "name": rec.name,
                "bmu_x": bmu[0],
                "bmu_y": bmu[1],
                "passes_filters": rec.functional.passes_exclusion_filters,
            }
        )

    weights_flat_scaled = weights_scaled.reshape(-1, len(features))
    weights_real = scaler.inverse_transform(weights_flat_scaled).reshape(nx, ny, len(features))

    potential_grid = np.zeros((nx, ny), dtype=float)
    hotspots: List[UnexploredHotspot] = []
    sparse_db_warning = len(db_df) < (nx * ny * 3)

    for ix in range(nx):
        for iy in range(ny):
            real_vec = weights_real[ix, iy]
            desc_map = {features[i]: round(float(real_vec[i]), 3) for i in range(len(features))}

            charge = desc_map.get("net_charge_ph7_4", 6.0)
            mu_h = desc_map.get("mu_h", 0.60)
            hr = desc_map.get("hydrophobic_ratio", 0.45)
            aliph = desc_map.get("aliphatic_index", 95.0)
            boman = desc_map.get("boman_index", 0.3)

            charge_score = max(0.0, 1.0 - abs(charge - target_charge) / charge_span)
            muh_score = min(1.0, max(0.0, (mu_h - 0.25) / 0.50))
            hr_score = max(0.0, 1.0 - abs(hr - target_hr) / 0.24)
            intrinsic_potential = 0.38 * charge_score + 0.34 * muh_score + 0.28 * hr_score

            # Ponderar evidencia experimental de neuronas vecinas ocupadas (soporte mínimo requerido)
            neighbor_bonus = 0.0
            n_count = 0
            nearest_names: List[str] = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nix, niy = ix + dx, iy + dy
                    if 0 <= nix < nx and 0 <= niy < ny:
                        occ = occupancy_grid[nix, niy]
                        if occ > 0:
                            neighbor_bonus += cat_score_accum[nix, niy] / occ
                            n_count += 1
                            nearest_names.extend(node_peptides[(nix, niy)][:2])

            if n_count > 0:
                neighbor_bonus = neighbor_bonus / n_count

            combined_pot = float(
                np.clip(0.55 * intrinsic_potential + 0.45 * max(0.0, neighbor_bonus), 0.0, 1.0)
            )
            potential_grid[ix, iy] = round(combined_pot, 3)

            occ_here = int(occupancy_grid[ix, iy])
            # Requerir al menos 1 vecino real ocupado para evitar bordes sin soporte muestral
            if occ_here <= 1 and n_count >= 1 and combined_pot >= 0.52 and 3.0 <= charge <= 10.0 and mu_h >= 0.42:
                caveat = " [Nota: DB pequeña — validar contra vecindario]" if sparse_db_warning else ""
                rationale = (
                    f"Neurona SOM ({ix},{iy}) subexplorada (ocupación={occ_here}, vecinos={n_count}) "
                    f"[{targeting_mode}]: Carga~{charge:+.2f}, μH~{mu_h:.2f}, HR~{hr:.2f}, "
                    f"Alifático~{aliph:.1f}, Boman~{boman:.2f}.{caveat}"
                )
                hotspots.append(
                    UnexploredHotspot(
                        hotspot_id=f"HS-{ix}{iy}",
                        som_node=(ix, iy),
                        proj_x=float(ix),
                        proj_y=float(iy),
                        occupancy_count=occ_here,
                        potential_score=round(combined_pot, 3),
                        target_descriptors=desc_map,
                        nearest_known_peptides=list(dict.fromkeys(nearest_names))[:4],
                        rationale=rationale,
                    )
                )

    hotspots.sort(key=lambda h: (-h.potential_score, h.occupancy_count))

    return {
        "grid_size": grid_size,
        "features": features,
        "occupancy_grid": occupancy_grid,
        "potential_grid": potential_grid,
        "weights_real": weights_real,
        "node_peptides": node_peptides,
        "pool_bmus": pool_bmus,
        "hotspots": hotspots[:8],
        "sparse_db_warning": sparse_db_warning,
        "targeting_mode": targeting_mode,
    }


# =====================================================================
# 5. VISUALIZACIONES INTERACTIVAS PLOTLY (MÓDULO 3)
# =====================================================================


def plot_chemical_space_manifold_2d(
    proj_df: pd.DataFrame,
    method_label: str,
    color_by: str = "activity_category",
    selected_ids: Optional[Sequence[str]] = None,
) -> go.Figure:
    """
    Construye el mapa interactivo 2D del espacio químico global (UMAP / t-SNE / PCA),
    diferenciando las categorías de las bases de datos públicas y resaltando encima
    los péptidos activos del usuario (`peptide_pool`).
    """
    fig = go.Figure()
    if proj_df.empty:
        return fig

    db_sub = proj_df[~proj_df["is_pool"]].copy()
    pool_sub = proj_df[proj_df["is_pool"]].copy()

    if color_by == "activity_category" or color_by not in proj_df.columns:
        for cat, color in ACTIVITY_CATEGORY_COLORS.items():
            sub = db_sub[db_sub["activity_category"] == cat]
            if sub.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=sub["proj_x"],
                    y=sub["proj_y"],
                    mode="markers",
                    name=f"DB: {cat} ({len(sub)})",
                    marker=dict(
                        size=10,
                        color=color,
                        opacity=0.82,
                        line=dict(color="#0F172A", width=1),
                    ),
                    text=sub["name"],
                    customdata=np.stack(
                        [sub["id"], sub["source_db"], sub["sequence"]], axis=-1
                    ),
                    hovertemplate=(
                        "<b>%{text}</b> (%{customdata[0]} — %{customdata[1]})<br>"
                        f"Categoría: {cat}<br>"
                        "Coord 2D: (%{x:.2f}, %{y:.2f})<br>"
                        "Secuencia: %{customdata[2]}<extra></extra>"
                    ),
                )
            )
    else:
        col_title = PLOTTABLE_DESCRIPTOR_LABELS.get(color_by, color_by)
        fig.add_trace(
            go.Scatter(
                x=db_sub["proj_x"],
                y=db_sub["proj_y"],
                mode="markers",
                name="Secuencias Base de Datos",
                marker=dict(
                    size=10,
                    color=db_sub[color_by],
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title=col_title, len=0.75),
                    opacity=0.85,
                    line=dict(color="#0F172A", width=1),
                ),
                text=db_sub["name"],
                customdata=np.stack(
                    [db_sub["id"], db_sub["source_db"], db_sub[color_by]], axis=-1
                ),
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]} — %{customdata[1]})<br>"
                    f"{col_title}: %{{customdata[2]:.2f}}<br>"
                    "Coord 2D: (%{x:.2f}, %{y:.2f})<extra></extra>"
                ),
            )
        )

    # Superponer el pool activo del usuario con marcadores destacados (Estrellas / Diamantes)
    if not pool_sub.empty:
        sel_set = set(selected_ids or [])
        is_sel = pool_sub["id"].isin(sel_set).to_numpy()
        pool_sizes = [22 if s else 16 for s in is_sel] if sel_set else 16
        pool_colors = ["#38BDF8" if s else "#F59E0B" for s in is_sel] if sel_set else "#F59E0B"
        pool_labels = [f"⭐ {n}" if s else n for n, s in zip(pool_sub["name"], is_sel)] if sel_set else pool_sub["name"]
        fig.add_trace(
            go.Scatter(
                x=pool_sub["proj_x"],
                y=pool_sub["proj_y"],
                mode="markers+text",
                name=f"⭐ Pool Activo ({len(pool_sub)})",
                text=pool_labels,
                textposition="top center",
                textfont=dict(size=11, color="#F8FAFC"),
                marker=dict(
                    symbol="star",
                    size=pool_sizes,
                    color=pool_colors,
                    line=dict(color="#FFFFFF", width=1.8),
                ),
                customdata=np.stack(
                    [pool_sub["activity_category"], pool_sub["sequence"], pool_sub["id"]], axis=-1
                ),
                hovertemplate=(
                    "<b>⭐ %{text} (Pool Activo)</b><br>"
                    "Estado: %{customdata[0]}<br>"
                    "Coord 2D: (%{x:.2f}, %{y:.2f})<br>"
                    "Secuencia: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Topología 2D del Espacio Químico — {method_label}",
            x=0.5,
            font=dict(size=15),
        ),
        xaxis_title="Dimensión Topológica 1",
        yaxis_title="Dimensión Topológica 2",
        template="plotly_dark",
        height=540,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=80, b=40),
    )
    return fig


def plot_som_kohonen_map(
    som_result: Dict[str, Any],
    metric_mode: str = "potential",
    selected_ids: Optional[Sequence[str]] = None,
) -> go.Figure:
    """
    Construye el mapa interactivo de la red neuronal autoorganizada de Kohonen (MiniSom),
    mostrando por cada neurona `(i, j)` su potencial bioactivo o densidad de ocupación,
    la ubicación de los péptidos del pool activo y los Hotspots inexplorados (`HS-ij`).
    """
    nx, ny = som_result["grid_size"]
    occ_grid: np.ndarray = som_result["occupancy_grid"]
    pot_grid: np.ndarray = som_result["potential_grid"]
    weights_real: np.ndarray = som_result["weights_real"]
    features: List[str] = som_result["features"]
    node_peptides: Dict[Tuple[int, int], List[str]] = som_result["node_peptides"]
    pool_bmus: List[Dict[str, Any]] = som_result["pool_bmus"]
    hotspots: List[UnexploredHotspot] = som_result["hotspots"]

    z_mat = pot_grid.T if metric_mode == "potential" else occ_grid.T.astype(float)
    colorbar_title = (
        "Potencial Dual AMP+ACP" if metric_mode == "potential" else "Nº Secuencias DB"
    )
    colorscale = "YlGnBu" if metric_mode == "potential" else "Blues"

    hover_texts: List[List[str]] = []
    text_labels: List[List[str]] = []

    hotspot_nodes = {h.som_node: h.hotspot_id for h in hotspots}

    for iy in range(ny):
        row_hover: List[str] = []
        row_label: List[str] = []
        for ix in range(nx):
            occ = int(occ_grid[ix, iy])
            pot = float(pot_grid[ix, iy])
            peps = node_peptides.get((ix, iy), [])
            pep_preview = ", ".join(peps[:4]) + ("..." if len(peps) > 4 else "")
            if not pep_preview:
                pep_preview = "Vacía (0 secuencias en DB)"

            desc_lines = []
            for f_i, f_name in enumerate(features[:5]):
                desc_lines.append(f"{f_name}: {weights_real[ix, iy, f_i]:.2f}")
            desc_str = " | ".join(desc_lines)

            hs_tag = hotspot_nodes.get((ix, iy), "")
            cell_txt = f"🎯 {hs_tag}\n(n={occ})" if hs_tag else f"n={occ}\n({pot:.2f})"
            row_label.append(cell_txt)

            row_hover.append(
                f"<b>Neurona SOM ({ix}, {iy})</b> "
                + (f"[{hs_tag} — ZONA INEXPLORADA]" if hs_tag else "")
                + f"<br>Ocupación DB: {occ} secuencia(s)"
                + f"<br>Potencial Anfipático Dual: {pot:.3f}"
                + f"<br>Prototipo M1: {desc_str}"
                + f"<br>Secuencias DB: {pep_preview}"
            )
        hover_texts.append(row_hover)
        text_labels.append(row_label)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_mat,
            x=[f"SOM_X{i}" for i in range(nx)],
            y=[f"SOM_Y{j}" for j in range(ny)],
            text=text_labels,
            texttemplate="%{text}",
            hovertext=hover_texts,
            hoverinfo="text",
            colorscale=colorscale,
            colorbar=dict(title=colorbar_title),
        )
    )

    # Marcar la ubicación de los péptidos del pool activo sobre la grilla SOM
    if pool_bmus:
        sel_set = set(selected_ids or [])
        is_sel = [str(b.get("id", "")) in sel_set for b in pool_bmus]
        sizes = [22 if s else 15 for s in is_sel] if sel_set else 15
        colors = ["#38BDF8" if s else "#F59E0B" for s in is_sel] if sel_set else "#F59E0B"
        labels = [f"⭐ {b['name']}" if s else b["name"] for b, s in zip(pool_bmus, is_sel)] if sel_set else [b["name"] for b in pool_bmus]
        fig.add_trace(
            go.Scatter(
                x=[f"SOM_X{b['bmu_x']}" for b in pool_bmus],
                y=[f"SOM_Y{b['bmu_y']}" for b in pool_bmus],
                mode="markers+text",
                name="⭐ Pool Activo (BMU)",
                text=labels,
                textposition="bottom center",
                textfont=dict(color="#FDE047", size=11),
                marker=dict(
                    symbol="star",
                    size=sizes,
                    color=colors,
                    line=dict(color="#0F172A", width=1.5),
                ),
            )
        )

    fig.update_layout(
        title=dict(
            text="Mapa Autoorganizado de Kohonen (MiniSom) — Ocupación vs. Hotspots Vacíos (🎯 HS)",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title="Coordenada Neuronal X (Kohonen SOM)",
        yaxis_title="Coordenada Neuronal Y (Kohonen SOM)",
        template="plotly_dark",
        height=540,
        margin=dict(l=40, r=40, t=75, b=40),
    )
    return fig


def plot_knn_distance_comparison(
    query_name: str, hits: Sequence[NeighborHit]
) -> go.Figure:
    """
    Visualiza los k vecinos más cercanos comparando la distancia euclidiana en el
    espacio de descriptores M1 frente al porcentaje de identidad de secuencia (Biopython).
    """
    fig = go.Figure()
    if not hits:
        return fig

    for cat, color in ACTIVITY_CATEGORY_COLORS.items():
        sub = [h for h in hits if h.activity_category == cat]
        if not sub:
            continue
        fig.add_trace(
            go.Scatter(
                x=[h.descriptor_distance for h in sub],
                y=[h.sequence_identity_pct for h in sub],
                mode="markers+text",
                name=cat,
                text=[h.neighbor_name for h in sub],
                textposition="top center",
                marker=dict(
                    size=13,
                    color=color,
                    line=dict(color="#FFFFFF", width=1.2),
                ),
                customdata=np.stack(
                    [
                        [h.db_id for h in sub],
                        [h.source_db for h in sub],
                        [h.levenshtein_distance for h in sub],
                        [h.sequence for h in sub],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]} — %{customdata[1]})<br>"
                    "Distancia Descriptores M1 (Z-score): %{x:.3f}<br>"
                    "Identidad Secuencia Global: %{y:.1f}%<br>"
                    "Distancia Edición Levenshtein: %{customdata[2]} aa<br>"
                    "Secuencia: %{customdata[3]}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Vecindario k-NN para {query_name}: Similitud Fisicoquímica (M1) vs. Identidad de Secuencia",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title="Distancia en Espacio de Descriptores M1 (Menor = Más similar fisicoquímicamente)",
        yaxis_title="Identidad Global de Secuencia (%) [Biopython]",
        template="plotly_dark",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=75, b=40),
    )
    return fig


# =====================================================================
# 6. FASE 3: HOTSPOTS POR KDE + CONVEX HULL EN ESPACIO DE EMBEDDINGS/UMAP
# =====================================================================


def _compute_experimental_evidence_weight(
    row: pd.Series,
    targeting_mode: str = "MIXED_DUAL",
) -> float:
    """
    Calcula un peso de evidencia experimental real en [-1.0, 1.35] a partir de la
    categoría y valores experimentales reportados (MIC, IC50, HC50).
    """
    if targeting_mode == "AMP_FOCUSED":
        cat_map = {"Dual AMP+ACP": 0.95, "AMP": 1.00, "ACP": 0.45, "Hemolytic/Toxic": -0.80}
    elif targeting_mode == "ACP_FOCUSED":
        cat_map = {"Dual AMP+ACP": 0.95, "ACP": 1.00, "AMP": 0.45, "Hemolytic/Toxic": -0.80}
    else:
        cat_map = {"Dual AMP+ACP": 1.00, "ACP": 0.85, "AMP": 0.72, "Hemolytic/Toxic": -0.75}

    score = float(cat_map.get(str(row.get("activity_category", "AMP")), 0.50))
    mic = _safe_float(row.get("reported_mic_um"))
    ic50 = _safe_float(row.get("reported_ic50_um"))
    hc50 = _safe_float(row.get("reported_hc50_um"))

    if mic is not None:
        if mic <= 8.0:
            score += 0.18
        elif mic <= 25.0:
            score += 0.08
        elif mic > 100.0:
            score -= 0.15
    if ic50 is not None:
        if ic50 <= 15.0:
            score += 0.18
        elif ic50 <= 40.0:
            score += 0.08
        elif ic50 > 120.0:
            score -= 0.15
    if hc50 is not None:
        if hc50 >= 120.0:
            score += 0.20
        elif hc50 < 60.0:
            score -= 0.40

    return float(np.clip(score, -1.0, 1.35))


def compute_kde_embedding_hotspots(
    db_df: pd.DataFrame,
    pool_records: Sequence[PeptideRecord],
    method: str = "umap",
    feature_cols: Optional[Sequence[str]] = None,
    use_plm_embeddings: bool = False,
    engine: Optional[Any] = None,
    targeting_mode: str = "MIXED_DUAL",
    grid_resolution: int = 32,
    min_neighbors: int = 3,
    max_hotspots: int = 8,
    random_state: int = 42,
    max_db_points: int = 1500,
) -> Dict[str, Any]:
    """
    Fase 3: Reemplaza la búsqueda en rejillas SOM dispersas por estimación continua
    de densidad kernel (Gaussian KDE) acotada al Convex Hull (Dominio de Aplicabilidad)
    sobre la proyección 2D (UMAP/PCA) en espacio híbrido de embeddings PLM + descriptores M1.

    Garantías metodológicas:
      1. Cero fuga de datos: escalador, PCA/UMAP, KDE y Convex Hull se ajustan exclusivamente
         sobre las secuencias reales de `db_df`; el `pool_records` solo se proyecta vía `.transform()`.
      2. Ningún hotspot se propone fuera del Convex Hull real de la base de datos.
      3. Cada hotspot exige soporte real mínimo (`>= min_neighbors` secuencias DB dentro del
         radio adaptativo de vecindad) y pondera evidencia experimental (MIC/IC50/HC50).
      4. Interpola las coordenadas reales de descriptores M1 mediante ponderación inversa a la
         distancia (IDW) para envío directo al Motor B (Panel 4).
    """
    db_df = _stratified_subsample_vault_df(db_df, max_rows=max_db_points, random_state=random_state)
    features = [c for c in (feature_cols or DEFAULT_KNN_FEATURES) if c in db_df.columns]
    if len(features) < 2:
        features = ["net_charge_ph7_4", "mu_h", "hydrophobic_ratio", "aliphatic_index"]

    if db_df.empty or len(db_df) < 4:
        return {
            "proj_df": pd.DataFrame(),
            "method_label": "Sin datos suficientes (n < 4)",
            "grid_x": np.array([]),
            "grid_y": np.array([]),
            "density_grid": np.array([[]]),
            "potential_grid": np.array([[]]),
            "hull_mask": np.array([[]], dtype=bool),
            "hull_xy": np.empty((0, 2)),
            "hotspots": [],
            "features": features,
            "targeting_mode": targeting_mode,
            "used_plm": False,
        }

    # 1. Construir matriz de características (DB + Pool), opcionalmente enriquecida con PLM
    db_phys = db_df[features].fillna(0.0).to_numpy(dtype=float)
    pool_valid = [r for r in pool_records if r.canonical_sequence]
    if pool_valid:
        pool_flats = [r.to_flat_dict() for r in pool_valid]
        pool_phys = np.array(
            [[float(fl.get(f, 0.0)) for f in features] for fl in pool_flats], dtype=float
        )
    else:
        pool_phys = np.empty((0, len(features)), dtype=float)

    used_plm = False
    plm_label = ""
    db_mat = db_phys
    pool_mat = pool_phys

    if use_plm_embeddings:
        try:
            from src.embeddings_plm import get_default_plm_engine

            plm_eng = engine or get_default_plm_engine()
            db_seqs = [str(s) for s in db_df["sequence"].tolist()]
            db_emb, backend_lbl = plm_eng.embed_sequences(db_seqs)
            n_pca_plm = max(2, min(16, db_emb.shape[0] - 2, db_emb.shape[1]))
            plm_pca = PCA(n_components=n_pca_plm, random_state=random_state)
            db_emb_red = plm_pca.fit_transform(db_emb)
            db_mat = np.hstack([db_phys, db_emb_red])
            if pool_valid:
                pool_emb, _ = plm_eng.embed_sequences([r.canonical_sequence for r in pool_valid])
                pool_emb_red = plm_pca.transform(pool_emb)
                pool_mat = np.hstack([pool_phys, pool_emb_red])
            else:
                pool_mat = np.empty((0, db_mat.shape[1]), dtype=float)
            used_plm = True
            plm_label = f" + {backend_lbl}"
        except Exception:
            used_plm = False
            db_mat = db_phys
            pool_mat = pool_phys

    scaler = StandardScaler()
    db_scaled = scaler.fit_transform(db_mat)
    pool_scaled = scaler.transform(pool_mat) if len(pool_mat) > 0 else np.empty((0, db_scaled.shape[1]))

    # 2. Proyección 2D congelada (fit sobre DB, transform sobre Pool)
    req_method = method.strip().lower()
    if req_method == "umap" and HAS_UMAP and len(db_scaled) >= 8:
        n_neighbors = min(15, max(4, len(db_scaled) // 4))
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=0.22,
            random_state=random_state,
            n_jobs=1,
        )
        db_coords = reducer.fit_transform(db_scaled)
        pool_coords = reducer.transform(pool_scaled) if len(pool_scaled) > 0 else np.empty((0, 2))
        method_label = f"UMAP DB-fit{plm_label} + KDE/ConvexHull"
    else:
        pca2 = PCA(n_components=2, random_state=random_state)
        db_coords = pca2.fit_transform(db_scaled)
        pool_coords = pca2.transform(pool_scaled) if len(pool_scaled) > 0 else np.empty((0, 2))
        var_pct = float(np.sum(pca2.explained_variance_ratio_) * 100.0)
        method_label = f"PCA DB-fit ({var_pct:.1f}% var){plm_label} + KDE/ConvexHull"

    # Construir DataFrame combinado para visualización
    db_rows: List[Dict[str, Any]] = []
    ev_weights = np.zeros(len(db_df), dtype=float)
    for idx, (_, row) in enumerate(db_df.iterrows()):
        ev_w = _compute_experimental_evidence_weight(row, targeting_mode=targeting_mode)
        ev_weights[idx] = ev_w
        entry = {
            "id": str(row["db_id"]),
            "name": str(row["name"]),
            "sequence": str(row["sequence"]),
            "source_db": str(row["source_db"]),
            "activity_category": str(row["activity_category"]),
            "is_pool": False,
            "evidence_weight": round(ev_w, 3),
            "proj_x": round(float(db_coords[idx, 0]), 4),
            "proj_y": round(float(db_coords[idx, 1]), 4),
        }
        for col in features:
            entry[col] = float(row.get(col, 0.0))
        db_rows.append(entry)

    pool_rows: List[Dict[str, Any]] = []
    for idx, rec in enumerate(pool_valid):
        fl = rec.to_flat_dict()
        entry = {
            "id": rec.id,
            "name": rec.name,
            "sequence": rec.canonical_sequence,
            "source_db": f"Pool (Gen_{rec.generation})",
            "activity_category": "Pool Activo (Viable)"
            if rec.functional.passes_exclusion_filters
            else "Pool Activo (Excluido)",
            "is_pool": True,
            "evidence_weight": float(rec.functional.desirability_score),
            "proj_x": round(float(pool_coords[idx, 0]), 4),
            "proj_y": round(float(pool_coords[idx, 1]), 4),
        }
        for col in features:
            entry[col] = float(fl.get(col, 0.0))
        pool_rows.append(entry)

    proj_df = pd.DataFrame(db_rows + pool_rows)

    # 3. Convex Hull (Frontera AD) y Gaussian KDE sobre db_coords
    pts_2d = np.asarray(db_coords, dtype=float)
    # Jitter determinista mínimo si hay puntos colineales o duplicados para evitar QHull singular
    rng = np.random.default_rng(random_state)
    pts_jitter = pts_2d + rng.normal(0.0, 1e-6, size=pts_2d.shape)

    hull_xy = np.empty((0, 2), dtype=float)
    delaunay: Optional[Delaunay] = None
    try:
        hull = ConvexHull(pts_jitter)
        hull_verts = pts_2d[hull.vertices]
        hull_xy = np.vstack([hull_verts, hull_verts[0]])
        delaunay = Delaunay(pts_jitter[hull.vertices])
    except Exception:
        delaunay = None

    x_min, x_max = float(pts_2d[:, 0].min()), float(pts_2d[:, 0].max())
    y_min, y_max = float(pts_2d[:, 1].min()), float(pts_2d[:, 1].max())
    pad_x = max(0.15, 0.08 * (x_max - x_min))
    pad_y = max(0.15, 0.08 * (y_max - y_min))

    res = max(12, int(grid_resolution))
    gx = np.linspace(x_min - pad_x, x_max + pad_x, res)
    gy = np.linspace(y_min - pad_y, y_max + pad_y, res)
    xx, yy = np.meshgrid(gx, gy)
    grid_pts = np.column_stack([xx.ravel(), yy.ravel()])

    # Máscara de pertenencia al Convex Hull
    if delaunay is not None:
        in_hull = (delaunay.find_simplex(grid_pts) >= 0).reshape(xx.shape)
    else:
        in_hull = np.ones(xx.shape, dtype=bool)

    # Gaussian KDE
    try:
        kde = gaussian_kde(pts_jitter.T)
        raw_dens = kde(grid_pts.T).reshape(xx.shape)
    except Exception:
        raw_dens = np.zeros(xx.shape, dtype=float)

    dens_in = raw_dens[in_hull]
    d_max = float(np.max(dens_in)) if dens_in.size > 0 and float(np.max(dens_in)) > 0 else 1.0
    density_norm = np.clip(raw_dens / d_max, 0.0, 1.0)

    # 4. Soporte real de vecinos (AD local) + evidencia experimental + IDW de descriptores M1
    k_eff = min(max(3, int(min_neighbors)), len(pts_2d))
    nn_2d = NearestNeighbors(n_neighbors=min(max(5, k_eff + 1), len(pts_2d)), metric="euclidean")
    nn_2d.fit(pts_2d)

    # Radio adaptativo basado en la distribución de distancias entre secuencias DB reales
    db_self_d, _ = nn_2d.kneighbors(pts_2d, n_neighbors=min(k_eff + 1, len(pts_2d)))
    median_knn_dist = float(np.median(db_self_d[:, -1])) if db_self_d.shape[1] > 1 else 1.0
    support_radius = max(0.25, 2.25 * median_knn_dist)

    grid_dists, grid_idxs = nn_2d.kneighbors(grid_pts, n_neighbors=min(max(5, k_eff), len(pts_2d)))
    potential_flat = np.full(grid_pts.shape[0], np.nan, dtype=float)
    candidates: List[Tuple[float, int, np.ndarray, np.ndarray]] = []

    in_hull_flat = in_hull.ravel()
    dens_flat = density_norm.ravel()

    for gi in range(grid_pts.shape[0]):
        if not in_hull_flat[gi]:
            continue
        dists = grid_dists[gi]
        idxs = grid_idxs[gi]
        n_within = int(np.sum(dists <= support_radius))
        if n_within < min_neighbors:
            potential_flat[gi] = 0.0
            continue

        # Evidencia experimental ponderada por distancia inversa
        w_idw = 1.0 / (dists + 1e-3)
        w_idw = w_idw / float(np.sum(w_idw))
        local_ev = float(np.sum(w_idw * ev_weights[idxs]))
        ev_norm = float(np.clip((local_ev + 0.4) / 1.6, 0.0, 1.0))

        # Penalizar puntos casi idénticos a un péptido ya existente (queremos huecos reales)
        min_d_ratio = float(min(1.0, dists[0] / max(0.15, 0.55 * median_knn_dist)))
        sparsity = float(np.clip(1.0 - dens_flat[gi], 0.0, 1.0))

        # Score compuesto: hueco real (sparsity + separación) + alta evidencia experimental vecina
        pot = float(np.clip((0.40 * sparsity + 0.15 * min_d_ratio + 0.45 * ev_norm), 0.0, 1.0))
        if local_ev <= 0.15:
            pot *= 0.35  # Bloquear zonas dominadas por péptidos hemolíticos/tóxicos
        potential_flat[gi] = round(pot, 4)

        if pot >= 0.50 and dens_flat[gi] <= 0.65 and dists[0] >= 0.18 * median_knn_dist:
            candidates.append((pot, gi, dists, idxs))

    potential_grid = potential_flat.reshape(xx.shape)

    # 5. Selección no-máxima (NMS espacial) para extraer hotspots diversos dentro del Convex Hull
    candidates.sort(key=lambda t: -t[0])
    min_sep = max(0.20, 0.65 * median_knn_dist)
    selected_coords: List[np.ndarray] = []
    hotspots: List[UnexploredHotspot] = []

    db_names_arr = db_df["name"].astype(str).tolist()
    for pot, gi, dists, idxs in candidates:
        pt = grid_pts[gi]
        if any(float(np.linalg.norm(pt - prev)) < min_sep for prev in selected_coords):
            continue

        w_idw = 1.0 / (dists + 1e-3)
        w_idw = w_idw / float(np.sum(w_idw))
        interp_vec = np.sum(w_idw[:, None] * db_phys[idxs], axis=0)
        desc_map = {features[j]: round(float(interp_vec[j]), 3) for j in range(len(features))}

        charge = desc_map.get("net_charge_ph7_4", 6.0)
        mu_h = desc_map.get("mu_h", 0.60)
        hr = desc_map.get("hydrophobic_ratio", 0.45)
        aliph = desc_map.get("aliphatic_index", 95.0)
        boman = desc_map.get("boman_index", 0.30)

        # Filtro biofísico mínimo de plausibilidad anfipática
        if not (2.0 <= charge <= 11.0 and mu_h >= 0.32):
            continue

        nearest_names = [db_names_arr[int(k)] for k in idxs[:4]]
        n_supp = int(np.sum(dists <= support_radius))
        local_dens = float(dens_flat[gi])

        selected_coords.append(pt)
        hs_idx = len(hotspots) + 1
        row_g, col_g = divmod(gi, res)
        hotspots.append(
            UnexploredHotspot(
                hotspot_id=f"KDE-{hs_idx:02d}",
                som_node=(int(col_g), int(row_g)),
                proj_x=round(float(pt[0]), 3),
                proj_y=round(float(pt[1]), 3),
                occupancy_count=0,
                potential_score=round(float(pot), 3),
                target_descriptors=desc_map,
                nearest_known_peptides=list(dict.fromkeys(nearest_names))[:4],
                rationale=(
                    f"Bolsillo KDE dentro del Convex Hull (densidad={local_dens:.2f}, soporte AD={n_supp} vecinos reales) "
                    f"[{targeting_mode}]: Carga~{charge:+.2f}, μH~{mu_h:.2f}, HR~{hr:.2f}, "
                    f"Alifático~{aliph:.1f}, Boman~{boman:.2f}."
                ),
            )
        )
        if len(hotspots) >= max_hotspots:
            break

    return {
        "proj_df": proj_df,
        "method_label": method_label,
        "grid_x": gx,
        "grid_y": gy,
        "density_grid": np.where(in_hull, np.round(density_norm, 4), np.nan),
        "potential_grid": potential_grid,
        "hull_mask": in_hull,
        "hull_xy": hull_xy,
        "hotspots": hotspots,
        "features": features,
        "targeting_mode": targeting_mode,
        "used_plm": used_plm,
        "support_radius": round(float(support_radius), 4),
    }


def plot_kde_chemical_space_hotspots(
    kde_result: Dict[str, Any],
    surface_mode: str = "potential",
    selected_ids: Optional[Sequence[str]] = None,
) -> go.Figure:
    """
    Visualiza el espacio químico 2D con superficie continua KDE acotada al Convex Hull (AD),
    secuencias DB por categoría, pool activo y hotspots `KDE-##` detectados.
    """
    fig = go.Figure()
    proj_df: pd.DataFrame = kde_result.get("proj_df", pd.DataFrame())
    if proj_df.empty:
        return fig

    gx = kde_result["grid_x"]
    gy = kde_result["grid_y"]
    z_grid = (
        kde_result["potential_grid"]
        if surface_mode == "potential"
        else kde_result["density_grid"]
    )
    cbar_title = (
        "Potencial KDE (Evidencia + Hueco)" if surface_mode == "potential" else "Densidad KDE (DB)"
    )
    cscale = "Viridis" if surface_mode == "potential" else "Blues"

    if gx.size > 0 and gy.size > 0:
        fig.add_trace(
            go.Contour(
                x=gx,
                y=gy,
                z=z_grid,
                colorscale=cscale,
                opacity=0.68,
                contours=dict(coloring="heatmap", showlabels=False),
                colorbar=dict(title=cbar_title, len=0.78),
                hovertemplate="Coord: (%{x:.2f}, %{y:.2f})<br>Valor KDE: %{z:.3f}<extra></extra>",
                name="Superficie KDE (Interior Convex Hull)",
                showscale=True,
            )
        )

    hull_xy = kde_result.get("hull_xy")
    if hull_xy is not None and len(hull_xy) >= 3:
        fig.add_trace(
            go.Scatter(
                x=hull_xy[:, 0],
                y=hull_xy[:, 1],
                mode="lines",
                name="Frontera AD (Convex Hull DB)",
                line=dict(color="#38BDF8", width=2.2, dash="dash"),
                hoverinfo="skip",
            )
        )

    db_sub = proj_df[~proj_df["is_pool"]]
    for cat, color in ACTIVITY_CATEGORY_COLORS.items():
        sub = db_sub[db_sub["activity_category"] == cat]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["proj_x"],
                y=sub["proj_y"],
                mode="markers",
                name=f"DB: {cat} ({len(sub)})",
                marker=dict(size=8, color=color, opacity=0.88, line=dict(color="#0F172A", width=1)),
                text=sub["name"],
                customdata=np.stack([sub["id"], sub["source_db"], sub["evidence_weight"]], axis=-1),
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]} — %{customdata[1]})<br>"
                    f"Categoría: {cat}<br>"
                    "Peso Evidencia Exp.: %{customdata[2]:.2f}<extra></extra>"
                ),
            )
        )

    pool_sub = proj_df[proj_df["is_pool"]]
    if not pool_sub.empty:
        sel_set = set(selected_ids or [])
        is_sel = pool_sub["id"].isin(sel_set).to_numpy()
        fig.add_trace(
            go.Scatter(
                x=pool_sub["proj_x"],
                y=pool_sub["proj_y"],
                mode="markers+text",
                name=f"⭐ Pool Activo ({len(pool_sub)})",
                text=pool_sub["name"],
                textposition="top center",
                textfont=dict(size=10, color="#F8FAFC"),
                marker=dict(
                    symbol="star",
                    size=[20 if s else 15 for s in is_sel] if sel_set else 15,
                    color=["#38BDF8" if s else "#F59E0B" for s in is_sel] if sel_set else "#F59E0B",
                    line=dict(color="#FFFFFF", width=1.6),
                ),
                customdata=pool_sub["id"].astype(str).tolist(),
                hovertemplate="<b>⭐ %{text}</b><br>Coord: (%{x:.2f}, %{y:.2f})<extra></extra>",
            )
        )

    hotspots: List[UnexploredHotspot] = kde_result.get("hotspots", [])
    if hotspots:
        fig.add_trace(
            go.Scatter(
                x=[h.proj_x for h in hotspots],
                y=[h.proj_y for h in hotspots],
                mode="markers+text",
                name=f"🎯 Hotspots KDE-AD ({len(hotspots)})",
                text=[h.hotspot_id for h in hotspots],
                textposition="bottom center",
                textfont=dict(size=11, color="#22D3EE"),
                marker=dict(
                    symbol="diamond",
                    size=16,
                    color="#06B6D4",
                    line=dict(color="#FFFFFF", width=2.0),
                ),
                customdata=[h.rationale for h in hotspots],
                hovertemplate="<b>🎯 %{text}</b><br>%{customdata}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Espacio Químico Robusto — {kde_result.get('method_label', 'KDE + Convex Hull')}",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title="Dimensión Topológica 1",
        yaxis_title="Dimensión Topológica 2",
        template="plotly_dark",
        height=560,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=85, b=40),
    )
    return fig
