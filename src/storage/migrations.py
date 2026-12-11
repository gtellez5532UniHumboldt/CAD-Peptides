"""Runner declarativo de migraciones versionadas para almacenes DuckDB y SQLite."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Collection, List, Optional, Sequence, Tuple

from src.exceptions import SchemaMigrationError

logger = logging.getLogger(__name__)

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DEFAULT_ALLOWED_SQL_TYPES: Tuple[str, ...] = ("TEXT", "INTEGER", "DOUBLE", "REAL", "BOOLEAN")


@dataclass(frozen=True)
class Migration:
    """Definición inmutable de una migración de esquema versionada."""

    version: int
    name: str
    apply: Callable[[Any, bool], None]


def validate_sql_identifier(name: str, allowlist: Optional[Collection[str]] = None) -> str:
    """Valida que un identificador SQL cumpla `[A-Za-z_][A-Za-z0-9_]*` y la lista blanca."""
    ident = str(name or "").strip()
    if not _SAFE_IDENT_RE.fullmatch(ident):
        raise SchemaMigrationError(f"Identificador SQL inválido: {name!r}")
    if allowlist is not None and ident not in allowlist:
        raise SchemaMigrationError(f"Identificador SQL fuera de allowlist: {ident!r}")
    return ident


def build_in_placeholders(count: int) -> str:
    """Construye marcadores posicionales seguros `?, ?, ...` validando `count >= 1`."""
    if int(count) < 1:
        raise SchemaMigrationError(f"Número de placeholders inválido: {count}")
    return ", ".join(["?"] * int(count))


def safe_add_columns(
    conn: Any,
    table: str,
    columns: Sequence[Tuple[str, str]],
    *,
    is_duckdb: bool,
    allowed_tables: Collection[str],
    allowed_types: Collection[str] = DEFAULT_ALLOWED_SQL_TYPES,
) -> int:
    """Agrega columnas de forma idempotente validando tabla, columna y tipo contra listas blancas."""
    safe_table = validate_sql_identifier(table, allowlist=allowed_tables)
    normalized_types = {str(t).strip().upper() for t in allowed_types}
    added = 0

    existing_cols: set[str] = set()
    if not is_duckdb:
        rows = conn.execute(f"PRAGMA table_info({safe_table});").fetchall()  # noqa: S608  # validated allowlist
        existing_cols = {str(r[1]) for r in rows}

    for raw_col, raw_type in columns:
        safe_col = validate_sql_identifier(raw_col)
        col_type_upper = str(raw_type or "").strip().upper()
        if col_type_upper not in normalized_types:
            raise SchemaMigrationError(f"Tipo SQL no permitido en migración: {raw_type!r}")
        if is_duckdb:
            conn.execute(
                f"ALTER TABLE {safe_table} ADD COLUMN IF NOT EXISTS {safe_col} {col_type_upper};"  # noqa: S608
            )
            added += 1
        elif safe_col not in existing_cols:
            sqlite_type = "REAL" if col_type_upper == "DOUBLE" else col_type_upper
            conn.execute(
                f"ALTER TABLE {safe_table} ADD COLUMN {safe_col} {sqlite_type};"  # noqa: S608
            )
            existing_cols.add(safe_col)
            added += 1

    return added


def ensure_schema_version_table(conn: Any) -> None:
    """Crea la tabla `schema_version` si todavía no existe en la base conectada."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_version (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );
        """
    )


def get_current_schema_version(conn: Any) -> int:
    """Retorna la versión de esquema más alta aplicada, o `0` si la base es nueva."""
    ensure_schema_version_table(conn)
    row = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_version;").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def apply_migrations(
    conn: Any,
    migrations: Sequence[Migration],
    *,
    is_duckdb: bool,
) -> List[int]:
    """Ejecuta en orden ascendente las migraciones pendientes y registra su aplicación."""
    ensure_schema_version_table(conn)
    rows = conn.execute("SELECT version FROM schema_version;").fetchall()
    applied_versions = {int(r[0]) for r in rows}
    ordered = sorted(migrations, key=lambda m: int(m.version))

    newly_applied: List[int] = []
    for mig in ordered:
        ver = int(mig.version)
        if ver <= 0:
            raise SchemaMigrationError(f"Versión de migración inválida: {ver}")
        if ver in applied_versions:
            continue
        try:
            mig.apply(conn, bool(is_duckdb))
            now_utc = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO schema_version (version, name, applied_at) VALUES (?, ?, ?);",
                [ver, str(mig.name), now_utc],
            )
            applied_versions.add(ver)
            newly_applied.append(ver)
        except SchemaMigrationError:
            raise
        except Exception as exc:
            raise SchemaMigrationError(f"Fallo aplicando migración v{ver} ({mig.name}): {exc}") from exc

    if not is_duckdb and hasattr(conn, "commit"):
        conn.commit()
    return newly_applied
