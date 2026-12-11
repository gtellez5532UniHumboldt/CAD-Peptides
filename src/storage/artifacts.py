"""Verificación de integridad SHA-256 y contención de rutas para artefactos en disco."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib

from src.exceptions import ArtifactIntegrityError

logger = logging.getLogger(__name__)

ARTIFACT_MANIFEST_SCHEMA_VERSION = 1


def manifest_path_for(artifact_path: Path) -> Path:
    """Devuelve la ruta del manifiesto SHA-256 compañero para un artefacto."""
    p = Path(artifact_path)
    return p.with_name(f"{p.name}.sha256.json")


def compute_file_sha256(path: Path) -> str:
    """Calcula el digest SHA-256 hexadecimal leyendo el archivo por bloques."""
    p = Path(path)
    if not p.is_file():
        raise ArtifactIntegrityError(f"Artefacto inexistente o no es un archivo regular: {p}")
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_artifact_manifest(
    artifact_path: Path,
    *,
    artifact_type: str,
    schema_version: int = ARTIFACT_MANIFEST_SCHEMA_VERSION,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Escribe el manifiesto SHA-256 verificado junto al archivo del artefacto."""
    p = Path(artifact_path)
    sha256_hex = compute_file_sha256(p)
    manifest = {
        "schema_version": int(schema_version),
        "artifact_type": str(artifact_type),
        "filename": p.name,
        "sha256": sha256_hex,
        "size_bytes": int(p.stat().st_size),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": dict(extra_metadata or {}),
    }
    m_path = manifest_path_for(p)
    m_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return m_path


def verify_artifact_manifest(
    artifact_path: Path,
    *,
    expected_type: Optional[str] = None,
    require_manifest: bool = False,
) -> bool:
    """Verifica el hash SHA-256 del artefacto contra su `.sha256.json` compañero."""
    p = Path(artifact_path)
    if not p.is_file():
        raise ArtifactIntegrityError(f"No se encontró el artefacto esperado: {p}")

    m_path = manifest_path_for(p)
    if not m_path.exists():
        if require_manifest:
            raise ArtifactIntegrityError(f"Falta el manifiesto SHA-256 obligatorio para {p}")
        logger.warning("Artefacto %s cargado sin manifiesto SHA-256 (modo legado)", p)
        return False

    try:
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactIntegrityError(f"Manifiesto SHA-256 corrupto para {p}: {exc}") from exc

    if not isinstance(manifest, dict) or not manifest.get("sha256"):
        raise ArtifactIntegrityError(f"Manifiesto SHA-256 incompleto en {m_path}")

    if expected_type is not None and str(manifest.get("artifact_type") or "") != str(expected_type):
        raise ArtifactIntegrityError(
            f"Tipo de artefacto inesperado en {m_path}: {manifest.get('artifact_type')!r} != {expected_type!r}"
        )

    expected_hash = str(manifest["sha256"]).strip().lower()
    actual_hash = compute_file_sha256(p).lower()
    if not hmac.compare_digest(expected_hash, actual_hash):
        raise ArtifactIntegrityError(
            f"Fallo de verificación SHA-256 en {p}: esperado {expected_hash[:12]}..., obtenido {actual_hash[:12]}..."
        )
    return True


def save_verified_joblib(
    obj: Any,
    path: Path,
    *,
    artifact_type: str,
    schema_version: int = ARTIFACT_MANIFEST_SCHEMA_VERSION,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Serializa un objeto con `joblib` y registra su manifiesto SHA-256 compañero."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, out_path)
    write_artifact_manifest(
        out_path,
        artifact_type=artifact_type,
        schema_version=schema_version,
        extra_metadata=extra_metadata,
    )
    return out_path


def load_verified_joblib(
    path: Path,
    *,
    expected_type: Optional[str] = None,
    expected_cls: Optional[type] = None,
    require_manifest: bool = False,
) -> Any:
    """Verifica el manifiesto SHA-256 antes de deserializar un archivo `joblib` confiable."""
    in_path = Path(path)
    verify_artifact_manifest(
        in_path,
        expected_type=expected_type,
        require_manifest=require_manifest,
    )
    obj = joblib.load(in_path)  # noqa: S301  # verified against SHA-256 manifest prior to load
    if expected_cls is not None and not isinstance(obj, expected_cls):
        raise ArtifactIntegrityError(
            f"Tipo de objeto deserializado inválido en {in_path}: {type(obj).__name__} != {expected_cls.__name__}"
        )
    return obj


def validate_path_within_root(target_path: Path, allowed_root: Path) -> Path:
    """Valida que `target_path` permanezca contenido dentro de `allowed_root`."""
    resolved_target = Path(target_path).resolve()
    resolved_root = Path(allowed_root).resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise ArtifactIntegrityError(
            f"Ruta fuera del directorio permitido: {resolved_target} no pertenece a {resolved_root}"
        )
    return resolved_target
