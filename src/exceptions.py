"""Excepciones de dominio tipadas para el pipeline PepDesign-Alpha."""

from __future__ import annotations

__all__ = [
    "PepDesignError",
    "SequenceValidationError",
    "PredictorUnavailableError",
    "ArtifactIntegrityError",
    "SchemaMigrationError",
]


class PepDesignError(Exception):
    """Excepción base del dominio bioinformático PepDesign-Alpha."""


class SequenceValidationError(PepDesignError, ValueError):
    """Error de validación química o sintáctica sobre secuencias o monómeros."""


class PredictorUnavailableError(PepDesignError, RuntimeError):
    """Error cuando un predictor externo o modelo ML requerido no está disponible."""


class ArtifactIntegrityError(PepDesignError, ValueError):
    """Error de integridad, corrupción o verificación SHA-256 de artefactos en disco."""


class SchemaMigrationError(PepDesignError, RuntimeError):
    """Error durante la validación de identificadores o migración de esquema DuckDB/SQLite."""
