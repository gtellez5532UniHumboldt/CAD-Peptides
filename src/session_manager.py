"""
Gestor de Persistencia de Sesiones para PepDesign-Alpha (src/session_manager.py).

Esquema v2.0:
- Elimina campos derivables voluminosos (`helical.wheel_points`) al serializar (~60% menos peso)
  y los recalcula determinísticamente al deserializar.
- Escritura atómica en disco (`.tmp` -> `os.replace`) para evitar corrupción en Windows.
- Validación de estructura con mensajes de error informativos ante JSON corrupto o incompleto.
- Compatibilidad retroactiva con sesiones guardadas en esquema v1.0.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.descriptors_mod1 import compute_helical_vector
from src.developability import compute_developability
from src.ingest_panel0 import load_monomer_dictionary
from src.models import (
    ChemicalModInfo,
    DevelopabilityReport,
    FilterConfig,
    FunctionalPrediction,
    HelicalVectorResult,
    PeptideRecord,
    PhysicochemicalDescriptors,
    ResidueWheelPoint,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SESSIONS_DIR = PROJECT_ROOT / "data" / "sessions"
SESSION_SCHEMA_VERSION = "2.0"


def _sanitize_session_name(name: str) -> str:
    """Limpia un nombre de sesión para generar un nombre de archivo seguro en Windows."""
    cleaned = re.sub(r"[^a-zA-Z0-9_\-\.]+", "_", (name or "").strip())
    cleaned = cleaned.strip("_.")
    return cleaned or f"sesion_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _reconstruct_peptide_record(
    raw: Dict[str, Any],
    monomer_dict: Optional[Dict[str, Any]] = None,
) -> PeptideRecord:
    """Reconstruye un PeptideRecord tipado desde un diccionario deserializado (v1.0 o v2.0)."""
    if not isinstance(raw, dict):
        raise ValueError("Cada elemento de 'peptide_pool' debe ser un objeto JSON válido.")

    chem_raw = raw.get("chem_info") or {}
    nnaa_pos_raw = chem_raw.get("non_natural_positions") or {}
    nnaa_pos = {int(k): str(v) for k, v in nnaa_pos_raw.items()}
    chem_info = ChemicalModInfo(
        raw_input=str(chem_raw.get("raw_input", "")),
        input_format=str(chem_raw.get("input_format", "FASTA")),
        n_term_mod=chem_raw.get("n_term_mod"),
        c_term_mod=chem_raw.get("c_term_mod"),
        residue_tokens=list(chem_raw.get("residue_tokens") or []),
        non_natural_positions=nnaa_pos,
        smiles=str(chem_raw.get("smiles", "")),
        biln=str(chem_raw.get("biln", "")),
        is_smiles_only=bool(chem_raw.get("is_smiles_only", False)),
        modification_signature=str(chem_raw.get("modification_signature", "")),
        rdkit_available=bool(chem_raw.get("rdkit_available", False)),
        exact_mw_atomic=float(chem_raw.get("exact_mw_atomic", 0.0)),
        crippen_logp=float(chem_raw.get("crippen_logp", 0.0)),
        crippen_mr=float(chem_raw.get("crippen_mr", 0.0)),
        tpsa=float(chem_raw.get("tpsa", 0.0)),
        fraction_csp3=float(chem_raw.get("fraction_csp3", 0.0)),
    )

    desc_raw = raw.get("descriptors") or {}
    descriptors = PhysicochemicalDescriptors(
        length=int(desc_raw.get("length", 0)),
        mw=float(desc_raw.get("mw", 0.0)),
        pi=float(desc_raw.get("pi", 0.0)),
        net_charge_ph7_4=float(desc_raw.get("net_charge_ph7_4", 0.0)),
        net_charge_ph7_0=float(desc_raw.get("net_charge_ph7_0", 0.0)),
        net_charge_ph6_4=float(desc_raw.get("net_charge_ph6_4", 0.0)),
        delta_charge_tumor_blood=float(desc_raw.get("delta_charge_tumor_blood", 0.0)),
        charge_density=float(desc_raw.get("charge_density", 0.0)),
        aliphatic_index=float(desc_raw.get("aliphatic_index", 0.0)),
        gravy=float(desc_raw.get("gravy", 0.0)),
        hydrophobicity_eisenberg=float(desc_raw.get("hydrophobicity_eisenberg", 0.0)),
        hydrophobic_ratio=float(desc_raw.get("hydrophobic_ratio", 0.0)),
        boman_index=float(desc_raw.get("boman_index", 0.0)),
        instability_index=float(desc_raw.get("instability_index", 0.0)),
        aromaticity=float(desc_raw.get("aromaticity", 0.0)),
        flexibility_avg=float(desc_raw.get("flexibility_avg", 0.0)),
        shannon_entropy=float(desc_raw.get("shannon_entropy", 0.0)),
        extinction_coeff_reduced=float(desc_raw.get("extinction_coeff_reduced", 0.0)),
        biosynthesis_energy_cost=float(desc_raw.get("biosynthesis_energy_cost", 0.0)),
        basic_fraction=float(desc_raw.get("basic_fraction", 0.0)),
        acidic_fraction=float(desc_raw.get("acidic_fraction", 0.0)),
        polar_neutral_fraction=float(desc_raw.get("polar_neutral_fraction", 0.0)),
        k_to_r_ratio=float(desc_raw.get("k_to_r_ratio", 0.0)),
        half_life_min=float(desc_raw.get("half_life_min", 0.0)),
        non_polar_pct=float(desc_raw.get("non_polar_pct", 0.0)),
        aa_counts=dict(desc_raw.get("aa_counts") or {}),
        aa_frequencies=dict(desc_raw.get("aa_frequencies") or {}),
    )

    canonical_seq = str(raw.get("canonical_sequence", ""))
    locked_positions = [int(p) for p in (raw.get("locked_positions") or [])]

    hel_raw = raw.get("helical") or {}
    wheel_pts = [
        ResidueWheelPoint(
            index=int(pt.get("index", 0)),
            token=str(pt.get("token", "")),
            canonical_aa=str(pt.get("canonical_aa", "")),
            angle_deg=float(pt.get("angle_deg", 0.0)),
            angle_rad=float(pt.get("angle_rad", 0.0)),
            x=float(pt.get("x", 0.0)),
            y=float(pt.get("y", 0.0)),
            hydrophobicity=float(pt.get("hydrophobicity", 0.0)),
            category=str(pt.get("category", "polar_neutral")),
            delta_phi_polar_deg=float(pt.get("delta_phi_polar_deg", 0.0)),
            delta_phi_apolar_deg=float(pt.get("delta_phi_apolar_deg", 0.0)),
            is_locked=bool(pt.get("is_locked", False)),
            is_modified=bool(pt.get("is_modified", False)),
            modification_name=str(pt.get("modification_name", "")),
        )
        for pt in (hel_raw.get("wheel_points") or [])
    ]
    if not wheel_pts and canonical_seq:
        eff_monomer_dict = monomer_dict if monomer_dict is not None else load_monomer_dictionary()
        raw_win = hel_raw.get("mu_h_window_size", 11)
        win_size = 11 if raw_win is None else int(raw_win)
        recomputed = compute_helical_vector(
            canonical_seq,
            angle_step_deg=float(hel_raw.get("angle_step_deg", 100.0)),
            window_size=win_size,
            locked_positions=locked_positions,
            chem_info=chem_info,
            non_natural_positions=nnaa_pos,
            monomer_dict=eff_monomer_dict,
        )
        helical = recomputed
    else:
        helical = HelicalVectorResult(
            angle_step_deg=float(hel_raw.get("angle_step_deg", 100.0)),
            mu_h=float(hel_raw.get("mu_h", 0.0)),
            mu_h_global=float(hel_raw.get("mu_h_global", hel_raw.get("mu_h", 0.0))),
            mu_h_window_size=int(hel_raw.get("mu_h_window_size", 11)),
            mu_x=float(hel_raw.get("mu_x", 0.0)),
            mu_y=float(hel_raw.get("mu_y", 0.0)),
            phi_apolar_deg=float(hel_raw.get("phi_apolar_deg", 0.0)),
            phi_polar_deg=float(hel_raw.get("phi_polar_deg", 180.0)),
            helix_propensity_pct=float(hel_raw.get("helix_propensity_pct", 0.0)),
            sec_struct_helix_frac=float(hel_raw.get("sec_struct_helix_frac", 0.0)),
            sec_struct_turn_frac=float(hel_raw.get("sec_struct_turn_frac", 0.0)),
            sec_struct_sheet_frac=float(hel_raw.get("sec_struct_sheet_frac", 0.0)),
            conformational_warnings=list(hel_raw.get("conformational_warnings") or []),
            wheel_points=wheel_pts,
        )
    if hel_raw.get("hydrophobic_moment_3d") is not None:
        helical.hydrophobic_moment_3d = float(hel_raw["hydrophobic_moment_3d"])
    if hel_raw.get("helix_content_3d_pct") is not None:
        helical.helix_content_3d_pct = float(hel_raw["helix_content_3d_pct"])
    if hel_raw.get("mean_plddt_3d") is not None:
        helical.mean_plddt_3d = float(hel_raw["mean_plddt_3d"])
    helical.structure_3d_backend = str(hel_raw.get("structure_3d_backend", ""))
    if hel_raw.get("structure_3d_is_fallback") is not None:
        helical.structure_3d_is_fallback = bool(hel_raw["structure_3d_is_fallback"])

    func_raw = raw.get("functional") or {}
    functional = FunctionalPrediction(
        acp_score=float(func_raw.get("acp_score", 0.0)),
        acp_ensemble_prob=float(func_raw.get("acp_ensemble_prob", 0.0)),
        anticp2_prob=float(func_raw.get("anticp2_prob", 0.0)),
        mlacp2_prob=float(func_raw.get("mlacp2_prob", 0.0)),
        xdeep_acpep_prob=float(func_raw.get("xdeep_acpep_prob", 0.0)),
        acp_bc_prob=float(func_raw.get("acp_bc_prob", 0.0)),
        ennaact_prob=float(func_raw.get("ennaact_prob", 0.0)),
        tissue_ic50_um=dict(func_raw.get("tissue_ic50_um") or {}),
        amp_probability=float(func_raw.get("amp_probability", 0.0)),
        amp_ensemble_prob=float(func_raw.get("amp_ensemble_prob", 0.0)),
        macrel_amp_prob=float(func_raw.get("macrel_amp_prob", 0.0)),
        ampeppy_prob=float(func_raw.get("ampeppy_prob", 0.0)),
        campr4_prob=float(func_raw.get("campr4_prob", 0.0)),
        dbaasp_pga_prob=float(func_raw.get("dbaasp_pga_prob", 0.0)),
        cpp_probability=float(func_raw.get("cpp_probability", 0.0)),
        toxicity_prob=float(func_raw.get("toxicity_prob", 0.0)),
        hemolysis_prob=float(func_raw.get("hemolysis_prob", 0.0)),
        tox_hemo_sum=float(func_raw.get("tox_hemo_sum", 0.0)),
        hc50_um=float(func_raw.get("hc50_um", 0.0)),
        estimated_ic50_um=float(func_raw.get("estimated_ic50_um", 15.0)),
        half_life_min=float(func_raw.get("half_life_min", 0.0)),
        selectivity_index=float(func_raw.get("selectivity_index", 0.0)),
        desirability_score=float(func_raw.get("desirability_score", 0.0)),
        passes_exclusion_filters=bool(func_raw.get("passes_exclusion_filters", False)),
        is_experimental_ref=bool(func_raw.get("is_experimental_ref", False)),
        filter_reasons=list(func_raw.get("filter_reasons") or []),
        merci_acp_motifs=list(func_raw.get("merci_acp_motifs") or []),
        merci_non_acp_motifs=list(func_raw.get("merci_non_acp_motifs") or []),
        strain_activities=dict(func_raw.get("strain_activities") or {}),
        connector_backends=dict(func_raw.get("connector_backends") or {}),
        prediction_source=str(func_raw.get("prediction_source", "QSAR_Heuristic_Local")),
        is_heuristic_fallback=bool(func_raw.get("is_heuristic_fallback", True)),
        anti_reward_hack_penalty=float(func_raw.get("anti_reward_hack_penalty", 0.0)),
        experimental_reference=func_raw.get("experimental_reference"),
        conformal_alpha=float(func_raw.get("conformal_alpha", 0.10)),
        acp_ci_low=float(func_raw.get("acp_ci_low", 0.0)),
        acp_ci_high=float(func_raw.get("acp_ci_high", 3.0)),
        amp_ci_low=float(func_raw.get("amp_ci_low", 0.0)),
        amp_ci_high=float(func_raw.get("amp_ci_high", 1.0)),
        hc50_ci_low=float(func_raw.get("hc50_ci_low", 0.0)),
        hc50_ci_high=float(func_raw.get("hc50_ci_high", 420.0)),
        tox_ci_high=float(func_raw.get("tox_ci_high", 1.0)),
        ad_distance=float(func_raw.get("ad_distance", 0.0)),
        ad_status=str(func_raw.get("ad_status", "Not_Evaluated")),
        plm_model_id=str(func_raw.get("plm_model_id", "")),
        conservative_desirability=float(func_raw.get("conservative_desirability", 0.0)),
        channel_predictions={str(k): float(v) for k, v in (func_raw.get("channel_predictions") or {}).items()},
        estimated_mic_um=float(func_raw.get("estimated_mic_um", 15.0)),
        epistemic_disagreement=float(func_raw.get("epistemic_disagreement", 0.0)),
        chemistry_gap_flags=list(func_raw.get("chemistry_gap_flags") or []),
        calibrated_by_family_id=str(func_raw.get("calibrated_by_family_id", "")),
        family_calibration_deltas={
            str(k): float(v) for k, v in (func_raw.get("family_calibration_deltas") or {}).items()
        },
        prediction_snapshot_pre_wetlab=(
            dict(func_raw["prediction_snapshot_pre_wetlab"])
            if isinstance(func_raw.get("prediction_snapshot_pre_wetlab"), dict)
            else None
        ),
    )

    dev_raw = raw.get("developability")
    if isinstance(dev_raw, dict) and dev_raw:
        developability = DevelopabilityReport(
            trypsin_sites=int(dev_raw.get("trypsin_sites", 0)),
            chymotrypsin_sites=int(dev_raw.get("chymotrypsin_sites", 0)),
            elastase_sites=int(dev_raw.get("elastase_sites", 0)),
            pepsin_sites=int(dev_raw.get("pepsin_sites", 0)),
            total_unprotected_cleavage_sites=int(dev_raw.get("total_unprotected_cleavage_sites", 0)),
            protected_cleavage_sites=int(dev_raw.get("protected_cleavage_sites", 0)),
            proteolysis_density_per_10aa=float(dev_raw.get("proteolysis_density_per_10aa", 0.0)),
            proteolysis_protection_pct=float(dev_raw.get("proteolysis_protection_pct", 0.0)),
            cleavage_positions={
                str(k): [int(p) for p in v]
                for k, v in (dev_raw.get("cleavage_positions") or {}).items()
            },
            aggregation_score=float(dev_raw.get("aggregation_score", 0.0)),
            max_aggregation_window=float(dev_raw.get("max_aggregation_window", 0.0)),
            aggregation_hotspots=list(dev_raw.get("aggregation_hotspots") or []),
            solubility_score=float(dev_raw.get("solubility_score", 0.5)),
            spps_difficulty_score=float(dev_raw.get("spps_difficulty_score", 0.0)),
            spps_flags=list(dev_raw.get("spps_flags") or []),
            conformational_warnings=list(dev_raw.get("conformational_warnings") or []),
            developability_score=float(dev_raw.get("developability_score", 0.5)),
            developability_pass=bool(dev_raw.get("developability_pass", True)),
            summary_flags=list(dev_raw.get("summary_flags") or []),
        )
    elif canonical_seq:
        developability = compute_developability(
            canonical_seq,
            net_charge_ph7_4=descriptors.net_charge_ph7_4,
            hydrophobic_ratio=descriptors.hydrophobic_ratio,
            n_term_mod=chem_info.n_term_mod,
            non_natural_positions=nnaa_pos,
        )
    else:
        developability = DevelopabilityReport()

    return PeptideRecord(
        id=str(raw.get("id", "")),
        name=str(raw.get("name", "")),
        raw_sequence=str(raw.get("raw_sequence", "")),
        canonical_sequence=canonical_seq,
        parent_id=raw.get("parent_id"),
        generation=int(raw.get("generation", 0)),
        origin_module=str(raw.get("origin_module", "Panel0_Ingest")),
        locked_positions=locked_positions,
        chem_info=chem_info,
        descriptors=descriptors,
        helical=helical,
        functional=functional,
        developability=developability,
        notes=str(raw.get("notes", "")),
    )


def _compact_record_dict(rec: PeptideRecord) -> Dict[str, Any]:
    """Serializa un PeptideRecord omitiendo `helical.wheel_points` (derivables al recargar)."""
    d = rec.to_dict()
    if isinstance(d.get("helical"), dict):
        d["helical"]["wheel_points"] = []
    return d


def serialize_session_state(
    session_name: str,
    peptide_pool: Sequence[PeptideRecord],
    filter_config: FilterConfig,
    active_generations: Optional[Dict[str, bool]] = None,
    selected_peptide_ids: Optional[Sequence[str]] = None,
    infill_target_point: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Serializa el estado de PepDesign-Alpha en formato compacto v2.0 (sin puntos derivables)."""
    return {
        "schema_version": SESSION_SCHEMA_VERSION,
        "session_name": session_name,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "filter_config": asdict(filter_config),
        "active_generations": dict(active_generations or {}),
        "selected_peptide_ids": list(selected_peptide_ids or []),
        "infill_target_point": dict(infill_target_point) if infill_target_point else None,
        "peptide_pool": [_compact_record_dict(rec) for rec in peptide_pool],
    }


def deserialize_session_state(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Reconstruye y valida el estado completo de la sesión desde un diccionario JSON."""
    if not isinstance(payload, dict):
        raise ValueError("El archivo de sesión JSON debe contener un objeto raíz tipo diccionario.")
    if "peptide_pool" not in payload or not isinstance(payload.get("peptide_pool"), list):
        raise ValueError("El archivo de sesión no contiene una lista válida 'peptide_pool'.")

    f_raw = payload.get("filter_config") or {}
    filter_cfg = FilterConfig(
        min_acp_score=float(f_raw.get("min_acp_score", 2.5)),
        min_amp_prob=float(f_raw.get("min_amp_prob", 0.75)),
        max_tox_hemo_sum=float(f_raw.get("max_tox_hemo_sum", 0.7)),
        min_hc50_um=float(f_raw.get("min_hc50_um", 120.0)),
        targeting_mode=str(f_raw.get("targeting_mode", "MIXED_DUAL")),
        exclude_out_of_domain=bool(f_raw.get("exclude_out_of_domain", True)),
    )

    monomer_dict = load_monomer_dictionary()
    pool = [_reconstruct_peptide_record(item, monomer_dict=monomer_dict) for item in payload["peptide_pool"]]

    return {
        "schema_version": str(payload.get("schema_version", "1.0")),
        "session_name": str(payload.get("session_name", "Sesion_Importada")),
        "saved_at_utc": str(payload.get("saved_at_utc", "")),
        "filter_config": filter_cfg,
        "active_generations": {
            str(k): bool(v) for k, v in (payload.get("active_generations") or {}).items()
        },
        "selected_peptide_ids": [str(i) for i in (payload.get("selected_peptide_ids") or [])],
        "infill_target_point": payload.get("infill_target_point"),
        "peptide_pool": pool,
    }


def save_session_to_file(
    session_name: str,
    payload: Dict[str, Any],
    sessions_dir: Optional[Path] = None,
) -> Path:
    """Guarda el JSON de sesión de forma atómica (`.tmp` -> `os.replace`) en `data/sessions/`."""
    target_dir = Path(sessions_dir) if sessions_dir else SESSIONS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _sanitize_session_name(session_name)
    out_path = target_dir / f"{safe_name}.json"
    tmp_path = target_dir / f".{safe_name}.{os.getpid()}.tmp"
    serialized = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out_path


def list_saved_sessions(sessions_dir: Optional[Path] = None) -> List[Path]:
    """Lista los archivos `.json` de sesiones guardadas ordenados del más reciente al más antiguo."""
    target_dir = Path(sessions_dir) if sessions_dir else SESSIONS_DIR
    if not target_dir.exists():
        return []
    files = list(target_dir.glob("*.json"))
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def load_session_from_file(session_path: Path) -> Dict[str, Any]:
    """Carga, parsea y valida un archivo de sesión `.json` desde disco."""
    path = Path(session_path)
    if not path.exists():
        raise FileNotFoundError(f"Archivo de sesión no encontrado: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"El archivo de sesión '{path.name}' contiene JSON corrupto: {exc}") from exc
    return deserialize_session_state(payload)


def sanitize_session_name(name: str) -> str:
    """Alias público de normalización segura de nombres de proyecto/sesión."""
    return _sanitize_session_name(name)


def delete_peptides_from_pool(
    peptide_pool: Sequence[PeptideRecord],
    ids_to_delete: Sequence[str],
) -> Tuple[List[PeptideRecord], int]:
    """
    Elimina del pool los registros cuyos IDs estén en `ids_to_delete`.
    Devuelve `(nuevo_pool, cantidad_eliminada)`.
    """
    drop_set = set(ids_to_delete or [])
    if not drop_set:
        return list(peptide_pool), 0
    kept = [r for r in peptide_pool if r.id not in drop_set]
    return kept, len(peptide_pool) - len(kept)


def fork_pool_from_selection(
    peptide_pool: Sequence[PeptideRecord],
    selected_ids: Sequence[str],
    reset_to_gen0: bool = False,
) -> List[PeptideRecord]:
    """
    Crea un nuevo pool independiente conservando únicamente las secuencias en `selected_ids`.
    Si `reset_to_gen0=True`, clona los registros reiniciando `generation = 0` y limpiando `parent_id`.
    """
    import copy

    sel_set = set(selected_ids or [])
    if not sel_set:
        return []
    forked: List[PeptideRecord] = []
    for r in peptide_pool:
        if r.id in sel_set:
            cloned = copy.deepcopy(r)
            if reset_to_gen0:
                cloned.generation = 0
                cloned.parent_id = None
            forked.append(cloned)
    return forked
