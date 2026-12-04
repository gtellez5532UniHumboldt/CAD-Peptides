"""
CAD-Peptides — Interfaz Dinámica Multipanel en Streamlit + Plotly (app.py).

Implementa en Sprints 1 y 2:
- Gestión cíclica de estado en st.session_state["peptide_pool"] con trazabilidad de linaje.
- Panel 0: Ingesta FASTA / Sintaxis Modificada (Ac-, -NH2, [Orn], [dK]) / BILN / HELM / SMILES,
  traductor de monómeros no naturales, escáner de truncamiento por acoplamiento de membrana
  (20-23 aa poro transmembrana / 12-18 aa modelo de alfombra) y biblioteca semilla (<= 5 mutaciones).
- Módulo 1: Menú ampliado de 48 descriptores fisicoquímicos 1D/2D/atómicos/estructurales,
  tablas con gradiente cromático autoajustables sin superposición vertical, vector exacto de
  momento hidrofóbico de Eisenberg, rueda helicoidal interactiva (residuos hidrofóbicos y cara
  apolar en GRIS), dispersión 2D, superficie topográfica 3D interpolada y clustering jerárquico.
- Módulo 2: Suite redundante de 5 predictores ACP (AntiCP 2.0, MLACP 2.0, xDeep-AcPEP 6 tejidos,
  ACP-BC, ENNAACT) + 5 predictores AMP (PyAMPA 11 cepas, Macrel, amPEPpy, CAMPr4, DBAASP-PGA) +
  ToxinPred 3.0 + HemoPI 2.0 (HC50) + Ecuación de vida media de Cavaco + Filtros de selectividad.
"""

from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.active_learning import (
    AL_STRATEGIES,
    DEFAULT_WETLAB_DB_PATH,
    HAS_OPTUNA,
    WetLabAssayLog,
    apply_wetlab_evidence_to_pool,
    generate_wetlab_assay_template_csv,
    ingest_wetlab_results_to_vault,
    parse_wetlab_assay_csv,
    plot_active_learning_pareto,
    rank_candidates_active_learning,
    suggest_bayesian_descriptor_targets,
    summarize_wetlab_by_peptide,
)
from src.database_mod3 import (
    DB_DESCRIPTOR_COLUMNS,
    DEFAULT_KNN_FEATURES,
    AsyncDatabaseSyncClient,
    PeptideVaultDB,
    compute_2d_manifold_projection,
    compute_kde_embedding_hotspots,
    compute_som_grid_analysis,
    find_nearest_neighbors,
    plot_chemical_space_manifold_2d,
    plot_kde_chemical_space_hotspots,
    plot_knn_distance_comparison,
    plot_som_kohonen_map,
)
from src.descriptors_mod1 import (
    PLOTTABLE_DESCRIPTOR_LABELS,
    enrich_peptide_record,
    plot_chemical_space_2d,
    plot_helical_wheel,
    plot_hierarchical_clustering,
    plot_response_surface_3d,
    records_to_dataframe,
)
from src.embeddings_plm import (
    DEFAULT_ESM2_MODEL_ID,
    HAS_TORCH,
    HAS_TRANSFORMERS,
    PLMEmbeddingEngine,
    get_default_plm_engine,
)
from src.functional_mod2 import (
    TARGETING_PROFILES,
    apply_viability_filters_to_pool,
    compute_cavaco_half_life_detailed,
    evaluate_pool_with_plm_conformal,
    get_connectors_status,
    plot_cavaco_halflife_breakdown,
    plot_multiobjective_radar,
    plot_pyampa_strain_heatmap,
    plot_redundant_predictors_comparison,
    plot_viability_quadrants,
    plot_xdeep_acpep_tissues_heatmap,
    suggest_next_best_action,
)
from src.ml_predictors_mod2 import (
    ConformalPLMPredictorSuite,
    get_or_train_conformal_suite,
)
from src.ingest_panel0 import (
    HAS_PYPEPT,
    HAS_RDKIT,
    generate_seed_library,
    get_reference_control_records,
    load_monomer_dictionary,
    parse_batch_input,
    parse_modified_sequence_string,
    sliding_window_truncation,
    verify_system_controls,
)
from src.models import FilterConfig, MutantCandidate, PeptideRecord
from src.msa_alignment import (
    MSA_BACKENDS,
    MSASequenceInput,
    detect_clustalo_binary,
    plot_msa_conservation_profile,
    plot_msa_identity_matrix,
    render_rasmol_alignment_html,
    run_global_msa,
)
from src.mutator_panel4 import (
    CHEMICAL_ALPHABET_MODES,
    HAS_PYMOO,
    INTENTION_MODES,
    MOTOR_B_ALGORITHMS,
    OBJECTIVE_MODES,
    build_cross_module_summary_df,
    candidates_to_dataframe,
    compute_positional_conservation_guide,
    plot_infill_chemical_space_trajectory,
    plot_map_elites_grid,
    plot_mutation_alignment_matrix,
    plot_nsga_convergence_history,
    plot_pareto_front_tradeoff,
    reinject_mutants_into_pool,
    run_infill_mutator_nsga2,
    run_physicochemical_intention_mutator,
)
from src.report_exporter import (
    HAS_REPORTLAB,
    build_global_report_bundle,
)
from src.session_manager import (
    delete_peptides_from_pool,
    deserialize_session_state,
    fork_pool_from_selection,
    list_saved_sessions,
    load_session_from_file,
    sanitize_session_name,
    save_session_to_file,
    serialize_session_state,
)
from src.structure_3d import (
    HAS_LOCAL_ESMFOLD,
    HAS_PY3DMOL,
    LocalESMFoldEngine,
    Structure3DReport,
    attach_structure_3d_to_record,
    build_3dmol_viewer_html,
    get_default_local_esmfold_engine,
    plot_structure_3d_plotly,
    predict_structure_3d,
)


# ============================================================================
# CONFIGURACIÓN DE PÁGINA, CSS ELÁSTICO Y UTILIDAD DE ESTILO DE TABLAS
# ============================================================================

st.set_page_config(
    page_title="CAD-Peptides | Diseño Racional de AMPs y ACPs",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ajuste CSS para garantizar que al redimensionar tablas hacia abajo los bloques fluyan sin sobreponerse
st.markdown(
    """
    <style>
    div[data-testid="stDataFrame"], div[data-testid="stTable"] {
        position: relative !important;
        margin-bottom: 1.25rem !important;
        overflow: visible !important;
    }
    div[data-testid="stVerticalBlock"] > div {
        height: auto !important;
    }
    .st-key-btn_sys_ctrl_verify button {
        background-color: #16a34a !important;
        color: #ffffff !important;
        border: 1px solid #15803d !important;
        font-weight: 600 !important;
    }
    .st-key-btn_sys_ctrl_verify button:hover {
        background-color: #15803d !important;
        border-color: #166534 !important;
    }
    .st-key-btn_sys_ctrl_verify_err button {
        background-color: #dc2626 !important;
        color: #ffffff !important;
        border: 1px solid #b91c1c !important;
        font-weight: 600 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_numeric_dataframe(
    df: pd.DataFrame,
    cmap: str = "YlGnBu",
    reverse_cols: Optional[Sequence[str]] = None,
    highlight_col: Optional[str] = None,
) -> "pd.io.formats.style.Styler":
    """
    Aplica una escala de colores (gradiente cromático) sobre todas las columnas numéricas
    de un DataFrame de Pandas evitando errores cuando una columna tiene varianza cero,
    y resalta visualmente las filas marcadas en `highlight_col`.
    """
    rev_set = set(reverse_cols or ("tox_hemo_sum", "toxicity_prob", "hemolysis_prob", "instability_index"))
    styler = df.style
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    for col in num_cols:
        col_vals = df[col].dropna()
        if len(col_vals) >= 2 and float(col_vals.max() - col_vals.min()) > 1e-9:
            col_cmap = "OrRd" if col in rev_set else cmap
            styler = styler.background_gradient(subset=[col], cmap=col_cmap)

    if highlight_col and highlight_col in df.columns:
        def _highlight_selected_row(row: pd.Series) -> List[str]:
            if str(row.get(highlight_col, "")).startswith("⭐"):
                return ["background-color: rgba(245, 158, 11, 0.25); font-weight: 600;" for _ in row]
            return ["" for _ in row]

        styler = styler.apply(_highlight_selected_row, axis=1)

    format_map: Dict[str, str] = {}
    for col in num_cols:
        if col in {"length", "start_pos", "end_pos", "generation_num", "n_non_natural", "w_flag", "y_flag", "ip_flag"}:
            format_map[col] = "{:.0f}"
        elif col in {"hc50_um", "tpsa", "phi_apolar_deg", "phi_polar_deg", "helix_propensity_pct"}:
            format_map[col] = "{:.1f}"
        elif col in {
            "charge_density",
            "aromaticity",
            "flexibility_avg",
            "shannon_entropy",
            "desirability_score",
            "membrane_matching_score",
            "acp_ensemble_prob",
            "amp_ensemble_prob",
        }:
            format_map[col] = "{:.3f}"
        else:
            format_map[col] = "{:.2f}"

    return styler.format(format_map, na_rep="-")


def render_selectable_dataframe(
    df_full: pd.DataFrame,
    display_cols: Sequence[str],
    widget_key: str,
    id_col: str = "id",
) -> None:
    """
    Renderiza una tabla interactiva sincronizada con `st.session_state['selected_peptide_ids']`.
    Las filas seleccionadas se resaltan con '⭐' y fondo dorado; al hacer clic en filas,
    actualiza la selección global y sincroniza las gráficas.
    """
    if df_full.empty:
        return
    sel_set = set(st.session_state.get("selected_peptide_ids", []))
    df_view = df_full[[c for c in display_cols if c in df_full.columns]].copy()
    if id_col in df_full.columns:
        df_view.insert(
            0,
            "Sel",
            ["⭐" if str(pid) in sel_set else "" for pid in df_full[id_col].tolist()],
        )

    event = st.dataframe(
        style_numeric_dataframe(df_view, highlight_col="Sel"),
        width="stretch",
        key=widget_key,
        on_select="rerun",
        selection_mode="multi-row",
    )
    if id_col in df_full.columns and event is not None:
        sel_rows = list(event.get("selection", {}).get("rows", []))
        prev_key = f"_prev_tbl_{widget_key}"
        prev_rows = st.session_state.get(prev_key, [])
        if sel_rows != prev_rows:
            st.session_state[prev_key] = sel_rows
            if sel_rows:
                id_list = df_full[id_col].astype(str).tolist()
                chosen_ids = [id_list[i] for i in sel_rows if 0 <= i < len(id_list)]
                if chosen_ids != st.session_state.get("selected_peptide_ids", []):
                    st.session_state["selected_peptide_ids"] = chosen_ids
                    st.rerun()


def sync_plotly_selection(
    event_state: Any,
    id_list: Sequence[str],
    widget_key: str,
) -> None:
    """Captura la selección de puntos/lazo en Plotly y sincroniza `selected_peptide_ids`."""
    if not event_state or not id_list:
        return
    points = event_state.get("selection", {}).get("points", []) if isinstance(event_state, dict) else []
    indices = sorted({int(pt["point_index"]) for pt in points if "point_index" in pt})
    prev_key = f"_prev_plt_{widget_key}"
    prev_indices = st.session_state.get(prev_key, [])
    if indices != prev_indices:
        st.session_state[prev_key] = indices
        if indices:
            chosen_ids = [str(id_list[i]) for i in indices if 0 <= i < len(id_list)]
            if chosen_ids != st.session_state.get("selected_peptide_ids", []):
                st.session_state["selected_peptide_ids"] = chosen_ids
                st.rerun()


@st.cache_resource
def _get_cached_monomer_dict() -> Dict[str, dict]:
    return load_monomer_dictionary()


@st.cache_data(show_spinner=False)
def _get_cached_system_control_check() -> Dict[str, Any]:
    return verify_system_controls(monomer_dict=_get_cached_monomer_dict())


@st.cache_resource
def _get_cached_vault_db() -> PeptideVaultDB:
    vault = PeptideVaultDB()
    vault.ensure_populated()
    return vault


@st.cache_resource
def _get_cached_plm_engine() -> PLMEmbeddingEngine:
    return get_default_plm_engine(model_id=DEFAULT_ESM2_MODEL_ID)


@st.cache_resource
def _get_cached_local_esmfold_engine() -> LocalESMFoldEngine:
    return get_default_local_esmfold_engine(prefer_cuda=True)


@st.cache_data(ttl=120, show_spinner=False)
def _load_vault_df_cached(vault_version: int) -> pd.DataFrame:
    _ = vault_version
    return _get_cached_vault_db().load_dataframe()


def _clear_selection_trackers() -> None:
    """Limpia los trackers internos de filas/puntos para permitir re-seleccionar el mismo ítem."""
    for k in list(st.session_state.keys()):
        if k.startswith("_prev_tbl_") or k.startswith("_prev_plt_"):
            st.session_state.pop(k, None)


def sync_pool_plotly_customdata_selection(
    event_state: Any,
    valid_pool_ids: Sequence[str],
    widget_key: str,
) -> None:
    """
    Sincroniza clics/selecciones en gráficos multitrazas DB+Pool (UMAP/KDE) filtrando
    exclusivamente los puntos cuyo `customdata` contenga un ID del pool activo.
    """
    if not event_state or not valid_pool_ids:
        return
    valid_set = set(valid_pool_ids)
    points = event_state.get("selection", {}).get("points", []) if isinstance(event_state, dict) else []
    extracted_ids: List[str] = []
    for pt in points:
        cd = pt.get("customdata")
        if isinstance(cd, str) and cd in valid_set:
            extracted_ids.append(cd)
        elif isinstance(cd, (list, tuple)):
            for item in cd:
                if isinstance(item, str) and item in valid_set:
                    extracted_ids.append(item)
                    break
    chosen_ids = list(dict.fromkeys(extracted_ids))
    prev_key = f"_prev_plt_{widget_key}"
    if chosen_ids != st.session_state.get(prev_key, []):
        st.session_state[prev_key] = chosen_ids
        if chosen_ids and chosen_ids != st.session_state.get("selected_peptide_ids", []):
            st.session_state["selected_peptide_ids"] = chosen_ids
            st.rerun()


def invalidate_derived_caches(clear_3d: bool = False, keep_3d_ids: Optional[Sequence[str]] = None) -> None:
    """
    Invalida todos los cachés analíticos derivados tras cualquier mutación del pool
    (ingesta, renombrado, borrado, depuración, reinyección o cambio de sesión).
    """
    st.session_state["mod3_topology_cache"] = {}
    st.session_state["mod3_last_knn_hits"] = []
    st.session_state["mod3_msa_result"] = None
    st.session_state["p4_motor_a_results"] = None
    st.session_state["p4_motor_b_results"] = None
    st.session_state["p5_al_candidates"] = None
    st.session_state["p5_bo_result"] = None
    st.session_state["prepared_session_json_bytes"] = None
    st.session_state["prepared_global_report"] = None
    if clear_3d:
        st.session_state["p5_structure_3d_reports"] = {}
    elif keep_3d_ids is not None:
        keep_set = set(keep_3d_ids)
        curr_3d = st.session_state.get("p5_structure_3d_reports", {})
        st.session_state["p5_structure_3d_reports"] = {
            rid: rep for rid, rep in curr_3d.items() if rid in keep_set
        }


def ensure_generation_active(gen_num: int) -> None:
    """Garantiza que el toggle de la generación `Gen_<gen_num>` quede encendido al añadir péptidos."""
    gen_lbl = f"Gen_{int(gen_num)}"
    active_map = st.session_state.setdefault("active_generations", {})
    active_map[gen_lbl] = True
    pending = set(st.session_state.get("_pending_enable_gens", []))
    pending.add(gen_lbl)
    st.session_state["_pending_enable_gens"] = pending


def _apply_pending_widget_updates() -> None:
    """
    Aplica mutaciones diferidas sobre claves de widgets ANTES de instanciar cualquier
    componente en el rerun actual, evitando `StreamlitWidgetAlreadyInstantiatedError`.
    """
    if st.session_state.pop("_pending_purge_widgets", False):
        _purge_dynamic_widget_keys()

    pending_session_name = st.session_state.pop("_pending_session_name_sync", None)
    if pending_session_name is not None:
        st.session_state["session_name_input"] = pending_session_name

    pending_gens = st.session_state.pop("_pending_enable_gens", None)
    if pending_gens:
        for gen_lbl in pending_gens:
            st.session_state[f"toggle_pool_{gen_lbl}"] = True

    pending_lock_sync = st.session_state.pop("_pending_lock_sync_ids", None)
    if pending_lock_sync:
        for pid in pending_lock_sync:
            st.session_state.pop(f"lock_sel_{pid}", None)
            st.session_state.pop(f"p4_lock_multiselect_{pid}", None)


def _purge_dynamic_widget_keys() -> None:
    """Elimina claves de widgets dinámicos al cargar/reiniciar una sesión para evitar fugas."""
    prefixes = (
        "toggle_pool_",
        "sb_highlight_gen_",
        "sb_rename_",
        "lock_sel_",
        "p4_lock_multiselect_",
        "chk_esm2_guide_",
        "mb_tx_",
        "mb_ty_",
        "mb_tolx_",
        "mb_toly_",
        "_prev_tbl_",
        "_prev_plt_",
    )
    exact_keys = (
        "_sb_last_synced_sel",
        "_m3_knn_last_sel",
        "knn_query_id_sel",
        "mod3_msa_gens_sel",
        "mod3_msa_extra_db_sel",
        "mod3_msa_ref_sel",
        "m1_primary_pep_sel",
        "m1_secondary_pep_sel",
        "p0_trunc_parent_id",
        "seed_parent_select_id",
        "p4_seed_selector_id",
        "ma_wheel_inspect",
        "ma_reinject_multiselect",
        "mb_reinject_multiselect",
        "p5_selected_3d_ids",
        "p5_inspect_3d_id",
        "p5_bo_sel",
        "m2_min_acp_slider",
        "m2_min_amp_slider",
        "m2_max_tox_slider",
        "m2_min_hc50_slider",
        "m2_exclude_ood_chk",
    )
    for k in list(st.session_state.keys()):
        if k.startswith(prefixes) or k in exact_keys:
            st.session_state.pop(k, None)


def reset_session_for_new_project(
    new_project_name: str,
    load_controls: bool = False,
    custom_pool: Optional[List[PeptideRecord]] = None,
    custom_filter_cfg: Optional[FilterConfig] = None,
    custom_active_gens: Optional[Dict[str, bool]] = None,
    custom_selected_ids: Optional[List[str]] = None,
    custom_infill_target: Optional[Dict[str, float]] = None,
    clear_3d: bool = True,
) -> None:
    """
    Reinicia limpiamente el proyecto/sesión (Empezar de 0, Cargar Sesión o Nuevo Pool),
    purgando generaciones previas, cachés derivados y widgets dinámicos sin tocar `vault_db`.
    """
    clean_name = (new_project_name or "nuevo_proyecto").strip() or "nuevo_proyecto"
    mon_dict = st.session_state.get("monomer_dict") or _get_cached_monomer_dict()

    if custom_pool is not None:
        new_pool = list(custom_pool)
    elif load_controls:
        new_pool = get_reference_control_records(monomer_dict=mon_dict)
    else:
        new_pool = []

    new_cfg = custom_filter_cfg or FilterConfig(
        min_acp_score=2.5,
        min_amp_prob=0.75,
        max_tox_hemo_sum=0.7,
        min_hc50_um=120.0,
        targeting_mode="MIXED_DUAL",
    )
    if new_pool:
        apply_viability_filters_to_pool(new_pool, filter_cfg=new_cfg)

    st.session_state["pool_initialized"] = True
    st.session_state["project_name"] = clean_name
    st.session_state["peptide_pool"] = new_pool
    st.session_state["filter_config"] = new_cfg
    st.session_state["active_generations"] = (
        dict(custom_active_gens)
        if custom_active_gens is not None
        else {f"Gen_{r.generation}": True for r in new_pool}
    )
    st.session_state["selected_peptide_ids"] = list(custom_selected_ids or [])
    _set_infill_target_point(custom_infill_target)
    # Diferir la limpieza de widgets y sincronización del nombre de sesión al inicio
    # del próximo rerun (antes de que cualquier widget sea instanciado).
    st.session_state["_pending_purge_widgets"] = True
    st.session_state["_pending_session_name_sync"] = clean_name
    st.session_state.pop("_pending_enable_gens", None)
    st.session_state.pop("_pending_lock_sync_ids", None)
    invalidate_derived_caches(
        clear_3d=clear_3d,
        keep_3d_ids=None if clear_3d else [r.id for r in new_pool],
    )


def _set_infill_target_point(target_dict: Optional[Dict[str, float]]) -> None:
    """Actualiza la diana (X*, Y*) e incrementa la versión para refrescar widgets de Motor B."""
    st.session_state["infill_target_point"] = dict(target_dict) if target_dict else None
    st.session_state["infill_target_version"] = int(st.session_state.get("infill_target_version", 0)) + 1


def _capture_undo_snapshot(action_label: str) -> None:
    """Guarda una instantánea profunda del pool activo antes de una acción destructiva."""
    st.session_state["_undo_pool_snapshot"] = {
        "label": action_label,
        "peptide_pool": copy.deepcopy(st.session_state.get("peptide_pool", [])),
        "selected_peptide_ids": list(st.session_state.get("selected_peptide_ids", [])),
        "active_generations": dict(st.session_state.get("active_generations", {})),
        "project_name": str(st.session_state.get("project_name", "Proyecto_Demo_CAD_Peptides")),
        "filter_config": copy.deepcopy(st.session_state.get("filter_config")),
    }


def _restore_undo_snapshot() -> bool:
    """Restaura la instantánea previa del pool y limpia los trackers de widgets."""
    snap = st.session_state.pop("_undo_pool_snapshot", None)
    if not isinstance(snap, dict):
        return False
    restored_pool = list(snap.get("peptide_pool") or [])
    st.session_state["peptide_pool"] = restored_pool
    st.session_state["selected_peptide_ids"] = list(snap.get("selected_peptide_ids") or [])
    st.session_state["active_generations"] = dict(snap.get("active_generations") or {})
    st.session_state["project_name"] = str(snap.get("project_name") or st.session_state.get("project_name", ""))
    if snap.get("filter_config") is not None:
        st.session_state["filter_config"] = snap["filter_config"]
    st.session_state["_pending_purge_widgets"] = True
    st.session_state["_pending_session_name_sync"] = st.session_state["project_name"]
    _clear_selection_trackers()
    invalidate_derived_caches(keep_3d_ids=[r.id for r in restored_pool])
    return True


def _clear_pending_destructive_action() -> None:
    st.session_state.pop("_pending_destructive_action", None)


def _execute_destructive_action(pending: Dict[str, Any]) -> None:
    """Ejecuta la acción destructiva confirmada dejando respaldo para deshacer."""
    action = str(pending.get("action", ""))
    curr_pool: List[PeptideRecord] = list(st.session_state.get("peptide_pool", []))
    curr_cfg: FilterConfig = st.session_state["filter_config"]

    if action == "delete_selected":
        target_ids = list(pending.get("ids") or st.session_state.get("selected_peptide_ids", []))
        _capture_undo_snapshot(f"Eliminar {len(target_ids)} seleccionada(s)")
        kept_pool, n_del = delete_peptides_from_pool(curr_pool, target_ids)
        if n_del > 0:
            st.session_state["peptide_pool"] = kept_pool
            st.session_state["selected_peptide_ids"] = []
            st.session_state["_sb_last_synced_sel"] = ()
            _clear_selection_trackers()
            invalidate_derived_caches(keep_3d_ids=[r.id for r in kept_pool])
    elif action == "restore_controls":
        _capture_undo_snapshot("Restaurar controles")
        reset_session_for_new_project(
            new_project_name=st.session_state.get("project_name", "Proyecto_Demo_CAD_Peptides"),
            load_controls=True,
            custom_filter_cfg=curr_cfg,
            clear_3d=True,
        )
    elif action == "clear_pool":
        _capture_undo_snapshot(f"Vaciar pool ({len(curr_pool)})")
        reset_session_for_new_project(
            new_project_name=st.session_state.get("project_name", "Proyecto_Vacio"),
            load_controls=False,
            custom_filter_cfg=curr_cfg,
            clear_3d=True,
        )
    elif action == "prune_non_viable":
        all_viable = [r for r in curr_pool if r.functional.passes_exclusion_filters]
        if all_viable:
            n_removed = len(curr_pool) - len(all_viable)
            _capture_undo_snapshot(f"Depurar pool (-{n_removed})")
            st.session_state["peptide_pool"] = all_viable
            st.session_state["selected_peptide_ids"] = [
                rid for rid in st.session_state.get("selected_peptide_ids", [])
                if rid in {r.id for r in all_viable}
            ]
            _clear_selection_trackers()
            invalidate_derived_caches(keep_3d_ids=[r.id for r in all_viable])


@st.dialog("Confirmar acción sobre el pool", on_dismiss=_clear_pending_destructive_action)
def _render_destructive_action_dialog() -> None:
    pending = st.session_state.get("_pending_destructive_action")
    if not isinstance(pending, dict):
        return
    action = str(pending.get("action", ""))
    pool_now: List[PeptideRecord] = st.session_state.get("peptide_pool", [])
    n_gens = len({r.generation for r in pool_now})

    if action == "delete_selected":
        n_sel = len(pending.get("ids") or st.session_state.get("selected_peptide_ids", []))
        st.warning(f"Se eliminarán **{n_sel} secuencia(s)** del pool activo ({len(pool_now)} totales).")
    elif action == "restore_controls":
        st.warning(
            f"Se reemplazará el pool actual (**{len(pool_now)} péptidos** en **{n_gens} generación(es)**) "
            "por los controles de referencia C0–C4."
        )
    elif action == "clear_pool":
        st.warning(
            f"Se vaciará completamente el pool activo (**{len(pool_now)} péptidos** en **{n_gens} generación(es)**)."
        )
    elif action == "prune_non_viable":
        n_viable = sum(1 for r in pool_now if r.functional.passes_exclusion_filters)
        n_drop = len(pool_now) - n_viable
        st.warning(
            f"Se eliminarán **{n_drop} péptido(s) excluidos** y se conservarán únicamente **{n_viable} viable(s)**."
        )

    st.caption("Podrás revertir esta acción inmediatamente desde el botón Deshacer en la barra lateral.")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        if st.button("✅ Confirmar acción", type="primary", width="stretch", key="btn_dlg_confirm_destructive"):
            _execute_destructive_action(pending)
            _clear_pending_destructive_action()
            st.rerun()
    with col_d2:
        if st.button("Cancelar", width="stretch", key="btn_dlg_cancel_destructive"):
            _clear_pending_destructive_action()
            st.rerun()


def init_session_state() -> None:
    """Inicializa el pool activo, bóveda analítica, selección sincronizada y controles de sesión."""
    if "monomer_dict" not in st.session_state:
        st.session_state["monomer_dict"] = _get_cached_monomer_dict()
    if "filter_config" not in st.session_state:
        st.session_state["filter_config"] = FilterConfig(
            min_acp_score=2.5,
            min_amp_prob=0.75,
            max_tox_hemo_sum=0.7,
            min_hc50_um=120.0,
            targeting_mode="MIXED_DUAL",
        )
    if "project_name" not in st.session_state:
        st.session_state["project_name"] = "Proyecto_Demo_CAD_Peptides"
    if not st.session_state.get("pool_initialized", False):
        st.session_state["peptide_pool"] = get_reference_control_records(
            monomer_dict=st.session_state["monomer_dict"]
        )
        st.session_state["pool_initialized"] = True
    elif "peptide_pool" not in st.session_state:
        st.session_state["peptide_pool"] = []
    if "vault_db" not in st.session_state:
        st.session_state["vault_db"] = _get_cached_vault_db()
    if "vault_version" not in st.session_state:
        st.session_state["vault_version"] = 0
    if "infill_target_point" not in st.session_state:
        st.session_state["infill_target_point"] = None
    if "infill_target_version" not in st.session_state:
        st.session_state["infill_target_version"] = 0
    if "selected_peptide_ids" not in st.session_state:
        st.session_state["selected_peptide_ids"] = []
    if "active_generations" not in st.session_state:
        st.session_state["active_generations"] = {}
    if "p4_motor_a_results" not in st.session_state:
        st.session_state["p4_motor_a_results"] = None
    if "p4_motor_b_results" not in st.session_state:
        st.session_state["p4_motor_b_results"] = None
    if "mod3_topology_cache" not in st.session_state:
        st.session_state["mod3_topology_cache"] = {}
    if "mod3_last_knn_hits" not in st.session_state:
        st.session_state["mod3_last_knn_hits"] = []
    if "prepared_session_json_bytes" not in st.session_state:
        st.session_state["prepared_session_json_bytes"] = None
    if "prepared_global_report" not in st.session_state:
        st.session_state["prepared_global_report"] = None
    if "p5_structure_3d_reports" not in st.session_state:
        st.session_state["p5_structure_3d_reports"] = {}
    if "p5_al_candidates" not in st.session_state:
        st.session_state["p5_al_candidates"] = None
    if "p5_bo_result" not in st.session_state:
        st.session_state["p5_bo_result"] = None


init_session_state()
_apply_pending_widget_updates()
monomer_dict: Dict[str, dict] = st.session_state["monomer_dict"]
peptide_pool: List[PeptideRecord] = st.session_state["peptide_pool"]
vault_db: PeptideVaultDB = st.session_state["vault_db"]
selected_ids: List[str] = st.session_state["selected_peptide_ids"]


# ============================================================================
# BARRA LATERAL: DIRECCIONAMIENTO, GENERACIONES, SELECCIÓN Y SESIONES
# ============================================================================

with st.sidebar:
    st.title("🧬 CAD-Peptides")
    st.caption(
        "Plataforma bioinformática modular para diseño racional de AMPs y ACPs en hélice α."
    )
    st.divider()

    # 1. Plan de Direccionamiento por Actividad
    st.subheader("🎯 Plan de Direccionamiento")
    cfg_sb: FilterConfig = st.session_state["filter_config"]
    mode_keys = list(TARGETING_PROFILES.keys())
    curr_mode_idx = mode_keys.index(cfg_sb.targeting_mode) if cfg_sb.targeting_mode in mode_keys else 0
    selected_targeting_mode = st.selectbox(
        "Objetivo terapéutico activo:",
        options=mode_keys,
        index=curr_mode_idx,
        format_func=lambda k: TARGETING_PROFILES[k]["label"],
        help="Adapta los pesos de deseabilidad (Derringer-Suich), los filtros del Módulo 2 y la optimización del Panel 4.",
    )
    st.caption(TARGETING_PROFILES[selected_targeting_mode]["description"])
    if selected_targeting_mode != cfg_sb.targeting_mode:
        cfg_sb.targeting_mode = selected_targeting_mode
        st.session_state["filter_config"] = cfg_sb
        apply_viability_filters_to_pool(peptide_pool, filter_cfg=cfg_sb)
        invalidate_derived_caches(keep_3d_ids=[r.id for r in peptide_pool])
        st.rerun()

    st.divider()

    # 2. Pool Activo y Toggles Individuales por Gen_#
    st.subheader("📦 Pool Activo de Péptidos")
    df_pool_sidebar = records_to_dataframe(peptide_pool)
    n_viable_sb = sum(1 for r in peptide_pool if r.functional.passes_exclusion_filters)
    c_sb_m1, c_sb_m2, c_sb_m3 = st.columns(3)
    c_sb_m1.metric("Total Pool", len(peptide_pool))
    c_sb_m2.metric("Viables (M2)", f"{n_viable_sb}/{len(peptide_pool)}")
    c_sb_m3.metric("DB Vault", vault_db.count_entries())

    if not df_pool_sidebar.empty:
        generations = sorted(
            df_pool_sidebar["generation"].unique().tolist(),
            key=lambda g: int(g.split("_")[1]) if "_" in g else 0,
        )
        gen_counts = df_pool_sidebar["generation"].value_counts().to_dict()
        st.markdown("**Generaciones (`Gen_#`) y Selección para Resaltar en Gráficos:**")
        active_gens_map: Dict[str, bool] = st.session_state["active_generations"]
        selected_gens: List[str] = []
        current_sel_list = list(st.session_state.get("selected_peptide_ids", []))
        current_sel_set = set(current_sel_list)
        external_sel_changed = tuple(current_sel_list) != st.session_state.get("_sb_last_synced_sel")
        updated_sel_ids: List[str] = []
        pool_rec_by_id = {r.id: r for r in peptide_pool}
        selection_changed_in_sidebar = False

        for gen_lbl in generations:
            toggle_key = f"toggle_pool_{gen_lbl}"
            if toggle_key not in st.session_state:
                st.session_state[toggle_key] = active_gens_map.get(gen_lbl, True)
            is_on = st.toggle(
                f"{gen_lbl} ({gen_counts.get(gen_lbl, 0)} péptidos)",
                key=toggle_key,
            )
            active_gens_map[gen_lbl] = is_on
            gen_recs = [r for r in peptide_pool if f"Gen_{r.generation}" == gen_lbl]
            gen_ids = [r.id for r in gen_recs]
            gen_id_set = set(gen_ids)
            if is_on:
                selected_gens.append(gen_lbl)
                pre_sel_gen = [rid for rid in gen_ids if rid in current_sel_set]
                wkey = f"sb_highlight_gen_{gen_lbl}"
                if external_sel_changed or wkey not in st.session_state:
                    st.session_state[wkey] = pre_sel_gen
                else:
                    st.session_state[wkey] = [rid for rid in st.session_state[wkey] if rid in gen_id_set]
                with st.expander(
                    f"⭐ Resaltar de {gen_lbl} ({len(st.session_state[wkey])}/{len(gen_ids)})",
                    expanded=False,
                ):
                    chosen_gen_ids = st.multiselect(
                        f"Secuencias de {gen_lbl} a resaltar:",
                        options=gen_ids,
                        format_func=lambda rid: (
                            f"{pool_rec_by_id[rid].name} "
                            f"({pool_rec_by_id[rid].descriptors.length}aa, Q={pool_rec_by_id[rid].descriptors.net_charge_ph7_4:+.1f})"
                        ),
                        key=wkey,
                        label_visibility="collapsed",
                    )
                if set(chosen_gen_ids) != set(pre_sel_gen):
                    selection_changed_in_sidebar = True
                updated_sel_ids.extend(chosen_gen_ids)

        st.session_state["active_generations"] = active_gens_map
        filtered_pool = [
            r for r in peptide_pool if f"Gen_{r.generation}" in selected_gens
        ]
        # Mantener selección limpia y sincronizada estrictamente contra `filtered_pool`
        visible_ids_set = {r.id for r in filtered_pool}
        if selection_changed_in_sidebar:
            new_sel = [rid for rid in dict.fromkeys(updated_sel_ids) if rid in visible_ids_set]
            st.session_state["selected_peptide_ids"] = new_sel
            st.session_state["_sb_last_synced_sel"] = tuple(new_sel)
            selected_ids = new_sel
            st.rerun()
        else:
            pruned_sel = [rid for rid in st.session_state.get("selected_peptide_ids", []) if rid in visible_ids_set]
            if pruned_sel != st.session_state.get("selected_peptide_ids", []):
                st.session_state["selected_peptide_ids"] = pruned_sel
            selected_ids = st.session_state["selected_peptide_ids"]
            st.session_state["_sb_last_synced_sel"] = tuple(selected_ids)
    else:
        filtered_pool = []
        if st.session_state.get("selected_peptide_ids"):
            st.session_state["selected_peptide_ids"] = []
            selected_ids = []

    # 3. Indicador de Selección, Gestión de Pool (Borrar / Crear Nuevo Pool) y Renombrado
    if selected_ids:
        sel_names = [r.name for r in filtered_pool if r.id in set(selected_ids)]
        st.info(f"⭐ **{len(sel_names)} seleccionada(s):** {', '.join(sel_names[:5])}" + ("..." if len(sel_names) > 5 else ""))
        col_sel_act1, col_sel_act2 = st.columns(2)
        with col_sel_act1:
            if st.button("✖ Limpiar Selección", width="stretch", key="btn_sb_clear_sel"):
                st.session_state["selected_peptide_ids"] = []
                st.session_state["_sb_last_synced_sel"] = ()
                _clear_selection_trackers()
                st.rerun()
        with col_sel_act2:
            if st.button("🗑️ Eliminar Sel.", width="stretch", key="btn_sb_delete_sel", help="Elimina del pool únicamente las secuencias marcadas"):
                st.session_state["_pending_destructive_action"] = {
                    "action": "delete_selected",
                    "ids": list(selected_ids),
                }
                st.rerun()

        with st.expander("🧪 Crear Nuevo Pool desde Selección", expanded=False):
            fork_proj_name = st.text_input(
                "Nombre del nuevo proyecto/pool:",
                value=f"{st.session_state['project_name']}_subset",
                key="sb_fork_proj_name",
            ).strip()
            fork_reset_gen0 = st.checkbox(
                "Reiniciar generaciones seleccionadas a Gen_0",
                value=True,
                key="sb_fork_reset_gen0",
            )
            if st.button("🚀 Crear Nuevo Pool con Seleccionadas", type="primary", width="stretch", key="btn_sb_fork_pool"):
                forked = fork_pool_from_selection(
                    st.session_state["peptide_pool"],
                    selected_ids,
                    reset_to_gen0=fork_reset_gen0,
                )
                if forked:
                    reset_session_for_new_project(
                        new_project_name=fork_proj_name or f"{st.session_state['project_name']}_subset",
                        custom_pool=forked,
                        custom_filter_cfg=cfg_sb,
                        clear_3d=False,
                    )
                    st.rerun()

    if filtered_pool:
        with st.expander("✏️ Renombrar Secuencia de Interés", expanded=False):
            ren_by_id = {r.id: r for r in filtered_pool}
            ren_options = [r.id for r in filtered_pool]
            default_ren_idx = 0
            if selected_ids and selected_ids[0] in ren_by_id:
                default_ren_idx = ren_options.index(selected_ids[0])
            ren_target_id = st.selectbox(
                "Secuencia a renombrar:",
                options=ren_options,
                index=default_ren_idx,
                format_func=lambda rid: f"{ren_by_id[rid].name} [Gen_{ren_by_id[rid].generation}]",
                key="sb_rename_target_id",
            )
            curr_ren_rec = ren_by_id[ren_target_id]
            new_pep_name = st.text_input(
                "Nuevo nombre:",
                value=curr_ren_rec.name,
                key=f"sb_rename_input_{ren_target_id}",
            ).strip()
            if st.button("💾 Guardar Nombre", width="stretch", key="btn_sb_save_rename"):
                if not new_pep_name:
                    st.warning("El nombre no puede estar vacío.")
                elif any(r.name == new_pep_name and r.id != curr_ren_rec.id for r in peptide_pool):
                    st.warning(f"Ya existe otro péptido llamado '{new_pep_name}'. Elige un nombre único.")
                elif new_pep_name != curr_ren_rec.name:
                    curr_ren_rec.name = new_pep_name
                    if curr_ren_rec.id in st.session_state.get("p5_structure_3d_reports", {}):
                        st.session_state["p5_structure_3d_reports"][curr_ren_rec.id].peptide_name = new_pep_name
                    invalidate_derived_caches(keep_3d_ids=[r.id for r in peptide_pool])
                    st.success(f"Renombrado a '{new_pep_name}'.")
                    st.rerun()

    # Empezar de 0 / Nueva Sesión
    with st.expander("✨ Empezar de 0 / Nueva Sesión", expanded=False):
        new_proj_name_input = st.text_input(
            "Nombre del nuevo proyecto:",
            value="Nuevo_Proyecto_AMP",
            key="sb_new_project_name",
        ).strip()
        new_proj_mode = st.radio(
            "Estado inicial del pool:",
            options=["empty", "controls"],
            format_func=lambda m: "Vacío (0 péptidos — limpiar generaciones)" if m == "empty" else "Con controles de referencia (C0–C4)",
            index=0,
            key="sb_new_project_mode",
        )
        if st.button("✨ Crear Nueva Sesión Limpia", type="primary", width="stretch", key="btn_sb_start_fresh"):
            reset_session_for_new_project(
                new_project_name=new_proj_name_input or "Nuevo_Proyecto_AMP",
                load_controls=(new_proj_mode == "controls"),
                clear_3d=True,
            )
            st.rerun()

    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        if st.button("🔄 Restaurar Controles", width="stretch", key="btn_sb_restore_controls"):
            st.session_state["_pending_destructive_action"] = {"action": "restore_controls"}
            st.rerun()
    with col_sb2:
        if st.button("🗑️ Vaciar Pool", width="stretch", key="btn_sb_clear_pool"):
            st.session_state["_pending_destructive_action"] = {"action": "clear_pool"}
            st.rerun()

    undo_snap = st.session_state.get("_undo_pool_snapshot")
    if isinstance(undo_snap, dict):
        if st.button(f"↩️ Deshacer: {undo_snap.get('label', 'último cambio')}", width="stretch", key="btn_sb_undo_pool"):
            if _restore_undo_snapshot():
                st.rerun()

    if filtered_pool:
        df_export_sb = records_to_dataframe(filtered_pool)
        csv_bytes = df_export_sb.to_csv(index=False).encode("utf-8")
        safe_proj_csv = sanitize_session_name(st.session_state.get("project_name", "cad_peptides_pool"))
        st.download_button(
            label=f"⬇️ Exportar Pool Visible ({len(filtered_pool)} CSV)",
            data=csv_bytes,
            file_name=f"{safe_proj_csv}_pool_activo.csv",
            mime="text/csv",
            width="stretch",
        )

    st.divider()

    # 4. Reporte Global (Informe PDF + Paquete Comprimido ZIP)
    with st.expander("📦 Reporte Global (PDF + ZIP)", expanded=False):
        if not peptide_pool:
            st.caption("Añade péptidos al pool para generar el reporte global.")
        else:
            rep_scope = st.radio(
                "Alcance del reporte:",
                options=["filtered", "selected", "all"],
                format_func=lambda s: {
                    "filtered": f"Pool activo visible ({len(filtered_pool)})",
                    "selected": f"Solo seleccionadas ⭐ ({len(selected_ids)})",
                    "all": f"Pool completo ({len(peptide_pool)})",
                }[s],
                index=0,
                key="sb_report_scope",
            )
            rep_include_html = st.checkbox(
                "Incluir copias HTML interactivas por panel (`paneles_html/` offline con `plotly.min.js`) y gráficos",
                value=True,
                key="sb_report_inc_html",
            )
            if st.button("📄 Generar Reporte PDF y Paquete .ZIP", type="primary", width="stretch", key="btn_gen_global_report"):
                if rep_scope == "selected":
                    target_recs = [r for r in filtered_pool if r.id in set(selected_ids)]
                elif rep_scope == "all":
                    target_recs = list(peptide_pool)
                else:
                    target_recs = list(filtered_pool)

                if not target_recs:
                    st.warning("No hay péptidos en el alcance seleccionado para generar el reporte.")
                elif not HAS_REPORTLAB:
                    st.error("`reportlab` no está instalado en este entorno Python.")
                else:
                    wl_sum_df = None
                    if DEFAULT_WETLAB_DB_PATH.exists():
                        try:
                            wl_raw = WetLabAssayLog().load_dataframe()
                            if not wl_raw.empty:
                                wl_sum_df = summarize_wetlab_by_peptide(wl_raw)
                        except Exception:
                            wl_sum_df = None
                    with st.spinner("Generando informe PDF, copias HTML offline por panel, tablas CSV y modelos 3D (.zip)..."):
                        pdf_b, zip_b, rep_manifest = build_global_report_bundle(
                            project_name=st.session_state["project_name"],
                            records=target_recs,
                            filter_cfg=cfg_sb,
                            active_generations=st.session_state.get("active_generations", {}),
                            selected_ids=selected_ids,
                            infill_target_point=st.session_state.get("infill_target_point"),
                            topology_cache=st.session_state.get("mod3_topology_cache"),
                            knn_hits=st.session_state.get("mod3_last_knn_hits"),
                            motor_a_state=st.session_state.get("p4_motor_a_results"),
                            motor_b_state=st.session_state.get("p4_motor_b_results"),
                            structure_reports=st.session_state.get("p5_structure_3d_reports"),
                            al_candidates=st.session_state.get("p5_al_candidates"),
                            wetlab_summary_df=wl_sum_df,
                            msa_result=st.session_state.get("mod3_msa_result"),
                            include_interactive_html=rep_include_html,
                            include_panel_html=rep_include_html,
                        )
                    st.session_state["prepared_global_report"] = {
                        "project_slug": sanitize_session_name(st.session_state["project_name"]),
                        "pdf_bytes": pdf_b,
                        "zip_bytes": zip_b,
                        "manifest": rep_manifest,
                    }
                    st.success(
                        f"Reporte listo: {rep_manifest['n_peptides']} péptidos, "
                        f"{rep_manifest['n_models_3d']} modelos 3D, {rep_manifest['files_count']} archivos en ZIP."
                    )

            prep_rep = st.session_state.get("prepared_global_report")
            if prep_rep:
                slug = prep_rep["project_slug"]
                col_dl1, col_dl2 = st.columns(2)
                with col_dl1:
                    st.download_button(
                        label="⬇️ Informe .PDF",
                        data=prep_rep["pdf_bytes"],
                        file_name=f"informe_global_{slug}.pdf",
                        mime="application/pdf",
                        width="stretch",
                        key="dl_global_pdf",
                    )
                with col_dl2:
                    st.download_button(
                        label="⬇️ Paquete .ZIP",
                        data=prep_rep["zip_bytes"],
                        file_name=f"paquete_global_{slug}.zip",
                        mime="application/zip",
                        width="stretch",
                        key="dl_global_zip",
                    )

    st.divider()

    # 5. Guardar y Cargar Sesiones (.json en data/sessions/) — serialización bajo demanda
    with st.expander("💾 Guardar / Cargar Sesión", expanded=False):
        st.caption(
            "Incluye: pool, NNAAs, bloqueos manuales, resúmenes 3D, filtros, selección y diana (X*,Y*). "
            "Los mapas UMAP/KDE, corridas Motor A/B, MSA y .pdb completos se recalculan bajo demanda."
        )
        if "session_name_input" not in st.session_state:
            st.session_state["session_name_input"] = st.session_state["project_name"]
        session_name_input = st.text_input(
            "Nombre del proyecto / sesión:",
            key="session_name_input",
        ).strip() or st.session_state["project_name"]
        if session_name_input != st.session_state["project_name"]:
            st.session_state["project_name"] = session_name_input

        col_ses1, col_ses2 = st.columns(2)
        with col_ses1:
            if st.button("💾 Guardar en Disco", width="stretch"):
                session_payload = serialize_session_state(
                    session_name=session_name_input,
                    peptide_pool=peptide_pool,
                    filter_config=cfg_sb,
                    active_generations=st.session_state.get("active_generations", {}),
                    selected_peptide_ids=selected_ids,
                    infill_target_point=st.session_state.get("infill_target_point"),
                )
                saved_p = save_session_to_file(session_name_input, session_payload)
                st.success(f"Guardada: {saved_p.name}")
        with col_ses2:
            if st.button("📦 Preparar .JSON", width="stretch"):
                session_payload = serialize_session_state(
                    session_name=session_name_input,
                    peptide_pool=peptide_pool,
                    filter_config=cfg_sb,
                    active_generations=st.session_state.get("active_generations", {}),
                    selected_peptide_ids=selected_ids,
                    infill_target_point=st.session_state.get("infill_target_point"),
                )
                st.session_state["prepared_session_json_bytes"] = json.dumps(
                    session_payload, separators=(",", ":"), ensure_ascii=False
                ).encode("utf-8")
        if st.session_state.get("prepared_session_json_bytes"):
            st.download_button(
                label="⬇️ Descargar .JSON listo",
                data=st.session_state["prepared_session_json_bytes"],
                file_name=f"{sanitize_session_name(session_name_input)}.json",
                mime="application/json",
                width="stretch",
            )

        saved_files = list_saved_sessions()
        if saved_files:
            chosen_session_path = st.selectbox(
                "Sesiones guardadas en `data/sessions/`:",
                options=saved_files,
                format_func=lambda p: p.name,
                key="saved_sessions_select",
            )
            if st.button("📂 Cargar Sesión Seleccionada", width="stretch"):
                try:
                    restored = load_session_from_file(chosen_session_path)
                    reset_session_for_new_project(
                        new_project_name=restored["session_name"],
                        custom_pool=restored["peptide_pool"],
                        custom_filter_cfg=restored["filter_config"],
                        custom_active_gens=restored["active_generations"],
                        custom_selected_ids=restored["selected_peptide_ids"],
                        custom_infill_target=restored["infill_target_point"],
                        clear_3d=True,
                    )
                    st.rerun()
                except (ValueError, OSError) as exc:
                    st.error(f"Error al cargar sesión: {exc}")

        uploaded_session_json = st.file_uploader(
            "O importar archivo de sesión (.json):",
            type=["json"],
            key="session_json_uploader",
        )
        if uploaded_session_json is not None and st.button("📥 Restaurar desde .JSON", width="stretch"):
            try:
                loaded_dict = json.loads(uploaded_session_json.read().decode("utf-8"))
                restored = deserialize_session_state(loaded_dict)
                reset_session_for_new_project(
                    new_project_name=restored["session_name"],
                    custom_pool=restored["peptide_pool"],
                    custom_filter_cfg=restored["filter_config"],
                    custom_active_gens=restored["active_generations"],
                    custom_selected_ids=restored["selected_peptide_ids"],
                    custom_infill_target=restored["infill_target_point"],
                    clear_3d=True,
                )
                st.rerun()
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                st.error(f"Archivo de sesión inválido o corrupto: {exc}")

    st.divider()
    # Verificación silenciosa del sistema (panel oculto bajo botón verde de estado)
    sys_ctrl_status = _get_cached_system_control_check()
    sys_ctrl_ok = bool(sys_ctrl_status["all_ok"])
    sys_btn_label = (
        f"✅ Controles del Sistema: OK ({sys_ctrl_status['passed_count']}/{sys_ctrl_status['total_count']})"
        if sys_ctrl_ok
        else f"⚠️ Controles del Sistema: Revisar ({sys_ctrl_status['passed_count']}/{sys_ctrl_status['total_count']})"
    )
    sys_btn_key = "btn_sys_ctrl_verify" if sys_ctrl_ok else "btn_sys_ctrl_verify_err"
    if st.button(
        sys_btn_label,
        width="stretch",
        key=sys_btn_key,
        help="Autoverificación interna en tiempo real sobre controles de calibración C0–C4. Clic para desplegar u ocultar el diagnóstico técnico.",
    ):
        st.session_state["show_hidden_sys_controls"] = not st.session_state.get(
            "show_hidden_sys_controls", False
        )
    if st.session_state.get("show_hidden_sys_controls", False):
        st.caption("Panel interno de diagnóstico (C0 negativo excluido; C1–C4 positivos viables):")
        df_sys_ctrl = pd.DataFrame(sys_ctrl_status["rows"])
        st.dataframe(df_sys_ctrl, width="stretch", hide_index=True)

    st.caption(
        f"Motores Químicos: RDKit={'✅ Activo' if HAS_RDKIT else '⚙️ Analítico'} | "
        f"Bóveda: {vault_db.backend_name}"
    )


# ============================================================================
# ENCABEZADO (CON NOMBRE DE PROYECTO / SESIÓN EN ESQUINA SUPERIOR DERECHA)
# ============================================================================

col_hdr_left, col_hdr_right = st.columns([2.2, 1.0])
with col_hdr_left:
    st.markdown(
        "### 🧬 CAD-Peptides — Arquitectura Modular para Péptidos Catiónicos Anfipáticos en Hélice α"
    )
with col_hdr_right:
    proj_display = st.session_state.get("project_name", "Proyecto_Sin_Nombre")
    hdr_target = st.session_state.get("infill_target_point")
    target_badge_html = ""
    if isinstance(hdr_target, dict) and hdr_target:
        q_t = hdr_target.get("net_charge_ph7_4")
        mu_t = hdr_target.get("mu_h")
        if q_t is not None and mu_t is not None:
            target_badge_html = (
                f'<div style="font-size:0.71rem; color:#FBBF24;">'
                f'🎯 Diana (X*,Y*): Q={float(q_t):+.2f} | μH={float(mu_t):.2f}'
                f"</div>"
            )
    st.markdown(
        f"""
        <div style="text-align:right; padding:0.45rem 0.85rem; border-radius:0.6rem;
                    border:1px solid rgba(56,189,248,0.45); background:rgba(15,23,42,0.75);">
            <div style="font-size:0.72rem; color:#94A3B8; letter-spacing:0.04em; text-transform:uppercase;">
                Proyecto / Sesión Activa
            </div>
            <div style="font-size:1.0rem; font-weight:700; color:#38BDF8;">
                📁 {proj_display}
            </div>
            <div style="font-size:0.74rem; color:#CBD5E1;">
                Pool activo: {len(filtered_pool)} / {len(peptide_pool)} | Plan: {cfg_sb.targeting_mode}
            </div>
            {target_badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

tab_panel0, tab_mod1, tab_mod2, tab_mod3, tab_panel4, tab_panel5, tab_manual = st.tabs(
    [
        "📥 Panel 0: Ingesta, Modificaciones y Ajuste de Longitud",
        "📊 Módulo 1: Descriptores 1D/2D, Rueda Helicoidal, Superficie 3D y Clustering",
        "🎯 Módulo 2: Predicción Multimodelo (ESM-2/Conformal + QSAR), Vida Media y Selectividad",
        "🌐 Módulo 3: Bases de Datos (DBAASP/APD3/CancerPPD), k-NN y Topología KDE/UMAP",
        "🧬 Panel 4: Rediseño, Mutador Anfipático (K/R), Infill NSGA-II y Bucle Cíclico",
        "🔬 Panel 5: Validación 3D Top-K (ESMFold/PEP-FOLD4) y Active Learning Wet-Lab",
        "📖 Manual y Fórmulas",
    ]
)


# ============================================================================
# PESTAÑA 1 — PANEL 0: INGESTA, TRADUCTOR DE MODIFICACIONES Y TRUNCAMIENTO
# ============================================================================

with tab_panel0:
    st.subheader("Panel 0: Ingesta Multimodal, Modificaciones Químicas y Ajuste Racional de Longitud")

    col_ing_left, col_ing_right = st.columns([1.25, 1.0])

    with col_ing_left:
        st.markdown("#### 1. Carga de Secuencias (FASTA, Sintaxis Abreviada Modificada, BILN, HELM o SMILES)")
        fmt_choice = st.selectbox(
            "Formato de entrada:",
            options=["AUTO", "FASTA", "MOD_INLINE", "BILN", "HELM", "SMILES"],
            index=0,
            help=(
                "Soporta FASTA estándar, anotaciones inline como Ac-GIGK[Orn]FLHSAKKFGK-NH2 "
                "o D-aminoácidos [dK], notación BILN separada por guiones, HELM o SMILES."
            ),
        )

        sample_input = (
            ">Demo_AMP_Orn_Amidated\n"
            "Ac-GIGK[Orn]FLHSAKKFGKAFVGEIMNS-NH2\n"
            ">Demo_AMP_dLys\n"
            "KLAKLAKKLAK[dK]AK-NH2"
        )
        raw_input_text = st.text_area(
            "Introduce una o más secuencias (o sube un archivo abajo):",
            value=sample_input,
            height=140,
        )

        uploaded_file = st.file_uploader(
            "O cargar archivo (.fasta, .fa, .txt, .csv):",
            type=["fasta", "fa", "txt", "csv"],
        )

        if st.button("➕ Procesar e Incorporar al Peptide Pool", type="primary"):
            content_to_parse = raw_input_text
            if uploaded_file is not None:
                content_to_parse = uploaded_file.read().decode("utf-8", errors="ignore")

            new_records = parse_batch_input(
                content_to_parse,
                input_format=fmt_choice,
                generation=0,
                origin_module="Panel0_Ingest",
                monomer_dict=monomer_dict,
            )
            if new_records:
                st.session_state["peptide_pool"].extend(new_records)
                ensure_generation_active(0)
                invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                st.success(f"Se incorporaron {len(new_records)} secuencias al Peptide Pool activo.")
                st.rerun()
            else:
                st.warning("No se encontraron secuencias válidas para incorporar.")

    with col_ing_right:
        st.markdown("#### 2. Diccionario de Modificaciones y Monómeros No Naturales (`data/monomers/`)")
        nnaa_table = []
        for code, info in monomer_dict.get("non_natural_monomers", {}).items():
            nnaa_table.append(
                {
                    "Token": f"[{code}]",
                    "Nombre": info.get("name", ""),
                    "Eq. Canónico": info.get("canonical_aa", ""),
                    "ΔMW vs Canónico (Da)": float(info.get("delta_mw_vs_canonical", 0.0)),
                    "Carga pH 7.4": float(info.get("charge_ph7_4", 0.0)),
                    "H (Eisenberg)": float(info.get("eisenberg_hydrophobicity", 0.0)),
                }
            )
        with st.container():
            st.dataframe(style_numeric_dataframe(pd.DataFrame(nnaa_table)), width="stretch")

        with st.expander("Ver Modificaciones Terminales Soportadas (`Ac-`, `For-`, `Myr-`, `-NH2`, `-OMe`)"):
            term_rows = []
            for side, group in monomer_dict.get("terminal_modifications", {}).items():
                for k, v in group.items():
                    term_rows.append(
                        {
                            "Extremo": side.upper(),
                            "Símbolo": k,
                            "Nombre": v.get("name"),
                            "ΔMW (Da)": float(v.get("delta_mw", 0.0)),
                            "ΔCarga": float(v.get("delta_charge_ph7_4", 0.0)),
                        }
                    )
            st.dataframe(style_numeric_dataframe(pd.DataFrame(term_rows)), width="stretch")

    st.divider()

    # Subsección 3: Ajuste Racional de Longitud (Truncamiento por Ventana Deslizante)
    st.markdown("#### 3. Ajuste Racional de Longitud por Acoplamiento Hidrofóbico de Membrana (Truncamiento)")
    if filtered_pool:
        col_tr1, col_tr2, col_tr3 = st.columns([1.2, 1.2, 1.0])
        p0_by_id = {r.id: r for r in filtered_pool}
        p0_ids = list(p0_by_id.keys())
        with col_tr1:
            selected_trunc_id = st.selectbox(
                "Secuencia precursora a recortar:",
                options=p0_ids,
                index=0,
                format_func=lambda rid: f"{p0_by_id[rid].name} ({p0_by_id[rid].descriptors.length} aa | {rid[:8]})",
                key="p0_trunc_parent_id",
            )
            selected_trunc_rec = p0_by_id[selected_trunc_id]
        with col_tr2:
            trunc_mode = st.selectbox(
                "Modo biofísico de interacción con membrana:",
                options=[
                    "transmembrane_pore",
                    "carpet_surface",
                ],
                format_func=lambda m: (
                    "Poro Transmembrana / Barril-Duela / Toroidal (20–23 aa)"
                    if m == "transmembrane_pore"
                    else "Modelo de Alfombra / Superficie (12–18 aa)"
                ),
            )
        with col_tr3:
            top_k_trunc = st.slider("Mostrar mejores N subsecuencias:", min_value=3, max_value=25, value=8)

        trunc_candidates = sliding_window_truncation(
            selected_trunc_rec,
            mechanism_mode=trunc_mode,
            monomer_dict=monomer_dict,
        )

        if trunc_candidates:
            df_trunc = pd.DataFrame([c.__dict__ for c in trunc_candidates[:top_k_trunc]])[
                [
                    "start_pos",
                    "end_pos",
                    "length",
                    "subsequence",
                    "membrane_matching_score",
                    "mu_h",
                    "net_charge_ph7_4",
                    "hydrophobic_ratio",
                    "aliphatic_index",
                    "boman_index",
                    "helix_propensity_pct",
                    "flanking_anchor_score",
                ]
            ]
            with st.container():
                st.dataframe(style_numeric_dataframe(df_trunc), width="stretch")

            selected_subseqs = st.multiselect(
                "Selecciona subsecuencias truncadas para enviar al Peptide Pool (Nueva Generación):",
                options=[
                    f"[{c.start_pos}..{c.end_pos}] ({c.length} aa): {c.subsequence} (Score={c.membrane_matching_score:.3f})"
                    for c in trunc_candidates[:top_k_trunc]
                ],
            )
            if st.button("✂️ Incorporar Subsecuencias Seleccionadas al Pool") and selected_subseqs:
                added_count = 0
                for label_str in selected_subseqs:
                    idx_cand = [
                        f"[{c.start_pos}..{c.end_pos}] ({c.length} aa): {c.subsequence} (Score={c.membrane_matching_score:.3f})"
                        for c in trunc_candidates[:top_k_trunc]
                    ].index(label_str)
                    cand = trunc_candidates[idx_cand]
                    raw_sub = cand.raw_subsequence or cand.subsequence
                    can_s, c_info = parse_modified_sequence_string(
                        raw_sub, input_format="AUTO", monomer_dict=monomer_dict
                    )
                    new_rec = PeptideRecord(
                        id=f"trunc_{uuid.uuid4().hex[:8]}",
                        name=f"{selected_trunc_rec.name}_T{cand.start_pos}_{cand.end_pos}",
                        raw_sequence=raw_sub,
                        canonical_sequence=can_s,
                        parent_id=selected_trunc_rec.id,
                        generation=selected_trunc_rec.generation + 1,
                        origin_module="Panel0_Truncation",
                        locked_positions=[],
                        chem_info=c_info,
                        notes=cand.rationale,
                    )
                    enrich_peptide_record(new_rec, monomer_dict=monomer_dict, filter_cfg=st.session_state["filter_config"])
                    st.session_state["peptide_pool"].append(new_rec)
                    added_count += 1
                ensure_generation_active(selected_trunc_rec.generation + 1)
                invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                st.success(f"Se añadieron {added_count} subsecuencias truncadas al Peptide Pool.")
                st.rerun()
        else:
            st.info(
                f"La secuencia seleccionada ({selected_trunc_rec.descriptors.length} aa) es más corta "
                "que la ventana mínima del modo elegido."
            )

    st.divider()

    # Subsección 4: Generador Rápido de Biblioteca Semilla (<= 5 mutaciones)
    st.markdown("#### 4. Diversificación Inicial Opcional: Generador de Biblioteca Semilla (Máx. 5 Mutaciones)")
    if filtered_pool:
        col_sd1, col_sd2, col_sd3 = st.columns(3)
        with col_sd1:
            seed_parent_id = st.selectbox(
                "Secuencia base para diversificar:",
                options=p0_ids,
                format_func=lambda rid: f"{p0_by_id[rid].name} ({p0_by_id[rid].descriptors.length} aa | {rid[:8]})",
                key="seed_parent_select_id",
            )
            seed_parent = p0_by_id[seed_parent_id]
        with col_sd2:
            max_mut_seed = st.slider(
                "Máximo de mutaciones simultáneas (Límite estricto <= 5):",
                min_value=1,
                max_value=5,
                value=3,
            )
        with col_sd3:
            n_seed_vars = st.slider(
                "Número de variantes semilla a generar:",
                min_value=3,
                max_value=30,
                value=8,
            )

        pos_options_seed = [
            f"Pos {i + 1} ({aa})" for i, aa in enumerate(seed_parent.canonical_sequence)
        ]
        locked_seed_labels = st.multiselect(
            "Posiciones a conservar/bloquear manualmente (sin bloqueos por defecto):",
            options=pos_options_seed,
            default=[],
        )
        locked_seed_indices = [int(lbl.split()[1]) for lbl in locked_seed_labels]

        if st.button("🌱 Generar y Añadir Biblioteca Semilla al Pool"):
            seed_variants = generate_seed_library(
                seed_parent,
                max_mutations=max_mut_seed,
                n_variants=n_seed_vars,
                locked_positions=locked_seed_indices,
                monomer_dict=monomer_dict,
            )
            if seed_variants:
                st.session_state["peptide_pool"].extend(seed_variants)
                ensure_generation_active(seed_parent.generation + 1)
                invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                st.success(
                    f"Se generaron {len(seed_variants)} variantes semilla (Gen_{seed_parent.generation + 1}) "
                    "y se enviaron al Peptide Pool."
                )
                st.rerun()


# ============================================================================
# PESTAÑA 2 — MÓDULO 1: DESCRIPTORES 1D/2D Y VISUALIZACIÓN MULTIDIMENSIONAL
# ============================================================================

with tab_mod1:
    if not filtered_pool:
        st.warning("El Peptide Pool activo está vacío. Carga secuencias en el Panel 0 o restaura los controles.")
    else:
        st.subheader("Módulo 1: Caracterización Fisicoquímica 1D/2D (Escala de Colores) y Topografía Estructural")

        df_master = records_to_dataframe(filtered_pool)
        all_m1_table_cols = [
            "name",
            "generation",
            "length",
            "mw",
            "net_charge_ph7_4",
            "net_charge_ph7_0",
            "net_charge_ph6_4",
            "delta_charge_tumor_blood",
            "charge_density",
            "pi",
            "mu_h",
            "mu_h_global",
            "phi_apolar_deg",
            "phi_polar_deg",
            "hydrophobic_ratio",
            "aliphatic_index",
            "boman_index",
            "gravy",
            "hydrophobicity_eisenberg",
            "instability_index",
            "trypsin_sites",
            "proteolysis_protection_pct",
            "aggregation_score",
            "max_aggregation_window",
            "solubility_score",
            "spps_difficulty_score",
            "developability_score",
            "aromaticity",
            "flexibility_avg",
            "shannon_entropy",
            "extinction_coeff_reduced",
            "biosynthesis_energy_cost",
            "basic_fraction",
            "acidic_fraction",
            "polar_neutral_fraction",
            "k_to_r_ratio",
            "helix_propensity_pct",
            "sec_struct_helix_frac",
            "sec_struct_turn_frac",
            "sec_struct_sheet_frac",
            "half_life_min",
            "crippen_logp",
            "crippen_mr",
            "tpsa",
            "fraction_csp3",
            "acp_score",
            "hc50_um",
            "viability_status",
            "raw_sequence",
        ]
        available_m1_cols = [c for c in all_m1_table_cols if c in df_master.columns]

        with st.container():
            st.caption(
                "💡 Selecciona una o más filas en la tabla (o puntos en las gráficas) para resaltarlas en toda la aplicación."
            )
            render_selectable_dataframe(
                df_full=df_master,
                display_cols=available_m1_cols,
                widget_key="tbl_m1_master",
                id_col="id",
            )

        st.divider()

        # Subpanel A: Rueda Helicoidal Interactiva y Bloqueo Manual de Posiciones
        st.markdown(
            "#### 🎡 Proyección de Rueda Helicoidal Interactiva (100°/residuo) — "
            "Residuos Hidrofóbicos y Cara Apolar en GRIS"
        )
        col_wh_cfg1, col_wh_cfg2 = st.columns([1.2, 1.8])
        rec_by_id_m1 = {r.id: r for r in filtered_pool}
        rec_ids_m1 = list(rec_by_id_m1.keys())

        with col_wh_cfg1:
            primary_pep_id = st.selectbox(
                "Péptido principal:",
                options=rec_ids_m1,
                index=min(1, len(rec_ids_m1) - 1),
                format_func=lambda rid: f"{rec_by_id_m1[rid].name} (Gen_{rec_by_id_m1[rid].generation} | {rid[:8]})",
                key="m1_primary_pep_sel",
            )
            primary_rec = rec_by_id_m1[primary_pep_id]

            compare_mode = st.checkbox("Comparar lado a lado con un segundo péptido", value=True)
            secondary_pep_id = None
            if compare_mode and len(rec_ids_m1) > 1:
                default_sec_idx = min(4, len(rec_ids_m1) - 1)
                secondary_pep_id = st.selectbox(
                    "Péptido de comparación:",
                    options=rec_ids_m1,
                    index=default_sec_idx,
                    format_func=lambda rid: f"{rec_by_id_m1[rid].name} (Gen_{rec_by_id_m1[rid].generation} | {rid[:8]})",
                    key="m1_secondary_pep_sel",
                )

            polar_half_angle = st.slider(
                "Semi-apertura del hemisferio polar (Δφ máx. en grados):",
                min_value=45,
                max_value=90,
                value=70,
                step=5,
            )

        with col_wh_cfg2:
            st.markdown(f"**Bloqueo Manual de Posiciones para `{primary_rec.name}`** *(Sin bloqueos por defecto)*")
            pos_labels = [
                f"{pt.index}:{pt.token}" for pt in primary_rec.helical.wheel_points
            ]
            current_locked_labels = [
                f"{pt.index}:{pt.token}"
                for pt in primary_rec.helical.wheel_points
                if pt.index in primary_rec.locked_positions
            ]
            updated_locked_labels = st.multiselect(
                "Selecciona residuos a bloquear/conservar (se resaltan con 🔒 en la rueda helicoidal):",
                options=pos_labels,
                default=current_locked_labels,
                key=f"lock_sel_{primary_rec.id}",
            )
            updated_locked_positions = [int(item.split(":")[0]) for item in updated_locked_labels]
            if sorted(updated_locked_positions) != sorted(primary_rec.locked_positions):
                primary_rec.locked_positions = sorted(updated_locked_positions)
                enrich_peptide_record(
                    primary_rec,
                    monomer_dict=monomer_dict,
                    filter_cfg=st.session_state["filter_config"],
                )
                # Diferir la sincronización del widget equivalente en Panel 4 al próximo rerun
                pending_locks = set(st.session_state.get("_pending_lock_sync_ids", []))
                pending_locks.add(primary_rec.id)
                st.session_state["_pending_lock_sync_ids"] = pending_locks
                invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                st.rerun()

            m_c1, m_c2, m_c3, m_c4, m_c5 = st.columns(5)
            m_c1.metric("μH (ventana/global)", f"{primary_rec.helical.mu_h:.2f} / {primary_rec.helical.mu_h_global:.2f}")
            m_c2.metric("Carga 7.4 / 6.4 (ΔZ)", f"{primary_rec.descriptors.net_charge_ph7_4:+.2f} / {primary_rec.descriptors.net_charge_ph6_4:+.2f}")
            m_c3.metric("Desarrollabilidad", f"{primary_rec.developability.developability_score:.2f} ({'OK' if primary_rec.developability.developability_pass else 'Alerta'})")
            m_c4.metric("Tripsina / SPPS", f"{primary_rec.developability.trypsin_sites} sitios / {primary_rec.developability.spps_difficulty_score:.0f}")
            m_c5.metric("Centro Polar (φ_polar)", f"{primary_rec.helical.phi_polar_deg:.1f}°")
            if primary_rec.helical.conformational_warnings:
                st.warning(" | ".join(primary_rec.helical.conformational_warnings))

        if compare_mode and secondary_pep_id:
            secondary_rec = rec_by_id_m1[secondary_pep_id]
            c_wheel1, c_wheel2 = st.columns(2)
            with c_wheel1:
                fig_w1 = plot_helical_wheel(
                    primary_rec, polar_arc_half_width_deg=float(polar_half_angle)
                )
                st.plotly_chart(fig_w1, width="stretch")
            with c_wheel2:
                fig_w2 = plot_helical_wheel(
                    secondary_rec, polar_arc_half_width_deg=float(polar_half_angle)
                )
                st.plotly_chart(fig_w2, width="stretch")
        else:
            fig_w1 = plot_helical_wheel(
                primary_rec, polar_arc_half_width_deg=float(polar_half_angle)
            )
            st.plotly_chart(fig_w1, width="stretch")

        with st.expander(f"📋 Ver Tabla Posicional de Fase Angular e Hidrofobicidad para {primary_rec.name}"):
            wheel_rows = [
                {
                    "Posición (i)": pt.index,
                    "Residuo": pt.token,
                    "Canónico": pt.canonical_aa,
                    "Categoría": pt.category,
                    "Ángulo δ_i (°)": round(pt.angle_deg, 1),
                    "Δφ al Centro Polar (°)": round(pt.delta_phi_polar_deg, 1),
                    "Δφ al Centro Apolar (°)": round(pt.delta_phi_apolar_deg, 1),
                    "En Cara Polar (<= Δφ)": "✅ Sí" if pt.delta_phi_polar_deg <= polar_half_angle else "No",
                    "H (Eisenberg)": pt.hydrophobicity,
                    "Bloqueado": "🔒 Sí" if pt.is_locked else "Libre",
                }
                for pt in primary_rec.helical.wheel_points
            ]
            st.dataframe(style_numeric_dataframe(pd.DataFrame(wheel_rows)), width="stretch")

        st.divider()

        # Subpanel B: Menú Ampliado de Variables Fisicoquímicas para Espacio Químico 2D y Superficie 3D
        st.markdown("#### 🏔️ Analizador del Espacio Químico 2D y Superficie Topográfica 3D (Menú Ampliado de 48 Variables)")

        plottable_keys = [k for k in PLOTTABLE_DESCRIPTOR_LABELS if k in df_master.columns]

        with st.expander("📖 Ver Catálogo Completo de Variables Fisicoquímicas, Estructurales, Atómicas y Funcionales Disponibles"):
            cat_rows = [
                {"Código Interno": k, "Descripción y Herramienta Bioinformática": v}
                for k, v in PLOTTABLE_DESCRIPTOR_LABELS.items()
                if k in plottable_keys
            ]
            st.dataframe(pd.DataFrame(cat_rows), width="stretch")

        c_ax1, c_ax2, c_ax3, c_ax4 = st.columns(4)
        idx_x = plottable_keys.index("aliphatic_index") if "aliphatic_index" in plottable_keys else 0
        idx_y = plottable_keys.index("boman_index") if "boman_index" in plottable_keys else 1
        idx_z = plottable_keys.index("hc50_um") if "hc50_um" in plottable_keys else 2
        idx_sz = plottable_keys.index("mu_h") if "mu_h" in plottable_keys else 0

        with c_ax1:
            x_axis_col = st.selectbox(
                "Variable Eje X:",
                options=plottable_keys,
                index=idx_x,
                format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
            )
        with c_ax2:
            y_axis_col = st.selectbox(
                "Variable Eje Y:",
                options=plottable_keys,
                index=idx_y,
                format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
            )
        with c_ax3:
            z_axis_col = st.selectbox(
                "Variable Eje Z (Superficie 3D y Color 2D):",
                options=plottable_keys,
                index=idx_z,
                format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
            )
        with c_ax4:
            size_axis_col = st.selectbox(
                "Variable Tamaño de Burbuja (2D):",
                options=plottable_keys,
                index=idx_sz,
                format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
            )

        fig_2d = plot_chemical_space_2d(
            filtered_pool,
            x_col=x_axis_col,
            y_col=y_axis_col,
            color_col=z_axis_col,
            size_col=size_axis_col,
            selected_ids=selected_ids,
        )
        ev_2d = st.plotly_chart(
            fig_2d,
            width="stretch",
            key="plt_m1_2d",
            on_select="rerun",
            selection_mode=("points", "box", "lasso"),
        )
        sync_plotly_selection(ev_2d, df_master["id"].tolist(), widget_key="plt_m1_2d")

        st.markdown("##### 🏔️ Panel Multi-Superficie Topográfica 3D (4 Gráficos Simultáneos)")
        render_3d_surfaces = st.checkbox(
            "Renderizar 4 Superficies Topográficas 3D interpoladas (`scipy.griddata`)",
            value=False,
            key="chk_render_m1_3d",
            help="Desactivado por defecto para mantener interacción instantánea en cada clic.",
        )
        surface_presets = [
            ("Superficie 1 — Seguridad Hemolítica (HC50)", "aliphatic_index", "boman_index", "hc50_um"),
            ("Superficie 2 — Potencia Anticancerígena (ACP)", "net_charge_ph7_4", "mu_h", "acp_score"),
            ("Superficie 3 — Potencia Antimicrobiana (AMP)", "hydrophobic_ratio", "helix_propensity_pct", "amp_ensemble_prob"),
            ("Superficie 4 — Estabilidad / Desarrollabilidad", "solubility_score", "spps_difficulty_score", "developability_score"),
        ]

        if render_3d_surfaces:
            for row_idx in range(2):
                surf_cols = st.columns(2)
                for col_idx in range(2):
                    s_idx = row_idx * 2 + col_idx
                    s_title, def_x, def_y, def_z = surface_presets[s_idx]
                    with surf_cols[col_idx]:
                        st.markdown(f"**{s_title}**")
                        sc1, sc2, sc3 = st.columns(3)
                        with sc1:
                            sx_col = st.selectbox(
                                "Eje X:",
                                options=plottable_keys,
                                index=plottable_keys.index(def_x) if def_x in plottable_keys else 0,
                                format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
                                key=f"m1_3d_x_{s_idx}",
                            )
                        with sc2:
                            sy_col = st.selectbox(
                                "Eje Y:",
                                options=plottable_keys,
                                index=plottable_keys.index(def_y) if def_y in plottable_keys else 1,
                                format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
                                key=f"m1_3d_y_{s_idx}",
                            )
                        with sc3:
                            sz_col = st.selectbox(
                                "Eje Z:",
                                options=plottable_keys,
                                index=plottable_keys.index(def_z) if def_z in plottable_keys else 2,
                                format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
                                key=f"m1_3d_z_{s_idx}",
                            )
                        fig_3d_sub = plot_response_surface_3d(
                            filtered_pool,
                            x_col=sx_col,
                            y_col=sy_col,
                            z_col=sz_col,
                            selected_ids=selected_ids,
                            height=440,
                        )
                        st.plotly_chart(fig_3d_sub, width="stretch", key=f"plt_m1_3d_{s_idx}")

        st.divider()

        # Subpanel C: Clustering Jerárquico Aglomerativo y Clustermap
        st.markdown("#### 🌳 Clustering Jerárquico Aglomerativo y Mapa de Calor Z-Score (`scipy.cluster.hierarchy`)")
        col_cl1, col_cl2 = st.columns([2.2, 1.0])
        default_clust_cols = [
            c
            for c in (
                "mw",
                "net_charge_ph7_4",
                "charge_density",
                "pi",
                "mu_h",
                "hydrophobic_ratio",
                "aliphatic_index",
                "boman_index",
                "gravy",
                "flexibility_avg",
                "shannon_entropy",
                "hc50_um",
                "acp_score",
            )
            if c in plottable_keys
        ]
        with col_cl1:
            selected_cluster_features = st.multiselect(
                "Variables incluidas en la matriz de similitud jerárquica:",
                options=plottable_keys,
                default=default_clust_cols,
                format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
            )
        with col_cl2:
            linkage_method = st.selectbox(
                "Método de agrupamiento (Linkage):",
                options=["ward", "complete", "average", "single"],
                index=0,
            )

        if len(filtered_pool) >= 2 and len(selected_cluster_features) >= 2:
            fig_clust = plot_hierarchical_clustering(
                filtered_pool,
                feature_cols=selected_cluster_features,
                method=linkage_method,
            )
            st.plotly_chart(fig_clust, width="stretch")
        else:
            st.info("Selecciona al menos 2 péptidos y 2 descriptores para construir el dendrograma.")


# ============================================================================
# PESTAÑA 3 — MÓDULO 2: PREDICCIÓN MULTIMODELO (5x ACP / 5x AMP), VIDA MEDIA Y SELECTIVIDAD
# ============================================================================

with tab_mod2:
    if not filtered_pool:
        st.warning("El Peptide Pool activo está vacío. Carga secuencias en el Panel 0 o restaura los controles.")
    else:
        st.subheader(
            "Módulo 2: Predicción Funcional Multimodelo (5 Predictores ACP + 5 Predictores AMP), "
            "Vida Media (Cavaco) y Selectividad"
        )

        # Semáforo epistémico del pool visible
        n_heur_m2 = sum(
            1 for r in filtered_pool if r.functional.is_heuristic_fallback and not r.functional.is_experimental_ref
        )
        n_plm_in_m2 = sum(
            1
            for r in filtered_pool
            if (not r.functional.is_heuristic_fallback) and r.functional.ad_status in ("In-Domain", "Borderline")
        )
        n_plm_ood_m2 = sum(
            1
            for r in filtered_pool
            if (not r.functional.is_heuristic_fallback) and r.functional.ad_status == "Out-of-Domain"
        )
        n_exp_m2 = sum(
            1 for r in filtered_pool if r.functional.is_experimental_ref or r.functional.experimental_reference is not None
        )
        ev_c1, ev_c2, ev_c3, ev_c4 = st.columns(4)
        ev_c1.metric("⚠️ QSAR Heurístico Local", n_heur_m2)
        ev_c2.metric("🧠 Conformal 90% (In/Border)", n_plm_in_m2)
        ev_c3.metric("🚫 Out-of-Domain (AD)", n_plm_ood_m2)
        ev_c4.metric("🧪 Ref. Experimental", n_exp_m2)
        if n_heur_m2 > 0:
            st.warning(
                f"**Nivel de evidencia epistémica:** {n_heur_m2}/{len(filtered_pool)} péptido(s) visibles usan "
                "únicamente **heurísticas QSAR locales deterministas** (`QSAR_Heuristic_Local`). "
                "Ejecuta **🧠 Evaluar Pool (ESM-2 + Conformal 90%)** antes de seleccionar candidatos para síntesis."
            )

        # 1. Estado de los 12 Conectores Predictivos Redundantes
        conn_status = get_connectors_status()
        all_connectors_heuristic = all(v["is_heuristic_only"] for v in conn_status.values())
        with st.expander(
            "🔌 Estado de la Batería de 12 Conectores Predictivos (`AntiCP2`, `MLACP2`, `xDeep-AcPEP`, "
            "`ACP-BC`, `ENNAACT`, `PyAMPA`, `Macrel`, `amPEPpy`, `CAMPr4`, `DBAASP-PGA`, `ToxinPred3`, `HemoPI2`)",
            expanded=False,
        ):
            conn_rows = [
                {
                    "Conector": k,
                    "Función y Arquitectura": v["description"],
                    "Backend Activo": v["active_backend"],
                    "Modo": (
                        "✅ CLI Externo (Batch)"
                        if v["external_installed"]
                        else (
                            "⚠️ CLI No Instalado (Fallback QSAR)"
                            if v.get("has_external_adapter")
                            else "🧪 Heurística QSAR Local (Sin conector externo)"
                        )
                    ),
                }
                for k, v in conn_status.items()
            ]
            st.dataframe(pd.DataFrame(conn_rows), width="stretch")

        # 1B. Suite ML Calibrada (ESM-2 + Morgan RDKit + Conformal Prediction 90% + AD)
        with st.expander(
            "🧠 Suite ML Calibrada (ESM-2 8M + Morgan RDKit + Conformal Prediction 90% + Dominio de Aplicabilidad)",
            expanded=True,
        ):
            plm_eng = _get_cached_plm_engine()
            plm_stat = plm_eng.get_status()
            loaded_suite = st.session_state.get("conformal_plm_suite") or ConformalPLMPredictorSuite.load()
            if loaded_suite is not None:
                st.session_state["conformal_plm_suite"] = loaded_suite

            col_plm1, col_plm2, col_plm3 = st.columns([1.4, 1.0, 1.0])
            with col_plm1:
                st.caption(
                    f"Motor PLM: `{plm_stat['model_id']}` | Dispositivo: **{plm_stat['device'].upper()}** | "
                    f"RDKit Morgan: {'✅' if plm_stat['has_rdkit_fp'] else '❌'}"
                )
                if loaded_suite is not None and loaded_suite.metadata:
                    meta = loaded_suite.metadata
                    cm = meta.get("cal_metrics", {})
                    n_tr = int(meta.get("n_train", 0) or 0)
                    n_cal = int(meta.get("n_cal", 0) or 0)
                    acp_auc = cm.get("cal_acp_auroc", "-")
                    amp_auc = cm.get("cal_amp_auroc", "-")
                    st.caption(
                        f"Modelo calibrado: `n={meta.get('n_total')}` (`train={n_tr}`, `cal={n_cal}`, "
                        f"`{meta.get('n_clusters')}` clústeres ≤40% id) | "
                        f"Cobertura objetivo: **{int(meta.get('coverage_target', 0.9)*100)}%** | "
                        f"AUROC ACP/AMP: `{acp_auc}` / `{amp_auc}` | "
                        f"HC50 MAE cal: `{cm.get('cal_hc50_mae_um', '-')} µM` (cov `{cm.get('cal_hc50_coverage', '-')}`)"
                    )
                    if 0 < n_tr < 160:
                        st.warning(
                            f"⚠️ **Tamaño muestral reducido (`n_train={n_tr} < 160`):** la suite usa regresión lineal/logística "
                            "regularizada con intervalos conformales amplios; amplía la bóveda en Módulo 3 o ingesta datos *Wet-Lab*."
                        )
            with col_plm2:
                if st.button("🧠 Evaluar Pool (ESM-2 + Conformal 90%)", type="primary", width="stretch", key="btn_eval_plm_pool"):
                    with st.spinner("Calculando embeddings ESM-2 + Morgan y predicciones conformales..."):
                        suite_now = get_or_train_conformal_suite(vault=vault_db, engine=plm_eng, force_retrain=False)
                        st.session_state["conformal_plm_suite"] = suite_now
                        evaluate_pool_with_plm_conformal(
                            st.session_state["peptide_pool"],
                            conformal_suite=suite_now,
                            filter_cfg=st.session_state["filter_config"],
                            engine=plm_eng,
                        )
                        invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                    st.success("Pool evaluado con intervalos Conformal 90% y Dominio de Aplicabilidad (AD).")
                    st.rerun()
            with col_plm3:
                if st.button("🔄 Reentrenar Suite desde Bóveda", width="stretch", key="btn_retrain_plm_suite"):
                    with st.spinner("Entrenando y calibrando por clústeres ≤40% identidad..."):
                        suite_now = get_or_train_conformal_suite(vault=vault_db, engine=plm_eng, force_retrain=True)
                        st.session_state["conformal_plm_suite"] = suite_now
                    st.success(f"Suite reentrenada sobre {suite_now.metadata.get('n_total', 0)} secuencias.")
                    st.rerun()

        # 2. Reglas de Exclusión y Función de Deseabilidad (Derringer-Suich)
        cfg_current: FilterConfig = st.session_state["filter_config"]
        active_mode_lbl = TARGETING_PROFILES.get(cfg_current.targeting_mode, {}).get("label", cfg_current.targeting_mode)
        st.markdown(
            f"#### 🚦 Reglas de Exclusión y Deseabilidad (Derringer-Suich) — Plan Activo: **{active_mode_lbl}**"
        )
        col_f1, col_f2, col_f3, col_f4, col_f5 = st.columns([1.0, 1.0, 1.0, 1.0, 1.1])

        acp_disabled_m2 = cfg_current.targeting_mode == "AMP_FOCUSED"
        amp_disabled_m2 = cfg_current.targeting_mode == "ACP_FOCUSED"
        with col_f1:
            min_acp_ui = st.slider(
                "1. Corte Score ACP mín. (0–3):",
                min_value=1.0,
                max_value=2.95,
                value=float(cfg_current.min_acp_score),
                step=0.05,
                disabled=acp_disabled_m2,
                help="No aplica en perfil AMP_FOCUSED." if acp_disabled_m2 else "Umbral mínimo de Score ACP.",
                key="m2_min_acp_slider",
            )
        with col_f2:
            min_amp_ui = st.slider(
                "2. Corte Consenso AMP mín. (0–1):",
                min_value=0.40,
                max_value=0.95,
                value=float(getattr(cfg_current, "min_amp_prob", 0.75)),
                step=0.05,
                disabled=amp_disabled_m2,
                help="No aplica en perfil ACP_FOCUSED." if amp_disabled_m2 else "Umbral mínimo de consenso AMP.",
                key="m2_min_amp_slider",
            )
        with col_f3:
            max_tox_hemo_ui = st.slider(
                "3. Corte Suma Tox + Hemo máx. (0–2):",
                min_value=0.20,
                max_value=1.50,
                value=float(cfg_current.max_tox_hemo_sum),
                step=0.05,
                key="m2_max_tox_slider",
            )
        with col_f4:
            min_hc50_ui = st.slider(
                "4. Corte HC50 mín. predicha (µM):",
                min_value=40.0,
                max_value=250.0,
                value=float(cfg_current.min_hc50_um),
                step=5.0,
                key="m2_min_hc50_slider",
            )

        exclude_ood_ui = st.checkbox(
            "🛡️ Excluir candidatos Out-of-Domain (AD) de Viables",
            value=bool(getattr(cfg_current, "exclude_out_of_domain", True)),
            key="m2_exclude_ood_chk",
            help="Bloquea la etiqueta ✅ VIABLE para secuencias clasificadas fuera del Dominio de Aplicabilidad (AD).",
        )

        active_filter_cfg = FilterConfig(
            min_acp_score=min_acp_ui,
            min_amp_prob=min_amp_ui,
            max_tox_hemo_sum=max_tox_hemo_ui,
            min_hc50_um=min_hc50_ui,
            targeting_mode=cfg_current.targeting_mode,
            exclude_out_of_domain=exclude_ood_ui,
        )
        filters_changed = (
            abs(active_filter_cfg.min_acp_score - cfg_current.min_acp_score) > 1e-6
            or abs(active_filter_cfg.min_amp_prob - getattr(cfg_current, "min_amp_prob", 0.75)) > 1e-6
            or abs(active_filter_cfg.max_tox_hemo_sum - cfg_current.max_tox_hemo_sum) > 1e-6
            or abs(active_filter_cfg.min_hc50_um - cfg_current.min_hc50_um) > 1e-6
            or bool(active_filter_cfg.exclude_out_of_domain) != bool(getattr(cfg_current, "exclude_out_of_domain", True))
        )
        st.session_state["filter_config"] = active_filter_cfg

        # Reevaluar todo el pool para evitar flags obsoletos en generaciones ocultas
        apply_viability_filters_to_pool(peptide_pool, filter_cfg=active_filter_cfg)
        if filters_changed:
            invalidate_derived_caches(keep_3d_ids=[r.id for r in peptide_pool])
            st.rerun()
        viable_list = [r for r in filtered_pool if r.functional.passes_exclusion_filters]
        excluded_list = [r for r in filtered_pool if not r.functional.passes_exclusion_filters]

        with col_f5:
            st.metric(
                "Candidatos Viables / Evaluados",
                f"{len(viable_list)} / {len(filtered_pool)}",
                delta=f"{len(excluded_list)} excluidos por filtros",
                delta_color="normal" if viable_list else "inverse",
            )
            only_show_viable = st.checkbox("Mostrar solo candidatos VIABLES en la tabla", value=False)
            if st.button("🧹 Depurar Pool (Conservar solo Viables)", width="stretch", key="btn_m2_prune_pool"):
                all_viable = [
                    r for r in st.session_state["peptide_pool"] if r.functional.passes_exclusion_filters
                ]
                if all_viable:
                    st.session_state["_pending_destructive_action"] = {"action": "prune_non_viable"}
                    st.rerun()
                else:
                    st.warning("Ningún péptido supera actualmente los filtros para depurar el pool.")

        # 3. Tabla Semáforo Multimodelo con Escala de Colores y Selección Sincronizada
        display_records_m2 = viable_list if only_show_viable else filtered_pool
        df_m2 = records_to_dataframe(display_records_m2)
        if not df_m2.empty:
            rec_by_id = {r.id: r for r in display_records_m2}
            df_m2["advisor_suggestion"] = [
                suggest_next_best_action(rec_by_id[pid], active_filter_cfg)
                if pid in rec_by_id
                else "-"
                for pid in df_m2["id"]
            ]
            df_m2 = df_m2.sort_values(
                by=["passes_filters", "desirability_score", "selectivity_index"],
                ascending=[False, False, False],
            )
            m2_cols = [
                "name",
                "viability_status",
                "prediction_source",
                "ad_status",
                "ad_distance",
                "desirability_score",
                "conservative_desirability",
                "selectivity_index",
                "acp_score",
                "acp_ci_low",
                "acp_ci_high",
                "acp_ensemble_prob",
                "anticp2_prob",
                "mlacp2_prob",
                "xdeep_acpep_prob",
                "acp_bc_prob",
                "ennaact_prob",
                "amp_ensemble_prob",
                "amp_probability",
                "macrel_amp_prob",
                "ampeppy_prob",
                "campr4_prob",
                "dbaasp_pga_prob",
                "cpp_probability",
                "hc50_um",
                "hc50_ci_low",
                "hc50_ci_high",
                "tox_hemo_sum",
                "toxicity_prob",
                "hemolysis_prob",
                "half_life_min",
                "merci_acp_motifs",
                "filter_reasons",
                "advisor_suggestion",
            ]
            with st.container():
                render_selectable_dataframe(
                    df_full=df_m2,
                    display_cols=m2_cols,
                    widget_key="tbl_m2_functional",
                    id_col="id",
                )

        st.divider()

        # 4. Comparación de Predictores Redundantes (5x ACP y 5x AMP)
        st.markdown("#### 🔬 Consenso y Comparación de Herramientas Redundantes (5 Modelos Anticáncer + 5 Modelos Antimicrobianos)")
        if all_connectors_heuristic:
            st.info(
                "ℹ️ **Estimación QSAR heurística local:** Ningún predictor CLI externo (`AntiCP2`, `ToxinPred3`, etc.) "
                "está instalado; estas barras comparan perfiles QSAR deterministas locales y no inferencia de modelos ML publicados."
            )
        col_red_acp, col_red_amp = st.columns(2)
        with col_red_acp:
            fig_red_acp = plot_redundant_predictors_comparison(filtered_pool, domain="ACP")
            st.plotly_chart(fig_red_acp, width="stretch")
        with col_red_amp:
            fig_red_amp = plot_redundant_predictors_comparison(filtered_pool, domain="AMP")
            st.plotly_chart(fig_red_amp, width="stretch")

        st.divider()

        # 5. Gráficos Interactivos de Cuadrantes de Viabilidad y Radar Multiobjetivo
        col_v1, col_v2 = st.columns([1.15, 1.0])
        with col_v1:
            fig_quad = plot_viability_quadrants(
                filtered_pool, filter_cfg=active_filter_cfg, selected_ids=selected_ids
            )
            ev_quad = st.plotly_chart(
                fig_quad,
                width="stretch",
                key="plt_m2_quad",
                on_select="rerun",
                selection_mode=("points", "box", "lasso"),
            )
            sync_plotly_selection(
                ev_quad,
                [r.id for r in filtered_pool],
                widget_key="plt_m2_quad",
            )
        with col_v2:
            fig_radar = plot_multiobjective_radar(filtered_pool, selected_ids=selected_ids)
            st.plotly_chart(fig_radar, width="stretch")

        st.divider()

        # 6. Mapas de Calor de 6 Tejidos Tumorales (xDeep-AcPEP) y 11 Cepas Patógenas (PyAMPA)
        st.markdown("#### 🧫 Mapas de Actividad Específica por Tejido Tumoral (`xDeep-AcPEP`) y Cepa Microbiana (`PyAMPA`)")
        if all_connectors_heuristic:
            st.info(
                "ℹ️ **Simulación heurística por tejido/cepa:** Sin adaptadores externos instalados, estos mapas aplican "
                "desplazamientos paramétricos sobre la estimación QSAR base y deben interpretarse como guía exploratoria."
            )
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            fig_tissues = plot_xdeep_acpep_tissues_heatmap(filtered_pool)
            st.plotly_chart(fig_tissues, width="stretch")
        with col_t2:
            fig_strains = plot_pyampa_strain_heatmap(filtered_pool)
            st.plotly_chart(fig_strains, width="stretch")

        st.divider()

        # 7. Estabilidad Proteolítica y Ecuación de Vida Media de Cavaco
        st.markdown("#### ⏱️ Estabilidad Proteolítica: Vida Media Analítica de Cavaco (`t1/2`)")
        fig_cavaco = plot_cavaco_halflife_breakdown(filtered_pool)
        st.plotly_chart(fig_cavaco, width="stretch")

        with st.expander("⏱️ Ver Desglose Matemático de la Ecuación de Vida Media de Cavaco (`ln(t1/2)`)"):
            st.latex(
                r"\ln(t_{1/2}) = 2.226 + 0.053 \cdot \text{NP}_{\%} - 1.515 \cdot W_{\text{flag}} "
                r"+ 1.290 \cdot Y_{\text{flag}} - 1.052 \cdot \text{IP}_{\text{flag}}"
            )
            cavaco_rows = []
            for r in filtered_pool:
                has_d = any(
                    str(c).lower().startswith("d") and len(str(c)) == 2
                    for c in (r.chem_info.non_natural_positions or {}).values()
                )
                c_det = compute_cavaco_half_life_detailed(
                    r.canonical_sequence,
                    pi_value=r.descriptors.pi,
                    n_term_mod=r.chem_info.n_term_mod,
                    c_term_mod=r.chem_info.c_term_mod,
                    has_d_amino_acids=has_d,
                    non_natural_positions=r.chem_info.non_natural_positions,
                    proteolysis_protection_pct=r.developability.proteolysis_protection_pct,
                )
                cavaco_rows.append(
                    {
                        "Péptido": r.name,
                        "% No Polares (NP_pct)": round(c_det["np_pct"], 2),
                        "W_flag (>=1 Trp)": c_det["w_flag"],
                        "Y_flag (>=2 Tyr)": c_det["y_flag"],
                        "IP_flag (pI > 10)": c_det["ip_flag"],
                        "ln(t1/2) Base": round(c_det["ln_t_half"], 3),
                        "t1/2 Base (min)": round(c_det["t_half_min"], 2),
                        "t1/2 con Modificaciones (min)": round(c_det["t_half_modified_min"], 2),
                    }
                )
            st.dataframe(style_numeric_dataframe(pd.DataFrame(cavaco_rows)), width="stretch")


# ============================================================================
# PESTAÑA 4 — MÓDULO 3: BASES DE DATOS (DBAASP/APD3/CANCERPPD), k-NN Y UMAP/SOM
# ============================================================================

with tab_mod3:
    st.subheader(
        "Módulo 3: Bases de Datos Públicas (DBAASP / DRAMP / APD3 / CancerPPD), "
        "Caché Analítico Local, Vecindad k-NN y Topología UMAP / Kohonen SOM"
    )

    df_vault_all = _load_vault_df_cached(st.session_state["vault_version"])

    # 1. Panel de Sincronización Híbrida (Cliente Asíncrono + Ingesta Local data/dbs_raw/)
    col_db_sync1, col_db_sync2 = st.columns([1.35, 1.0])
    with col_db_sync1:
        st.markdown(
            f"#### 1. Bóveda Analítica Local (`{vault_db.db_path.name}` — Motor: {vault_db.backend_name}) y Sincronización Asíncrona"
        )
        cat_counts = (
            df_vault_all["activity_category"].value_counts().to_dict()
            if not df_vault_all.empty
            else {}
        )
        m_db1, m_db2, m_db3, m_db4, m_db5 = st.columns(5)
        m_db1.metric("Total Bóveda", len(df_vault_all))
        m_db2.metric("Dual AMP+ACP", cat_counts.get("Dual AMP+ACP", 0))
        m_db3.metric("ACP", cat_counts.get("ACP", 0))
        m_db4.metric("AMP", cat_counts.get("AMP", 0))
        m_db5.metric("Hemolytic/Toxic", cat_counts.get("Hemolytic/Toxic", 0))

        c_sync_opt1, c_sync_opt2, c_sync_opt3, c_sync_opt4 = st.columns([0.95, 0.95, 1.0, 1.1])
        with c_sync_opt1:
            chk_sync_dbaasp = st.checkbox("DBAASP v3", value=True, key="m3_chk_sync_dbaasp")
        with c_sync_opt2:
            chk_sync_dramp = st.checkbox("DRAMP FASTA", value=False, key="m3_chk_sync_dramp")
        with c_sync_opt3:
            num_sync_limit = st.number_input(
                "Lote remoto:", min_value=10, max_value=100, value=30, step=10, key="m3_num_sync_limit"
            )
        with c_sync_opt4:
            num_sync_offset = st.number_input(
                "Offset DBAASP:", min_value=0, max_value=5000, value=0, step=30, key="m3_num_sync_offset"
            )

        col_btn_sync, col_btn_recalc = st.columns(2)
        with col_btn_sync:
            if st.button(
                "🔄 Sincronizar API REST DBAASP/DRAMP + data/dbs_raw/ (Async)",
                type="primary",
                width="stretch",
            ):
                sync_client = AsyncDatabaseSyncClient(vault_db)
                sync_res = sync_client.sync_all_blocking(
                    max_remote_records=int(num_sync_limit),
                    enable_dramp=bool(chk_sync_dramp),
                    dbaasp_offset=int(num_sync_offset),
                    enable_dbaasp=bool(chk_sync_dbaasp),
                )
                st.session_state["last_sync_report"] = sync_res
                st.session_state["vault_version"] += 1
                st.rerun()
        with col_btn_recalc:
            if st.button(
                "🧮 Recalcular Descriptores M1 en Lote (Forzar)",
                width="stretch",
            ):
                scan_res = vault_db.ingest_raw_directory(force_recalculate=True)
                st.session_state["vault_version"] += 1
                st.success(
                    f"Descriptores M1 recalculados para {scan_res['total_in_vault']} secuencias en la bóveda."
                )
                st.rerun()

        if "last_sync_report" in st.session_state and st.session_state["last_sync_report"]:
            rep = st.session_state["last_sync_report"]
            fb_badge = " ⚠️ (Fallback local usado)" if rep.get("used_fallback") else " ✅ (Live API)"
            st.info(
                f"**Reporte de Sincronización Asíncrona{fb_badge}:** "
                + " | ".join(rep.get("messages", []))
                + f" (+{rep.get('new_remote_entries', 0)} nuevas remotas | Total en bóveda: **{rep.get('total_in_vault', len(df_vault_all))}**)."
            )

    with col_db_sync2:
        st.markdown("#### 📥 Importar Archivo Local a la Bóveda (`.fasta`, `.csv`, `.tsv`)")
        col_up_src, col_up_cat = st.columns(2)
        with col_up_src:
            up_source_name = st.selectbox(
                "Fuente de Base de Datos:",
                options=["APD3", "CancerPPD", "DBAASP", "DRAMP", "CAMPr4", "CustomDB"],
                index=0,
            )
        with col_up_cat:
            up_default_cat = st.selectbox(
                "Categoría por defecto (si no viene en columna):",
                options=["Dual AMP+ACP", "ACP", "AMP", "Hemolytic/Toxic"],
                index=0,
            )
        db_uploaded_file = st.file_uploader(
            "Subir archivo de secuencias para precalcular descriptores M1 en lote:",
            type=["csv", "tsv", "fasta", "fa", "txt"],
            key="db_mod3_uploader",
        )
        if st.button("📥 Ingestar Archivo en PeptideVaultDB", width="stretch") and db_uploaded_file is not None:
            raw_text = db_uploaded_file.read().decode("utf-8", errors="ignore")
            parsed_rows = vault_db.parse_file_content(
                content=raw_text,
                filename=db_uploaded_file.name,
                default_source=up_source_name,
                default_category=up_default_cat,
            )
            n_added = vault_db.ingest_raw_records(parsed_rows, force_recalculate=True)
            st.session_state["vault_version"] += 1
            st.success(
                f"Se procesaron e indexaron {n_added} secuencias con sus descriptores M1 en la bóveda local."
            )
            st.rerun()

    # Explorador Tabular de la Bóveda con Filtros y Escala de Colores
    with st.expander("🗄️ Explorar Tabla Completa de la Bóveda Local con Descriptores M1 Precalculados", expanded=False):
        all_sources = (
            sorted(df_vault_all["source_db"].unique().tolist())
            if not df_vault_all.empty
            else []
        )
        all_cats = (
            sorted(df_vault_all["activity_category"].unique().tolist())
            if not df_vault_all.empty
            else []
        )
        c_f_cat, c_f_src = st.columns(2)
        with c_f_cat:
            sel_db_cats = st.multiselect(
                "Filtrar por Categoría de Actividad:",
                options=all_cats,
                default=all_cats,
            )
        with c_f_src:
            sel_db_srcs = st.multiselect(
                "Filtrar por Base de Datos de Origen:",
                options=all_sources,
                default=all_sources,
            )
        df_vault_filtered = vault_db.load_dataframe(
            categories=sel_db_cats or None,
            sources=sel_db_srcs or None,
        )
        st.dataframe(style_numeric_dataframe(df_vault_filtered), width="stretch")

    st.divider()

    # 2. Rastreo de Similitud y Vecindad (k-NN en Descriptores M1 + Identidad Global Biopython / Levenshtein)
    st.markdown(
        "#### 2. Rastreo de Vecinos Más Cercanos (`k-NN` Fisicoquímico M1 + Homología Global `Biopython` / `Levenshtein`)"
    )
    if not filtered_pool:
        st.warning("Añade al menos un péptido al Peptide Pool activo para ejecutar la búsqueda k-NN.")
    else:
        col_knn1, col_knn2, col_knn3, col_knn4 = st.columns([1.2, 0.8, 0.8, 1.5])
        pool_knn_by_id = {r.id: r for r in filtered_pool}
        pool_knn_ids = list(pool_knn_by_id.keys())
        # Sincronizar consulta k-NN con el pool activo y la primera secuencia resaltada
        sel_in_knn = [rid for rid in selected_ids if rid in pool_knn_by_id]
        if sel_in_knn and tuple(sel_in_knn) != st.session_state.get("_m3_knn_last_sel"):
            st.session_state["knn_query_id_sel"] = sel_in_knn[0]
            st.session_state["_m3_knn_last_sel"] = tuple(sel_in_knn)
        elif st.session_state.get("knn_query_id_sel") not in pool_knn_by_id:
            st.session_state["knn_query_id_sel"] = pool_knn_ids[min(1, len(pool_knn_ids) - 1)]

        with col_knn1:
            knn_query_id = st.selectbox(
                "Péptido consulta (Query del Pool Activo):",
                options=pool_knn_ids,
                format_func=lambda rid: f"{pool_knn_by_id[rid].name} (Gen_{pool_knn_by_id[rid].generation} | {rid[:8]})",
                key="knn_query_id_sel",
            )
            knn_query_rec = pool_knn_by_id[knn_query_id]
        with col_knn2:
            k_neighbors_val = st.slider(
                "Número de vecinos (k):",
                min_value=3,
                max_value=25,
                value=10,
            )
        with col_knn3:
            knn_metric_val = st.selectbox(
                "Métrica k-NN:",
                options=["euclidean", "cosine", "manhattan"],
                index=0,
            )
        with col_knn4:
            knn_feature_cols = st.multiselect(
                "Descriptores M1 para distancia k-NN (Z-score):",
                options=DB_DESCRIPTOR_COLUMNS,
                default=DEFAULT_KNN_FEATURES,
                format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
            )

        knn_hits = find_nearest_neighbors(
            query_record=knn_query_rec,
            db_df=df_vault_all,
            k=k_neighbors_val,
            feature_cols=knn_feature_cols,
            metric=knn_metric_val,
        )
        st.session_state["mod3_last_knn_hits"] = knn_hits

        if knn_hits:
            col_knn_plot, col_knn_table = st.columns([1.05, 1.35])
            with col_knn_plot:
                fig_knn = plot_knn_distance_comparison(knn_query_rec.name, knn_hits)
                st.plotly_chart(fig_knn, width="stretch")
            with col_knn_table:
                df_knn_hits = pd.DataFrame([h.__dict__ for h in knn_hits])[
                    [
                        "neighbor_name",
                        "source_db",
                        "activity_category",
                        "descriptor_distance",
                        "sequence_identity_pct",
                        "levenshtein_distance",
                        "net_charge_ph7_4",
                        "mu_h",
                        "hydrophobic_ratio",
                        "aliphatic_index",
                        "boman_index",
                        "reported_mic_um",
                        "reported_ic50_um",
                        "reported_hc50_um",
                        "sequence",
                    ]
                ]
                with st.container():
                    st.dataframe(style_numeric_dataframe(df_knn_hits), width="stretch")

                neighbor_to_add = st.selectbox(
                    "Incorporar un vecino de la base de datos al Pool Activo como semilla:",
                    options=[
                        f"{h.neighbor_name} ({h.source_db} | {h.activity_category}) — {h.sequence}"
                        for h in knn_hits
                    ],
                )
                if st.button("➕ Añadir Vecino Seleccionado al Peptide Pool", width="stretch"):
                    sel_idx = [
                        f"{h.neighbor_name} ({h.source_db} | {h.activity_category}) — {h.sequence}"
                        for h in knn_hits
                    ].index(neighbor_to_add)
                    hit_obj = knn_hits[sel_idx]
                    can_s, c_info = parse_modified_sequence_string(
                        hit_obj.sequence, input_format="FASTA", monomer_dict=monomer_dict
                    )
                    new_db_rec = PeptideRecord(
                        id=f"db_{hit_obj.db_id}_{uuid.uuid4().hex[:4]}",
                        name=hit_obj.neighbor_name,
                        raw_sequence=hit_obj.sequence,
                        canonical_sequence=can_s,
                        parent_id=knn_query_rec.id,
                        generation=0,
                        origin_module=f"Mod3_{hit_obj.source_db}",
                        locked_positions=[],
                        chem_info=c_info,
                        notes=f"Referencia {hit_obj.source_db} ({hit_obj.activity_category}): {hit_obj.target_organisms}",
                    )
                    enrich_peptide_record(
                        new_db_rec,
                        monomer_dict=monomer_dict,
                        filter_cfg=st.session_state["filter_config"],
                    )
                    st.session_state["peptide_pool"].append(new_db_rec)
                    ensure_generation_active(0)
                    invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                    st.success(f"Se incorporó '{hit_obj.neighbor_name}' al Peptide Pool activo.")
                    st.rerun()

    st.divider()

    # 3. Topología del Espacio Químico Global (UMAP / KDE + Convex Hull AD y Kohonen SOM)
    st.markdown(
        "#### 3. Topología del Espacio Químico Global (`UMAP` + `KDE / Convex Hull AD`) y Mapas Autoorganizados (`MiniSom`)"
    )
    col_top0, col_top1, col_top2, col_top3 = st.columns([1.2, 1.0, 1.1, 0.9])
    with col_top0:
        hotspot_engine_mode = st.radio(
            "Motor de detección de zonas subexploradas:",
            options=["kde_hull", "som_legacy"],
            format_func=lambda m: (
                "KDE + Convex Hull AD (Fase 3 — Recomendado)"
                if m == "kde_hull"
                else "Kohonen SOM (Clásico)"
            ),
            index=0,
            key="mod3_hotspot_engine_mode",
        )
        use_plm_in_kde = st.checkbox(
            "Usar embeddings ESM-2 en proyección KDE/UMAP",
            value=False,
            disabled=(hotspot_engine_mode != "kde_hull"),
            key="mod3_use_plm_kde",
            help="Combina descriptores M1 con embeddings ESM-2 8M (caché DuckDB) antes de proyectar UMAP + KDE.",
        )
    with col_top1:
        manifold_method = st.selectbox(
            "Método de proyección continua 2D:",
            options=["umap", "tsne", "pca"],
            format_func=lambda m: {
                "umap": "UMAP (DB-fit congelado)",
                "tsne": "t-SNE (Vecindad Estocástica)",
                "pca": "PCA (Componentes Principales)",
            }[m],
            index=0,
        )
    with col_top2:
        color_by_manifold = st.selectbox(
            "Colorear mapa 2D por:",
            options=["activity_category"] + DB_DESCRIPTOR_COLUMNS,
            format_func=lambda k: (
                "Categoría de Actividad Reportada (Dual AMP+ACP / ACP / AMP / Hemo)"
                if k == "activity_category"
                else PLOTTABLE_DESCRIPTOR_LABELS.get(k, k)
            ),
            index=0,
        )
    with col_top3:
        som_grid_dim = st.selectbox(
            "Resolución Kohonen SOM:",
            options=[5, 6, 7],
            format_func=lambda d: f"Grilla {d} × {d}",
            index=1,
            disabled=(hotspot_engine_mode != "som_legacy"),
        )

    eff_topo_features = tuple(knn_feature_cols if filtered_pool else DEFAULT_KNN_FEATURES)
    pool_sig = tuple(
        (
            r.id,
            r.name,
            r.generation,
            r.canonical_sequence,
            r.functional.passes_exclusion_filters,
            round(r.functional.desirability_score, 3),
        )
        for r in filtered_pool
    )
    active_tmode = st.session_state["filter_config"].targeting_mode
    topo_cache_key = (
        st.session_state["vault_version"],
        pool_sig,
        hotspot_engine_mode,
        use_plm_in_kde,
        manifold_method,
        som_grid_dim,
        active_tmode,
        eff_topo_features,
    )
    run_topo_clicked = st.button(
        "🗺️ Recalcular Topología Manualmente (UMAP + KDE/Hull / SOM)",
        key="btn_run_mod3_topo",
    )
    topo_cache = st.session_state["mod3_topology_cache"]
    if run_topo_clicked or topo_cache.get("key") != topo_cache_key:
        with st.spinner("Sincronizando topología 2D (UMAP / KDE Convex Hull / SOM) con el Pool Activo..."):
            proj_df, used_method_label = compute_2d_manifold_projection(
                db_df=df_vault_all,
                pool_records=filtered_pool,
                feature_cols=list(eff_topo_features),
                method=manifold_method,
            )
            kde_res = compute_kde_embedding_hotspots(
                db_df=df_vault_all,
                pool_records=filtered_pool,
                method="umap" if manifold_method == "umap" else "pca",
                feature_cols=list(eff_topo_features),
                use_plm_embeddings=bool(use_plm_in_kde and hotspot_engine_mode == "kde_hull"),
                engine=_get_cached_plm_engine() if (use_plm_in_kde and hotspot_engine_mode == "kde_hull") else None,
                targeting_mode=active_tmode,
            )
            som_res = compute_som_grid_analysis(
                db_df=df_vault_all,
                pool_records=filtered_pool,
                feature_cols=list(eff_topo_features),
                grid_size=(som_grid_dim, som_grid_dim),
                targeting_mode=active_tmode,
            )
            st.session_state["mod3_topology_cache"] = {
                "key": topo_cache_key,
                "proj_df": proj_df,
                "used_method_label": used_method_label,
                "kde_res": kde_res,
                "som_res": som_res,
            }

    proj_df = st.session_state["mod3_topology_cache"]["proj_df"]
    used_method_label = st.session_state["mod3_topology_cache"]["used_method_label"]
    kde_res = st.session_state["mod3_topology_cache"].get("kde_res", {})
    som_res = st.session_state["mod3_topology_cache"]["som_res"]

    col_map_left, col_map_right = st.columns(2)
    visible_pool_ids_m3 = [r.id for r in filtered_pool]
    with col_map_left:
        fig_manifold = plot_chemical_space_manifold_2d(
            proj_df=proj_df,
            method_label=used_method_label,
            color_by=color_by_manifold,
            selected_ids=selected_ids,
        )
        ev_m3_man = st.plotly_chart(
            fig_manifold,
            width="stretch",
            key="plt_m3_manifold",
            on_select="rerun",
            selection_mode=("points", "box", "lasso"),
        )
        sync_pool_plotly_customdata_selection(ev_m3_man, visible_pool_ids_m3, "plt_m3_manifold")
    with col_map_right:
        if hotspot_engine_mode == "kde_hull" and kde_res:
            kde_surface_mode = st.radio(
                "Superficie KDE acotada al Convex Hull (AD):",
                options=["potential", "density"],
                format_func=lambda m: (
                    "Potencial Bioactivo (Evidencia Experimental + Hueco)"
                    if m == "potential"
                    else "Densidad Continua de Secuencias DB (KDE)"
                ),
                horizontal=True,
                key="mod3_kde_surface_mode",
            )
            fig_kde = plot_kde_chemical_space_hotspots(
                kde_res, surface_mode=kde_surface_mode, selected_ids=selected_ids
            )
            ev_m3_kde = st.plotly_chart(
                fig_kde,
                width="stretch",
                key="plt_m3_kde",
                on_select="rerun",
                selection_mode=("points", "box", "lasso"),
            )
            sync_pool_plotly_customdata_selection(ev_m3_kde, visible_pool_ids_m3, "plt_m3_kde")
        else:
            som_metric_mode = st.radio(
                "Variable en celdas del Mapa de Kohonen (SOM):",
                options=["potential", "occupancy"],
                format_func=lambda m: (
                    "Potencial Bioactivo Anfipático Dual"
                    if m == "potential"
                    else "Densidad / Ocupación de Secuencias en DB"
                ),
                horizontal=True,
            )
            fig_som = plot_som_kohonen_map(som_res, metric_mode=som_metric_mode, selected_ids=selected_ids)
            st.plotly_chart(fig_som, width="stretch")

    # 4. Detección de Espacios Químicos Vacíos / Subexplorados (Hotspots para Panel 4)
    st.markdown(
        "#### 🎯 Zonas Vecinas Subexploradas con Alto Potencial Anfipático (`UnexploredHotspot` → Semilla de Destino para Panel 4)"
    )
    hotspots_list = (
        kde_res.get("hotspots", [])
        if (hotspot_engine_mode == "kde_hull" and kde_res)
        else som_res.get("hotspots", [])
    )
    if hotspots_list:
        hs_rows = []
        for h in hotspots_list:
            row_d = {
                "Hotspot ID": h.hotspot_id,
                "Coord / Nodo": f"({h.proj_x:.2f}, {h.proj_y:.2f})" if hotspot_engine_mode == "kde_hull" else f"({h.som_node[0]}, {h.som_node[1]})",
                "Ocupación DB": h.occupancy_count,
                "Score Potencial": h.potential_score,
                "Carga Objetivo": h.target_descriptors.get("net_charge_ph7_4", 0.0),
                "μH Objetivo": h.target_descriptors.get("mu_h", 0.0),
                "Razón Hidrofóbica Obj.": h.target_descriptors.get("hydrophobic_ratio", 0.0),
                "Índice Alifático Obj.": h.target_descriptors.get("aliphatic_index", 0.0),
                "Índice Boman Obj.": h.target_descriptors.get("boman_index", 0.0),
                "Péptidos Conocidos Vecinos": ", ".join(h.nearest_known_peptides),
            }
            hs_rows.append(row_d)
        with st.container():
            st.dataframe(style_numeric_dataframe(pd.DataFrame(hs_rows)), width="stretch")

        hs_option_labels = [
            f"{h.hotspot_id} — Carga={h.target_descriptors.get('net_charge_ph7_4', 0.0):+.2f}, "
            f"μH={h.target_descriptors.get('mu_h', 0.0):.2f}, HR={h.target_descriptors.get('hydrophobic_ratio', 0.0):.2f} "
            f"(Pot={h.potential_score:.2f})"
            for h in hotspots_list
        ]
        col_hs_sel, col_hs_btn = st.columns([2.0, 1.0])
        with col_hs_sel:
            selected_hs_label = st.selectbox(
                "Selecciona un Hotspot vacío para fijar sus coordenadas como objetivo (X*, Y*) del Infill Mutator (Panel 4):",
                options=hs_option_labels,
            )
        with col_hs_btn:
            if st.button("🎯 Fijar Punto Objetivo (X*, Y*) en Sesión", width="stretch"):
                idx_hs = hs_option_labels.index(selected_hs_label)
                chosen_hs = hotspots_list[idx_hs]
                _set_infill_target_point(chosen_hs.target_descriptors)
                st.success(
                    f"Punto objetivo {chosen_hs.hotspot_id} guardado en st.session_state['infill_target_point']: "
                    f"{chosen_hs.target_descriptors}"
                )
                st.rerun()
    else:
        st.info("No se detectaron zonas subexploradas con suficiente soporte de vecinos reales bajo la configuración actual.")

    st.divider()

    # 4. Alineamiento Global Múltiple (Estilo Clustal Omega) con Visualización RasMol
    st.markdown(
        "#### 4. Alineamiento Global Múltiple (Estilo Clustal Omega) y Visor de Colores RasMol"
    )
    clustalo_path_detected = detect_clustalo_binary()
    st.caption(
        "Alinea globalmente secuencias de las diferentes generaciones del Pool Activo (`Gen_#`) frente a "
        "los hits y referencias de las bases de datos (`DBAASP`, `DRAMP`, `APD3`, `CancerPPD`, `CAMPr4`), "
        "visualizando el alineamiento con la paleta oficial **RasMol (`amino`)**, símbolos de consenso "
        "Clustal (`*`, `:`, `.`) y Matriz de Identidad por Pares (`PIM`). "
        f"CLI `clustalo` local: {'✅ Detectado' if clustalo_path_detected else '⚙️ No instalado (usando motor nativo BLOSUM62 + UPGMA 100% offline)'}."
    )

    avail_pool_gens = sorted(
        {f"Gen_{r.generation}" for r in peptide_pool},
        key=lambda g: int(g.split("_")[1]) if "_" in g else 0,
    )
    col_msa_1, col_msa_2, col_msa_3 = st.columns([1.15, 1.35, 1.1])
    with col_msa_1:
        msa_sel_gens = st.multiselect(
            "Generaciones del Pool a alinear:",
            options=avail_pool_gens,
            default=avail_pool_gens,
            key="mod3_msa_gens_sel",
        )
        msa_include_knn = st.checkbox(
            f"Incluir Top vecinos k-NN identificados ({len(st.session_state.get('mod3_last_knn_hits', []))})",
            value=True,
            key="mod3_msa_inc_knn",
        )
    with col_msa_2:
        db_opt_map: Dict[str, Any] = {}
        if not df_vault_all.empty:
            for _, row_db in df_vault_all.iterrows():
                lbl_db = f"{row_db['name']} [{row_db['source_db']} | {row_db['activity_category']}]"
                if lbl_db not in db_opt_map:
                    db_opt_map[lbl_db] = row_db
        msa_extra_db_labels = st.multiselect(
            "Añadir referencias adicionales de la Bóveda (opcional):",
            options=list(db_opt_map.keys()),
            default=[],
            key="mod3_msa_extra_db_sel",
        )
        msa_knn_limit = st.slider(
            "Máximo de vecinos k-NN a incluir:",
            min_value=1,
            max_value=15,
            value=6,
            key="mod3_msa_knn_limit",
        )
    with col_msa_3:
        msa_backend_choice = st.selectbox(
            "Motor de Alineamiento Global:",
            options=list(MSA_BACKENDS.keys()),
            index=0,
            format_func=lambda k: MSA_BACKENDS[k],
            key="mod3_msa_backend_sel",
        )
        msa_rasmol_mode = st.radio(
            "Estilo visual RasMol:",
            options=["full", "diff"],
            format_func=lambda m: "RasMol Completo" if m == "full" else "RasMol Diferencial (vs. Ref.)",
            horizontal=True,
            key="mod3_msa_rasmol_mode",
        )

    if st.button("🧬 Ejecutar Alineamiento Global (MSA + RasMol)", type="primary", key="btn_run_mod3_msa"):
        msa_inputs: List[MSASequenceInput] = []
        seen_msa_keys: set[Tuple[str, str]] = set()

        # 1. Secuencias del Pool Activo según generaciones elegidas
        sel_gen_set = set(msa_sel_gens)
        for rec in peptide_pool:
            g_lbl = f"Gen_{rec.generation}"
            if g_lbl not in sel_gen_set:
                continue
            k_pair = (rec.name, rec.canonical_sequence)
            if k_pair in seen_msa_keys:
                continue
            seen_msa_keys.add(k_pair)
            msa_inputs.append(
                MSASequenceInput(
                    id=rec.id,
                    name=rec.name,
                    sequence=rec.canonical_sequence,
                    group_label=g_lbl,
                    origin_type="pool",
                    non_natural_positions=dict(rec.chem_info.non_natural_positions or {}),
                )
            )

        # 2. Top-k vecinos k-NN identificados en la sección 2
        if msa_include_knn:
            for hit in (st.session_state.get("mod3_last_knn_hits") or [])[:msa_knn_limit]:
                k_pair = (hit.neighbor_name, hit.sequence)
                if k_pair in seen_msa_keys:
                    continue
                seen_msa_keys.add(k_pair)
                msa_inputs.append(
                    MSASequenceInput(
                        id=hit.db_id,
                        name=hit.neighbor_name,
                        sequence=hit.sequence,
                        group_label=hit.source_db,
                        origin_type="database",
                    )
                )

        # 3. Referencias adicionales manuales de la Bóveda
        for lbl_db in msa_extra_db_labels:
            row_db = db_opt_map[lbl_db]
            k_pair = (str(row_db["name"]), str(row_db["sequence"]))
            if k_pair in seen_msa_keys:
                continue
            seen_msa_keys.add(k_pair)
            msa_inputs.append(
                MSASequenceInput(
                    id=str(row_db["db_id"]),
                    name=str(row_db["name"]),
                    sequence=str(row_db["sequence"]),
                    group_label=str(row_db["source_db"]),
                    origin_type="database",
                )
            )

        if len(msa_inputs) < 2:
            st.warning("Selecciona al menos 2 secuencias (del Pool y/o de las Bases de Datos) para alinear.")
        else:
            if len(msa_inputs) > 45:
                st.info(f"Se acotó la alineación interactiva a las primeras 45 secuencias (de {len(msa_inputs)}).")
                msa_inputs = msa_inputs[:45]
            with st.spinner(f"Alineando {len(msa_inputs)} secuencias globalmente (BLOSUM62 + UPGMA)..."):
                st.session_state["mod3_msa_result"] = run_global_msa(
                    entries=msa_inputs,
                    backend=msa_backend_choice,
                    order_by_guide_tree=True,
                    refine_iterations=1,
                )

    msa_res = st.session_state.get("mod3_msa_result")
    if msa_res is not None and getattr(msa_res, "entries", None):
        c_ms1, c_ms2, c_ms3, c_ms4, c_ms5 = st.columns(5)
        c_ms1.metric("Secuencias Alineadas", str(len(msa_res.entries)))
        c_ms2.metric("Longitud Alineamiento", f"{msa_res.alignment_length} cols")
        c_ms3.metric("Columnas Idénticas (*)", f"{msa_res.n_fully_conserved_cols} ({msa_res.n_strongly_similar_cols} ':')")
        c_ms4.metric("Identidad Media (PIM)", f"{msa_res.mean_pairwise_identity_pct:.1f}%")
        c_ms5.metric("Tiempo de Cómputo", f"{msa_res.runtime_ms:.0f} ms")
        st.caption(f"Motor ejecutado: `{msa_res.backend_used}`")

        msa_ref_idx = 0
        if msa_rasmol_mode == "diff" and len(msa_res.entries) >= 2:
            ref_opts = [f"{i + 1}. {e.name} [{e.group_label}]" for i, e in enumerate(msa_res.entries)]
            chosen_ref_lbl = st.selectbox(
                "Secuencia de referencia para modo RasMol Diferencial:",
                options=ref_opts,
                index=0,
                key="mod3_msa_ref_sel",
            )
            msa_ref_idx = ref_opts.index(chosen_ref_lbl)

        rasmol_html = render_rasmol_alignment_html(
            msa_res,
            mode=msa_rasmol_mode,
            reference_idx=msa_ref_idx,
            show_legend=True,
        )
        viewer_height = min(680, max(250, 28 * len(msa_res.entries) + 195))
        components.html(rasmol_html, height=viewer_height, scrolling=True)

        col_msa_dl1, col_msa_dl2, col_msa_dl3, col_msa_dl4 = st.columns(4)
        with col_msa_dl1:
            st.download_button(
                "⬇️ Descargar CLUSTAL (.aln)",
                data=msa_res.clustal_aln_text.encode("utf-8"),
                file_name="cad_peptides_msa.aln",
                mime="text/plain",
                width="stretch",
                key="dl_msa_aln",
            )
        with col_msa_dl2:
            st.download_button(
                "⬇️ Descargar Aligned FASTA (.fasta)",
                data=msa_res.aligned_fasta_text.encode("utf-8"),
                file_name="cad_peptides_msa.fasta",
                mime="text/plain",
                width="stretch",
                key="dl_msa_fasta",
            )
        with col_msa_dl3:
            pim_lbls = [f"{e.name} [{e.group_label}]" for e in msa_res.entries]
            pim_csv_bytes = pd.DataFrame(
                msa_res.identity_matrix, index=pim_lbls, columns=pim_lbls
            ).to_csv().encode("utf-8")
            st.download_button(
                "⬇️ Descargar Matriz PIM (.csv)",
                data=pim_csv_bytes,
                file_name="cad_peptides_pim.csv",
                mime="text/csv",
                width="stretch",
                key="dl_msa_pim",
            )
        with col_msa_dl4:
            st.download_button(
                "⬇️ Descargar Visor RasMol (.html)",
                data=rasmol_html.encode("utf-8"),
                file_name="cad_peptides_rasmol_msa.html",
                mime="text/html",
                width="stretch",
                key="dl_msa_html",
            )

        col_msa_p1, col_msa_p2 = st.columns(2)
        with col_msa_p1:
            st.plotly_chart(plot_msa_identity_matrix(msa_res), width="stretch", key="plt_m3_pim")
        with col_msa_p2:
            st.plotly_chart(plot_msa_conservation_profile(msa_res), width="stretch", key="plt_m3_cons")
    else:
        st.info(
            "Selecciona las generaciones del Pool y/o los vecinos de bases de datos arriba y pulsa "
            "**🧬 Ejecutar Alineamiento Global (MSA + RasMol)** para visualizar el alineamiento."
        )


# ============================================================================
# PESTAÑA 5 — PANEL 4: REDISEÑO, CRUCE MULTIDIMENSIONAL, MUTADOR E INFILL NSGA-II
# ============================================================================

with tab_panel4:
    if not filtered_pool:
        st.warning("El Peptide Pool activo está vacío. Carga secuencias en el Panel 0 o restaura los controles.")
    else:
        st.subheader(
            "Panel 4: Cruce Multidimensional (M1 + M2 + M3), Mutador Anfipático por Intencionalidad, "
            "Infill Mutator (NSGA-II) y Reinyección Cíclica (Gen_N+1)"
        )

        # 1. Vista Unificada de Cruce Multidimensional (M1 + M2 + M3)
        st.markdown(
            "#### 1. Vista Unificada de Cruce Multidimensional (`Módulo 1` + `Módulo 2` + `Módulo 3`)"
        )
        df_cross_m123 = build_cross_module_summary_df(
            pool_records=filtered_pool,
            db_df=_load_vault_df_cached(st.session_state["vault_version"]),
        )
        with st.container():
            render_selectable_dataframe(
                df_full=df_cross_m123,
                display_cols=[c for c in df_cross_m123.columns if c != "id"],
                widget_key="tbl_p4_cross",
                id_col="id",
            )

        st.divider()

        # 2. Selección de Semilla y Reglas Obligatorias de Restricción Mutacional
        st.markdown(
            "#### 2. Selección de Secuencia Semilla, Conservación Manual Posicional (Sin Bloqueos por Defecto) y Límite de Mutaciones (`<= 5`)"
        )
        col_p4_seed1, col_p4_seed2, col_p4_seed3 = st.columns([1.3, 1.0, 1.7])
        p4_pool_by_id = {r.id: r for r in filtered_pool}
        p4_pool_ids = list(p4_pool_by_id.keys())

        with col_p4_seed1:
            p4_seed_id = st.selectbox(
                "Secuencia semilla a optimizar:",
                options=p4_pool_ids,
                index=min(1, len(p4_pool_ids) - 1),
                format_func=lambda rid: (
                    f"{p4_pool_by_id[rid].name} (Gen_{p4_pool_by_id[rid].generation} | "
                    f"{p4_pool_by_id[rid].descriptors.length} aa | "
                    f"Carga={p4_pool_by_id[rid].descriptors.net_charge_ph7_4:+.2f} | "
                    f"μH={p4_pool_by_id[rid].helical.mu_h:.2f})"
                ),
                key="p4_seed_selector_id",
            )
            p4_seed_rec = p4_pool_by_id[p4_seed_id]
            st.info(
                f"🧭 **Decision Advisor ({TARGETING_PROFILES.get(st.session_state['filter_config'].targeting_mode, {}).get('label', '')}):** "
                + suggest_next_best_action(p4_seed_rec, st.session_state["filter_config"])
            )

            p4_max_mutations = st.slider(
                "Máximo de mutaciones simultáneas por ronda (Regla obligatoria <= 5):",
                min_value=1,
                max_value=5,
                value=5,
                step=1,
                key="p4_max_mut_slider",
            )

        with col_p4_seed2:
            p4_polar_half_angle = st.slider(
                "Ángulo máximo del hemisferio polar (Δφ_polar <= θ):",
                min_value=45,
                max_value=90,
                value=70,
                step=5,
                key="p4_polar_angle_slider",
            )
            st.metric(
                "Posiciones Bloqueadas Manualmente",
                f"{len(p4_seed_rec.locked_positions)} / {p4_seed_rec.descriptors.length}",
                help="Por regla de diseño, ninguna posición se bloquea por defecto.",
            )

        with col_p4_seed3:
            p4_pos_options = [
                f"{pt.index}:{pt.token} ({'Polar' if pt.delta_phi_polar_deg <= p4_polar_half_angle else ('Apolar' if pt.delta_phi_apolar_deg <= p4_polar_half_angle else 'Lateral')})"
                for pt in p4_seed_rec.helical.wheel_points
            ]
            p4_default_locked = [
                opt
                for opt, pt in zip(p4_pos_options, p4_seed_rec.helical.wheel_points)
                if pt.index in p4_seed_rec.locked_positions
            ]
            p4_selected_locks = st.multiselect(
                "🔒 Selecciona manualmente las posiciones o motivos que deseas bloquear/conservar (Vacío por defecto):",
                options=p4_pos_options,
                default=p4_default_locked,
                key=f"p4_lock_multiselect_{p4_seed_rec.id}",
            )
            p4_locked_indices = sorted([int(lbl.split(":")[0]) for lbl in p4_selected_locks])
            if p4_locked_indices != sorted(p4_seed_rec.locked_positions):
                p4_seed_rec.locked_positions = p4_locked_indices
                enrich_peptide_record(
                    p4_seed_rec,
                    monomer_dict=monomer_dict,
                    filter_cfg=st.session_state["filter_config"],
                )
                pending_locks = set(st.session_state.get("_pending_lock_sync_ids", []))
                pending_locks.add(p4_seed_rec.id)
                st.session_state["_pending_lock_sync_ids"] = pending_locks
                invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                st.rerun()

        with st.expander(
            f"🧭 Ver Guía Posicional de Fase Helicoidal (δ_i, Δφ_polar), Motivos MERCI y Conservación Zero-Shot ESM-2 para {p4_seed_rec.name}",
            expanded=False,
        ):
            use_esm2_guide = st.checkbox(
                "🧠 Calcular conservación y top mutaciones Zero-Shot con ESM-2 (MLM)",
                value=False,
                key=f"chk_esm2_guide_{p4_seed_rec.id}",
            )
            df_pos_guide = compute_positional_conservation_guide(
                p4_seed_rec,
                polar_angle_limit_deg=float(p4_polar_half_angle),
                use_esm2=use_esm2_guide,
                plm_engine=_get_cached_plm_engine() if use_esm2_guide else None,
            )
            st.dataframe(style_numeric_dataframe(df_pos_guide), width="stretch")

        st.divider()

        # 3. Subpaneles de los Dos Motores de Rediseño (Motor A y Motor B)
        subtab_motor_a, subtab_motor_b = st.tabs(
            [
                "⚡ Motor A: Mutador Guiado por Intencionalidad Fisicoquímica (Cara Polar K/R y Anfipaticidad μH)",
                "🎯 Motor B: Explorador de Espacios Vacíos (Infill Mutator Evolutivo con pymoo NSGA-II)",
            ]
        )

        # --------------------------------------------------------------------
        # SUBPESTAÑA MOTOR A: MUTADOR GUIADO POR INTENCIONALIDAD FISICOQUÍMICA
        # --------------------------------------------------------------------
        with subtab_motor_a:
            st.markdown(
                "##### ⚡ Motor A — Mutación Dirigida por Ángulo de Fase Helicoidal Preservando la Anfipaticidad (`μH`)"
            )
            col_ma1, col_ma2, col_ma3 = st.columns([1.8, 0.9, 0.8])
            with col_ma1:
                ma_intention_key = st.selectbox(
                    "Intencionalidad fisicoquímica:",
                    options=list(INTENTION_MODES.keys()),
                    format_func=lambda k: INTENTION_MODES[k],
                    index=0,
                )
            with col_ma2:
                ma_cat_pref = st.selectbox(
                    "Preferencia de residuo catiónico en cara polar:",
                    options=["KR", "K", "R"],
                    format_func=lambda c: {
                        "KR": "Lisina y Arginina (K / R)",
                        "K": "Solo Lisina (K)",
                        "R": "Solo Arginina (R — Guanidinio)",
                    }[c],
                    index=0,
                )
            with col_ma3:
                ma_top_n = st.slider(
                    "Máx. candidatos a mostrar:",
                    min_value=5,
                    max_value=25,
                    value=12,
                )

            ma_sig = (
                p4_seed_rec.id,
                p4_seed_rec.name,
                ma_intention_key,
                int(p4_max_mutations),
                tuple(sorted(p4_locked_indices)),
                int(p4_polar_half_angle),
                ma_cat_pref,
                int(ma_top_n),
                st.session_state["filter_config"].targeting_mode,
            )
            if st.button("⚡ Ejecutar Motor A (Mutador Fisicoquímico / Diastereomérico)", type="primary", key="btn_run_motor_a"):
                st.session_state["p4_motor_a_results"] = {
                    "sig": ma_sig,
                    "seed_id": p4_seed_rec.id,
                    "seed_name": p4_seed_rec.name,
                    "candidates": run_physicochemical_intention_mutator(
                        seed_record=p4_seed_rec,
                        intention_mode=ma_intention_key,
                        max_mutations=p4_max_mutations,
                        locked_positions=p4_locked_indices,
                        polar_angle_limit_deg=float(p4_polar_half_angle),
                        cationic_preference=ma_cat_pref,
                        max_candidates=ma_top_n,
                        monomer_dict=monomer_dict,
                        filter_cfg=st.session_state["filter_config"],
                        plm_engine=_get_cached_plm_engine() if ma_intention_key == "esm2_evolutionary_guided" else None,
                    ),
                }

            ma_state = st.session_state.get("p4_motor_a_results")
            ma_matches = bool(ma_state and ma_state.get("sig") == ma_sig)
            ma_candidates = ma_state["candidates"] if ma_matches else []

            if not ma_matches:
                st.info("Configura la intencionalidad y haz clic en **⚡ Ejecutar Motor A** para generar variantes.")
            elif not ma_candidates:
                st.info(
                    "No se encontraron sustituciones válidas con las restricciones actuales. "
                    "Prueba liberar posiciones bloqueadas o ampliar el ángulo del hemisferio polar."
                )
            else:
                df_ma = candidates_to_dataframe(ma_candidates)
                with st.container():
                    st.dataframe(style_numeric_dataframe(df_ma), width="stretch")

                # Comparación visual Rueda Helicoidal Semilla vs Mutante Motor A + Matriz de Alineamiento
                col_ma_vis1, col_ma_vis2 = st.columns([1.05, 1.05])
                with col_ma_vis1:
                    ma_inspect_label = st.selectbox(
                        "Inspeccionar mutante en Rueda Helicoidal (Cara Apolar/Hidrófobos en GRIS):",
                        options=[
                            f"{c.record.name} ({', '.join(c.mutations)} | ΔCarga={c.delta_charge:+.2f}, ΔμH={c.delta_mu_h:+.3f})"
                            for c in ma_candidates
                        ],
                        key="ma_wheel_inspect",
                    )
                    ma_idx = [
                        f"{c.record.name} ({', '.join(c.mutations)} | ΔCarga={c.delta_charge:+.2f}, ΔμH={c.delta_mu_h:+.3f})"
                        for c in ma_candidates
                    ].index(ma_inspect_label)
                    ma_chosen_cand = ma_candidates[ma_idx]
                    fig_ma_wheel = plot_helical_wheel(
                        ma_chosen_cand.record,
                        polar_arc_half_width_deg=float(p4_polar_half_angle),
                    )
                    st.plotly_chart(fig_ma_wheel, width="stretch")
                with col_ma_vis2:
                    fig_ma_align = plot_mutation_alignment_matrix(
                        p4_seed_rec, ma_candidates, max_rows=10
                    )
                    st.plotly_chart(fig_ma_align, width="stretch")

                # Cierre del Bucle Cíclico (Motor A -> Módulo 1 Gen_N+1)
                st.markdown("##### 🔄 Cierre del Bucle Cíclico — Reinyectar Mutantes del Motor A al Módulo 1")
                ma_reinject_options = [
                    f"{c.record.name} [{', '.join(c.mutations)}] — Gen_{c.record.generation} | "
                    f"Carga={c.record.descriptors.net_charge_ph7_4:+.2f}, μH={c.record.helical.mu_h:.2f}, "
                    f"HC50={c.record.functional.hc50_um:.1f} µM ({'VIABLE' if c.record.functional.passes_exclusion_filters else 'EXCLUIDO'})"
                    for c in ma_candidates
                ]
                ma_selected_to_reinject = st.multiselect(
                    "Selecciona los mutantes del Motor A que deseas enviar al Módulo 1 (Nueva Generación):",
                    options=ma_reinject_options,
                    default=ma_reinject_options[: min(3, len(ma_reinject_options))],
                    key="ma_reinject_multiselect",
                )
                if st.button(
                    "🚀 Enviar Mutantes Seleccionados (Motor A) al Módulo 1 (Nueva Generación)",
                    type="primary",
                    width="stretch",
                    key="btn_reinject_motor_a",
                ):
                    chosen_objs_a = [
                        ma_candidates[ma_reinject_options.index(lbl)]
                        for lbl in ma_selected_to_reinject
                    ]
                    n_added_a = reinject_mutants_into_pool(
                        st.session_state["peptide_pool"], chosen_objs_a
                    )
                    ensure_generation_active(p4_seed_rec.generation + 1)
                    invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                    st.success(
                        f"¡Bucle completado! Se reinyectaron {n_added_a} mutantes (Gen_{p4_seed_rec.generation + 1}) "
                        "en st.session_state['peptide_pool']. Ya están disponibles en los Módulos 1, 2 y 3."
                    )
                    st.rerun()

        # --------------------------------------------------------------------
        # SUBPESTAÑA MOTOR B: OPTIMIZADOR EVOLUTIVO DISCRETO (SMS-EMOA / NSGA-II / NSGA-III)
        # --------------------------------------------------------------------
        with subtab_motor_b:
            st.markdown(
                "##### 🎯 Motor B — Explorador Evolutivo Multiobjetivo Discreto (`SMS-EMOA` / `NSGA-II` / `NSGA-III` + `ESM-2 LLR` + `MAP-Elites`)"
            )
            st.caption(
                f"Estado del Optimizador: {'✅ pymoo 0.6 Vectorizado por Lotes Activo (SMS-EMOA / NSGA-II / NSGA-III + Hipervolumen)' if HAS_PYMOO else '⚙️ Motor NSGA-II Nativo Vectorizado Integrado (Fast Non-Dominated Sorting + Crowding)'}"
            )

            # Detectar si el usuario fijó un Hotspot desde el Módulo 3 o Panel 5 (Optuna BO)
            saved_hotspot: Optional[Dict[str, float]] = st.session_state.get("infill_target_point")
            if saved_hotspot:
                c_hs_info, c_hs_clr = st.columns([4.0, 1.0])
                with c_hs_info:
                    st.info(
                        f"📌 **Punto Objetivo importado (Módulo 3 / Optuna BO):** `{saved_hotspot}`. "
                        "Las coordenadas `(X*, Y*)` se sincronizan al seleccionar cualquiera de sus descriptores."
                    )
                with c_hs_clr:
                    if st.button("✖ Limpiar Diana", width="stretch", key="btn_mb_clear_target"):
                        _set_infill_target_point(None)
                        st.rerun()

            col_mb_m1, col_mb_m2, col_mb_m3 = st.columns([1.15, 1.35, 1.15])
            with col_mb_m1:
                mb_algorithm = st.selectbox(
                    "Algoritmo Evolutivo:",
                    options=list(MOTOR_B_ALGORITHMS.keys()),
                    index=0,  # SMS-EMOA por defecto (Hipervolumen exacto)
                    format_func=lambda k: MOTOR_B_ALGORITHMS[k],
                    key="mb_algo_sel",
                    help="SMS-EMOA maximiza contribución exacta al Hipervolumen; NSGA-III usa direcciones Das-Dennis (ideal en 4 objetivos); NSGA-II usa Crowding Distance.",
                )
            with col_mb_m2:
                mb_obj_mode = st.selectbox(
                    "Formulación Multiobjetivo:",
                    options=list(OBJECTIVE_MODES.keys()),
                    index=0,
                    format_func=lambda k: OBJECTIVE_MODES[k],
                    key="mb_obj_mode_sel",
                    help="Infill 3-Obj optimiza cercanía a (X*, Y*) + Hamming + Deseabilidad; Infill 4-Obj desacopla Potencia vs. Seguridad; Frente Libre explora Potencia vs. Seguridad sin diana XY.",
                )
            with col_mb_m3:
                mb_chem_alpha = st.selectbox(
                    "Alfabeto Químico (SPPS):",
                    options=list(CHEMICAL_ALPHABET_MODES.keys()),
                    index=0,  # Canónico por defecto (opt-in para D-aa / NNAAs)
                    format_func=lambda k: CHEMICAL_ALPHABET_MODES[k],
                    key="mb_chem_alpha_sel",
                    help="Por defecto usa 20 L-aa canónicos. Activa D-aa o Peptidomiméticos SPPS para co-evolucionar [dK, dL, Orn, Aib, Nle] dentro del límite de 5 mutaciones.",
                )

            plottable_p4 = list(PLOTTABLE_DESCRIPTOR_LABELS.keys())
            idx_p4_x = (
                plottable_p4.index("net_charge_ph7_4")
                if "net_charge_ph7_4" in plottable_p4
                else 0
            )
            idx_p4_y = plottable_p4.index("mu_h") if "mu_h" in plottable_p4 else 1

            col_mb_ax1, col_mb_ax2, col_mb_cfg1, col_mb_cfg2 = st.columns(4)
            with col_mb_ax1:
                mb_x_col = st.selectbox(
                    "Descriptor Eje X:",
                    options=plottable_p4,
                    index=idx_p4_x,
                    format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
                    key="mb_x_col_sel",
                )
            with col_mb_ax2:
                mb_y_col = st.selectbox(
                    "Descriptor Eje Y:",
                    options=plottable_p4,
                    index=idx_p4_y,
                    format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
                    key="mb_y_col_sel",
                )
            with col_mb_cfg1:
                mb_pop_size = st.slider(
                    "Tamaño población:",
                    min_value=16,
                    max_value=64,
                    value=32,
                    step=8,
                )
            with col_mb_cfg2:
                mb_n_gens = st.slider(
                    "Generaciones máx.:",
                    min_value=4,
                    max_value=25,
                    value=12,
                    step=2,
                )

            seed_flat_mb = p4_seed_rec.to_flat_dict()
            curr_seed_x = float(seed_flat_mb.get(mb_x_col, 0.0))
            curr_seed_y = float(seed_flat_mb.get(mb_y_col, 0.0))

            # Definir valor objetivo por defecto inteligente (o desde Hotspot M3/BO si existe)
            if saved_hotspot and mb_x_col in saved_hotspot:
                default_target_x = float(saved_hotspot[mb_x_col])
            elif mb_x_col == "net_charge_ph7_4":
                default_target_x = round(curr_seed_x + 2.0, 2)
            else:
                default_target_x = round(curr_seed_x * 1.08 + 0.05, 2)

            if saved_hotspot and mb_y_col in saved_hotspot:
                default_target_y = float(saved_hotspot[mb_y_col])
            elif mb_y_col == "mu_h":
                default_target_y = round(min(0.92, curr_seed_y + 0.06), 2)
            else:
                default_target_y = round(curr_seed_y * 1.05 + 0.05, 2)

            is_free_mode = mb_obj_mode == "pareto_free_3obj"
            t_ver = int(st.session_state.get("infill_target_version", 0))
            if not is_free_mode:
                col_mb_t1, col_mb_t2, col_mb_t3, col_mb_t4 = st.columns(4)
                with col_mb_t1:
                    mb_target_x = st.number_input(
                        f"Coordenada Objetivo X* ({mb_x_col}) [Semilla={curr_seed_x:.2f}]:",
                        value=float(default_target_x),
                        step=0.1,
                        format="%.2f",
                        key=f"mb_tx_{p4_seed_rec.id}_{mb_x_col}_{t_ver}",
                    )
                with col_mb_t2:
                    mb_target_y = st.number_input(
                        f"Coordenada Objetivo Y* ({mb_y_col}) [Semilla={curr_seed_y:.2f}]:",
                        value=float(default_target_y),
                        step=0.05,
                        format="%.2f",
                        key=f"mb_ty_{p4_seed_rec.id}_{mb_y_col}_{t_ver}",
                    )
                with col_mb_t3:
                    mb_tol_x = st.number_input(
                        f"Tolerancia ±ε_x ({mb_x_col}):",
                        min_value=0.01,
                        value=float(max(0.10, round(abs(mb_target_x - curr_seed_x) * 0.35, 2))),
                        step=0.05,
                        format="%.2f",
                        key=f"mb_tolx_{p4_seed_rec.id}_{mb_x_col}_{t_ver}",
                    )
                with col_mb_t4:
                    mb_tol_y = st.number_input(
                        f"Tolerancia ±ε_y ({mb_y_col}):",
                        min_value=0.01,
                        value=float(max(0.03, round(abs(mb_target_y - curr_seed_y) * 0.35, 2))),
                        step=0.02,
                        format="%.2f",
                        key=f"mb_toly_{p4_seed_rec.id}_{mb_y_col}_{t_ver}",
                    )
            else:
                mb_target_x = float(default_target_x)
                mb_target_y = float(default_target_y)
                mb_tol_x = 0.5
                mb_tol_y = 0.1
                st.caption(
                    "🧭 **Modo Frente Libre 3-Obj activo:** maximiza simultáneamente Potencia Terapéutica y Seguridad/Estabilidad con mínima Distancia de Hamming (`1..5`), sin restringir a una diana `(X*, Y*)`."
                )

            col_mb_opt1, col_mb_opt2, col_mb_opt3 = st.columns([1.25, 1.35, 1.0])
            with col_mb_opt1:
                mb_use_esm2_llr = st.checkbox(
                    "🧠 Mutación ESM-2 LLR + Cruce por Caras Helicoidales",
                    value=True,
                    key="mb_use_esm2_llr",
                    help="Guía las sustituciones con la matriz completa LLR de ESM-2 (cacheada en GPU/DuckDB) y recombina bloques de cara polar y apolar.",
                )
            with col_mb_opt2:
                mb_ad_guarded = st.checkbox(
                    "🛡️ Modo Conservador AD-Guarded (Conformal 90% en lote GPU)",
                    value=False,
                    key="chk_mb_ad_guarded",
                    help="Evalúa cada generación completa en un solo lote GPU con ESM-2 + ECFP6 + Conformal 90%, optimizando cotas LCB/UCB y penalizando Out-of-Domain.",
                )
            with col_mb_opt3:
                mb_early_stop = st.checkbox(
                    "⚡ Parada temprana por meseta HV",
                    value=True,
                    key="mb_early_stop_chk",
                    help="Detiene la evolución automáticamente si el Hipervolumen no mejora en 4 generaciones consecutivas.",
                )

            mb_max_nc_edits = 2
            if mb_chem_alpha != "canonical":
                mb_max_nc_edits = st.slider(
                    "Máximo de ediciones no canónicas (D-aa / NNAAs) dentro del límite total de mutaciones:",
                    min_value=1,
                    max_value=min(3, int(p4_max_mutations)),
                    value=min(2, int(p4_max_mutations)),
                    key="mb_max_nc_edits",
                )

            mb_expected_sig = (
                p4_seed_rec.id,
                p4_seed_rec.name,
                mb_algorithm,
                mb_obj_mode,
                mb_chem_alpha,
                int(mb_max_nc_edits),
                bool(mb_use_esm2_llr),
                mb_x_col,
                mb_y_col,
                round(float(mb_target_x), 3),
                round(float(mb_target_y), 3),
                int(p4_max_mutations),
                tuple(sorted(p4_locked_indices)),
                bool(mb_ad_guarded),
                st.session_state["filter_config"].targeting_mode,
            )

            if st.button(
                f"🎯 Ejecutar Optimizador Evolutivo ({mb_algorithm.upper()} Discreto)",
                type="primary",
                key="btn_run_motor_b",
            ):
                mb_suite = None
                mb_eng = None
                if mb_use_esm2_llr or mb_ad_guarded:
                    mb_eng = _get_cached_plm_engine()
                if mb_ad_guarded:
                    mb_suite = st.session_state.get("conformal_plm_suite") or get_or_train_conformal_suite(
                        vault=vault_db, engine=mb_eng
                    )
                    st.session_state["conformal_plm_suite"] = mb_suite
                with st.spinner(f"Ejecutando {mb_algorithm.upper()} vectorizado por lotes..."):
                    mb_out = run_infill_mutator_nsga2(
                        seed_record=p4_seed_rec,
                        x_col=mb_x_col,
                        y_col=mb_y_col,
                        target_x=float(mb_target_x),
                        target_y=float(mb_target_y),
                        tol_x=float(mb_tol_x),
                        tol_y=float(mb_tol_y),
                        max_mutations=p4_max_mutations,
                        locked_positions=p4_locked_indices,
                        pop_size=mb_pop_size,
                        n_generations=mb_n_gens,
                        monomer_dict=monomer_dict,
                        filter_cfg=st.session_state["filter_config"],
                        conformal_suite=mb_suite,
                        ad_guarded=mb_ad_guarded,
                        plm_engine=mb_eng,
                        algorithm=mb_algorithm,
                        objective_mode=mb_obj_mode,
                        use_esm2_llr=mb_use_esm2_llr,
                        helical_crossover=mb_use_esm2_llr,
                        chemical_alphabet_mode=mb_chem_alpha,
                        max_non_canonical_edits=mb_max_nc_edits,
                        early_stop_patience=4 if mb_early_stop else 0,
                    )
                st.session_state["p4_motor_b_results"] = {
                    "sig": mb_expected_sig,
                    "seed_id": p4_seed_rec.id,
                    "x_col": mb_x_col,
                    "y_col": mb_y_col,
                    "res": mb_out,
                }

            mb_state = st.session_state.get("p4_motor_b_results")
            infill_res = mb_state["res"] if (mb_state and mb_state.get("sig") == mb_expected_sig) else None
            mb_pareto_cands: List[MutantCandidate] = infill_res.get("pareto_candidates", []) if infill_res else []
            mb_all_cands: List[MutantCandidate] = infill_res.get("all_candidates", []) if infill_res else []
            mb_knee_cands: List[MutantCandidate] = infill_res.get("knee_candidates", []) if infill_res else []

            if infill_res is None:
                st.info(
                    "Configura el algoritmo (`SMS-EMOA` / `NSGA-II` / `NSGA-III`), formulación y coordenadas, "
                    "y haz clic en **🎯 Ejecutar Optimizador Evolutivo**."
                )
            elif not mb_pareto_cands:
                st.warning("No fue posible generar mutantes en el Motor B porque todas las posiciones están bloqueadas.")
            else:
                # KPIs de corrida evolutiva (vanguardia)
                mb_conv = infill_res.get("convergence_history") or []
                mb_me = infill_res.get("map_elites") or {}
                c_k1, c_k2, c_k3, c_k4, c_k5 = st.columns(5)
                c_k1.metric("Hipervolumen (HV)", f"{infill_res.get('final_hypervolume', 0.0):.4f}")
                c_k2.metric("Evaluaciones Únicas", str(infill_res.get("n_unique_evaluated", len(mb_all_cands))))
                c_k3.metric("🏆 Knee Points", str(len(mb_knee_cands)))
                c_k4.metric("Cobertura MAP-Elites", f"{mb_me.get('coverage_pct', 0.0):.1f}%")
                c_k5.metric("Tiempo Total", f"{infill_res.get('runtime_sec', 0.0):.2f} s")
                st.caption(
                    f"Motor ejecutado: `{infill_res.get('backend_used', '')}` | Guía LLR: `{infill_res.get('llr_source', 'Biophysical_Only')}`"
                )

                col_mb_p1, col_mb_p2 = st.columns(2)
                with col_mb_p1:
                    fig_traj = plot_infill_chemical_space_trajectory(
                        seed_record=p4_seed_rec,
                        pool_records=filtered_pool,
                        infill_result=infill_res,
                        selected_ids=selected_ids,
                    )
                    st.plotly_chart(fig_traj, width="stretch")
                with col_mb_p2:
                    fig_pareto = plot_pareto_front_tradeoff(
                        mb_all_cands[:40],
                        objective_mode=str(infill_res.get("objective_mode", "infill_3obj")),
                    )
                    st.plotly_chart(fig_pareto, width="stretch")

                with st.expander("📈 Convergencia de Hipervolumen (HV) y Archivo Calidad-Diversidad MAP-Elites", expanded=True):
                    col_hv, col_me = st.columns(2)
                    with col_hv:
                        if mb_conv:
                            fig_hv = plot_nsga_convergence_history(
                                mb_conv, algorithm_label=str(infill_res.get("algorithm", "sms_emoa")).upper()
                            )
                            st.plotly_chart(fig_hv, width="stretch")
                        else:
                            st.info("Sin historial por generación registrado.")
                    with col_me:
                        if mb_me.get("score_grid"):
                            fig_me = plot_map_elites_grid(mb_me)
                            st.plotly_chart(fig_me, width="stretch")
                        else:
                            st.info("Sin archivo MAP-Elites disponible.")

                st.markdown("##### 🏆 Tabla Clasificada del Frente de Pareto (`Rank 1` y `🏆 Knee Points`)")
                df_mb = candidates_to_dataframe(mb_pareto_cands, x_col=mb_x_col, y_col=mb_y_col)
                with st.container():
                    st.dataframe(style_numeric_dataframe(df_mb), width="stretch")

                # Cierre del Bucle Cíclico (Motor B -> Módulo 1 Gen_N+1)
                st.markdown("##### 🔄 Cierre del Bucle Cíclico — Reinyectar Mutantes del Frente de Pareto / MAP-Elites al Módulo 1")
                mb_reinject_pool = list(mb_pareto_cands)
                seen_inj_raw = {c.record.raw_sequence for c in mb_reinject_pool}
                for elite_c in (mb_me.get("elites") or [])[:6]:
                    if elite_c.record.raw_sequence not in seen_inj_raw:
                        mb_reinject_pool.append(elite_c)
                        seen_inj_raw.add(elite_c.record.raw_sequence)

                mb_reinject_options = [
                    f"{'🏆 ' if c.is_knee_point else ''}{c.record.name} [{', '.join(c.mutations)}] — "
                    f"Pot={c.potency_score:.2f}, Seg={c.safety_score:.2f}, DistXY={c.target_distance_xy:.3f} | "
                    f"HC50={c.record.functional.hc50_um:.1f} µM ({'VIABLE' if c.record.functional.passes_exclusion_filters else 'EXCLUIDO'})"
                    for c in mb_reinject_pool
                ]
                mb_selected_to_reinject = st.multiselect(
                    "Selecciona los mutantes (Knee Points / Pareto / MAP-Elites) para enviar al Módulo 1 (Nueva Generación):",
                    options=mb_reinject_options,
                    default=mb_reinject_options[: min(3, len(mb_reinject_options))],
                    key="mb_reinject_multiselect",
                )
                if st.button(
                    "🚀 Enviar Mutantes Seleccionados (Motor B) al Módulo 1 (Nueva Generación)",
                    type="primary",
                    width="stretch",
                    key="btn_reinject_motor_b",
                ):
                    chosen_objs_b = [
                        mb_reinject_pool[mb_reinject_options.index(lbl)]
                        for lbl in mb_selected_to_reinject
                    ]
                    n_added_b = reinject_mutants_into_pool(
                        st.session_state["peptide_pool"], chosen_objs_b
                    )
                    ensure_generation_active(p4_seed_rec.generation + 1)
                    invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                    st.success(
                        f"¡Bucle completado! Se reinyectaron {n_added_b} mutantes extrapolados (Gen_{p4_seed_rec.generation + 1}) "
                        "en st.session_state['peptide_pool']. Ya están disponibles en los Módulos 1, 2 y 3."
                    )
                    st.rerun()


# ============================================================================
# PESTAÑA 6 — PANEL 5: VALIDACIÓN ESTRUCTURAL 3D TOP-K Y ACTIVE LEARNING (FASE 3)
# ============================================================================

with tab_panel5:
    st.subheader(
        "Panel 5: Validación Estructural 3D Top-K (`ESMFold` / `PEP-FOLD4` PDB / `py3Dmol`) "
        "y Ciclo Wet-Lab *Active Learning* (DBTL)"
    )

    subtab_3d, subtab_al = st.tabs(
        [
            "🧊 1. Validación Estructural 3D Top-K y Momento Hidrofóbico 3D (`3D-HM`)",
            "🧪 2. Active Learning Multiobjetivo, Ingesta Wet-Lab y Optuna NSGA-II",
        ]
    )

    # ---- SUBTAB 1: VALIDACIÓN 3D TOP-K ----
    with subtab_3d:
        if not filtered_pool:
            st.warning("El Peptide Pool activo está vacío. Carga candidatos en Panel 0.")
        else:
            ranked_pool_3d = sorted(
                filtered_pool,
                key=lambda r: (
                    -(r.functional.conservative_desirability or r.functional.desirability_score),
                    -r.functional.hc50_um,
                ),
            )
            rec_by_id_3d = {r.id: r for r in ranked_pool_3d}
            valid_3d_ids = [r.id for r in ranked_pool_3d]
            default_top_ids = valid_3d_ids[: min(3, len(valid_3d_ids))]
            if "p5_selected_3d_ids" not in st.session_state:
                st.session_state["p5_selected_3d_ids"] = default_top_ids
            else:
                pruned_3d = [
                    rid for rid in st.session_state["p5_selected_3d_ids"] if rid in rec_by_id_3d
                ]
                st.session_state["p5_selected_3d_ids"] = pruned_3d if pruned_3d else default_top_ids

            c3d_1, c3d_2, c3d_3 = st.columns([1.6, 1.1, 1.0])
            with c3d_1:
                chosen_3d_ids = st.multiselect(
                    "Candidatos Top-K para validación 3D:",
                    options=valid_3d_ids,
                    format_func=lambda rid: (
                        f"{rec_by_id_3d[rid].name} (Gen_{rec_by_id_3d[rid].generation}, "
                        f"{rec_by_id_3d[rid].descriptors.length} aa, D={rec_by_id_3d[rid].functional.desirability_score:.2f})"
                    ),
                    key="p5_selected_3d_ids",
                )
            with c3d_2:
                backend_opts = (
                    ["esmfold_local", "auto", "idealized", "upload_pdb"]
                    if HAS_LOCAL_ESMFOLD
                    else ["auto", "idealized", "upload_pdb"]
                )
                backend_3d_choice = st.selectbox(
                    "Motor de plegamiento 3D:",
                    options=backend_opts,
                    format_func=lambda b: {
                        "esmfold_local": "ESMFold Local GPU/CPU (facebook/esmfold_v1 — Sin API externa)",
                        "auto": "ESMFold API Remota (api.esmatlas.com + caché)",
                        "idealized": "Hélice Alfa Idealizada 3D (100% Offline)",
                        "upload_pdb": "Importar PDB Externo (PEP-FOLD4 / AlphaFold3)",
                    }[b],
                    index=0,
                    key="p5_backend_3d",
                )
            with c3d_3:
                color_3d_scheme = st.radio(
                    "Coloreado 3D:",
                    options=["hydrophobicity", "plddt"],
                    format_func=lambda c: "Hidrofobicidad (Caras)" if c == "hydrophobicity" else "Confianza pLDDT",
                    horizontal=True,
                    key="p5_color_3d",
                )

            p5_local_allow_api = False
            if backend_3d_choice == "esmfold_local":
                st.caption(
                    "ℹ️ **ESMFold Local (`facebook/esmfold_v1`):** corre en tu GPU CUDA (fp16 en ESM + trunk fp32) "
                    "con caché PDB en disco (`data/cache/structures_3d/`). La primera ejecución descarga ~2.7 GB una única vez."
                )
                p5_local_allow_api = st.checkbox(
                    "Permitir respaldo a API remota ESMFold si falla el motor local",
                    value=False,
                    key="p5_local_allow_api",
                )

            uploaded_pdb_str: Optional[str] = None
            if backend_3d_choice == "upload_pdb":
                if len(chosen_3d_ids) > 1:
                    st.warning(
                        "⚠️ En modo **Importar PDB Externo** se evaluará únicamente el **primer candidato seleccionado** "
                        "para evitar generar respaldos idealizados silenciosos en el resto."
                    )
                up_pdb = st.file_uploader(
                    "Sube un archivo `.pdb` generado en PEP-FOLD4, AlphaFold3 o ColabFold (se asignará al primer candidato seleccionado):",
                    type=["pdb", "ent"],
                    key="p5_pdb_uploader",
                )
                if up_pdb is not None:
                    uploaded_pdb_str = up_pdb.read().decode("utf-8", errors="replace")

            if st.button("🧬 Ejecutar Validación Estructural 3D", type="primary", key="btn_run_p5_3d"):
                if not chosen_3d_ids:
                    st.warning("Selecciona al menos un péptido candidato.")
                elif backend_3d_choice == "upload_pdb" and not uploaded_pdb_str:
                    st.error("Sube primero un archivo `.pdb` válido para el modo Importar PDB.")
                else:
                    target_3d_ids = chosen_3d_ids[:1] if backend_3d_choice == "upload_pdb" else chosen_3d_ids
                    reports_map: Dict[str, Structure3DReport] = dict(st.session_state["p5_structure_3d_reports"])
                    local_fold_eng = _get_cached_local_esmfold_engine() if backend_3d_choice == "esmfold_local" else None
                    eff_allow_net = (backend_3d_choice == "auto") or (
                        backend_3d_choice == "esmfold_local" and bool(p5_local_allow_api)
                    )
                    spinner_msg = (
                        "Plegando en GPU local con `facebook/esmfold_v1` (primera vez puede tardar por descarga de pesos ~2.7 GB)..."
                        if backend_3d_choice == "esmfold_local"
                        else "Ejecutando plegamiento y análisis geométrico 3D (`3D-HM`, `Rg`, hélice 3D)..."
                    )
                    with st.spinner(spinner_msg):
                        for idx_r, rid in enumerate(target_3d_ids):
                            rec_obj = rec_by_id_3d[rid]
                            pdb_override = uploaded_pdb_str if (backend_3d_choice == "upload_pdb" and idx_r == 0) else None
                            rep = predict_structure_3d(
                                record=rec_obj,
                                backend=(
                                    "esmfold_local"
                                    if backend_3d_choice == "esmfold_local"
                                    else ("idealized" if backend_3d_choice == "idealized" else "auto")
                                ),
                                allow_network=eff_allow_net,
                                uploaded_pdb_text=pdb_override,
                                uploaded_source_label="Uploaded_PDB_PEPFOLD4_AF3",
                                local_engine=local_fold_eng,
                            )
                            reports_map[rid] = rep
                            attach_structure_3d_to_record(rec_obj, rep)
                    st.session_state["p5_structure_3d_reports"] = reports_map
                    st.success(f"Análisis 3D completado para {len(target_3d_ids)} candidato(s) y sincronizado al pool.")

            stored_3d: Dict[str, Structure3DReport] = st.session_state.get("p5_structure_3d_reports", {})
            active_reports = [stored_3d[rid] for rid in chosen_3d_ids if rid in stored_3d]
            if active_reports:
                st.markdown("#### Resumen Comparativo de Geometría 3D")
                df_3d_sum = pd.DataFrame([rep.to_summary_dict() for rep in active_reports])
                st.dataframe(style_numeric_dataframe(df_3d_sum), width="stretch")

                inspect_3d_id = st.selectbox(
                    "Inspeccionar estructura 3D interactiva:",
                    options=[rep.peptide_id for rep in active_reports],
                    format_func=lambda rid: f"{stored_3d[rid].peptide_name} [{stored_3d[rid].source_backend}]",
                    key="p5_inspect_3d_id",
                )
                sel_rep = stored_3d[inspect_3d_id]

                if sel_rep.is_fallback:
                    st.warning(
                        f"⚠️ **Modelo Geométrico Idealizado (`{sel_rep.source_backend}`):** "
                        "respaldo determinista offline; no representa plegamiento predictivo ni pLDDT real."
                    )
                else:
                    st.success(f"✅ **Plegamiento 3D Real (`{sel_rep.source_backend}`)**")

                for w_msg in sel_rep.warnings:
                    st.warning(f"⚠️ {w_msg}")

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("3D-HM (Eisenberg 3D)", f"{sel_rep.hydrophobic_moment_3d:.3f}")
                m2.metric("Hélice α 3D (%)", f"{sel_rep.helix_content_3d_pct:.1f}%")
                m3.metric("Radio de Giro Rg", f"{sel_rep.radius_of_gyration_a:.2f} Å")
                m4.metric("Dist. Extremo-Extremo", f"{sel_rep.end_to_end_distance_a:.2f} Å")
                m5.metric("pLDDT Medio", f"{sel_rep.mean_plddt:.1f}" if sel_rep.mean_plddt is not None else "N/A (Idealizado)")

                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    st.markdown("**Visor Molecular Interactivo (`py3Dmol`)**")
                    if HAS_PY3DMOL:
                        html_3d = build_3dmol_viewer_html(sel_rep, color_scheme=color_3d_scheme, width=620, height=460)
                        components.html(html_3d, height=480, scrolling=False)
                    else:
                        st.info("`py3Dmol` no está instalado; usa la vista Plotly 3D interactiva a la derecha.")
                with col_v2:
                    st.markdown("**Traza Cα + Cadenas Laterales + Vector 3D-HM (Plotly Offline)**")
                    fig_3d = plot_structure_3d_plotly(sel_rep, color_by=color_3d_scheme)
                    st.plotly_chart(fig_3d, width="stretch")

                st.download_button(
                    label=f"⬇️ Descargar PDB ({sel_rep.peptide_name}.pdb)",
                    data=sel_rep.pdb_text.encode("utf-8"),
                    file_name=f"{sel_rep.peptide_name}_3d.pdb",
                    mime="chemical/x-pdb",
                    key=f"dl_pdb_{sel_rep.peptide_id}",
                )
            else:
                st.info("Pulsa **🧬 Ejecutar Validación Estructural 3D** para plegar e inspeccionar los candidatos Top-K.")

    # ---- SUBTAB 2: ACTIVE LEARNING & WET-LAB DBTL ----
    with subtab_al:
        st.markdown("#### 1. Priorización de Lote Diverso para Síntesis *Wet-Lab* (Active Learning)")
        if not filtered_pool:
            st.warning("El Peptide Pool activo está vacío.")
        else:
            cal1, cal2, cal3 = st.columns([1.4, 0.8, 1.0])
            with cal1:
                al_strategy = st.selectbox(
                    "Política de adquisición Active Learning:",
                    options=list(AL_STRATEGIES.keys()),
                    format_func=lambda k: AL_STRATEGIES[k]["label"],
                    index=0,
                    key="p5_al_strategy",
                )
            with cal2:
                al_batch_k = st.number_input(
                    "Tamaño del lote (K péptidos):",
                    min_value=1,
                    max_value=max(1, min(20, len(filtered_pool))),
                    value=min(5, len(filtered_pool)),
                    step=1,
                    key="p5_al_batch_k",
                )
            with cal3:
                al_batch_label = st.text_input(
                    "ID de ronda DBTL:",
                    value="DBTL-R1",
                    key="p5_al_batch_label",
                )

            al_pool_sig = (
                tuple(
                    (
                        r.id,
                        r.name,
                        r.canonical_sequence,
                        round(r.functional.desirability_score, 3),
                        r.functional.plm_model_id,
                        round(r.functional.conservative_desirability, 3),
                    )
                    for r in filtered_pool
                ),
                al_strategy,
                int(al_batch_k),
                st.session_state["filter_config"].targeting_mode,
            )
            if st.button("🧪 Priorizar Lote de Síntesis (MaxMin Diverso)", type="primary", key="btn_run_p5_al"):
                cands = rank_candidates_active_learning(
                    records=filtered_pool,
                    batch_size=int(al_batch_k),
                    strategy=al_strategy,
                    targeting_mode=st.session_state["filter_config"].targeting_mode,
                )
                st.session_state["p5_al_candidates"] = cands
                st.session_state["p5_al_sig"] = al_pool_sig

            al_cands = (
                st.session_state.get("p5_al_candidates")
                if st.session_state.get("p5_al_sig") == al_pool_sig
                else None
            )
            if not al_cands and st.session_state.get("p5_al_candidates"):
                st.caption("ℹ️ El pool activo o los parámetros cambiaron. Haz clic en **🧪 Priorizar Lote de Síntesis** para recalcular.")
            if al_cands:
                df_al = pd.DataFrame([c.to_dict() for c in al_cands])
                st.dataframe(style_numeric_dataframe(df_al), width="stretch")
                st.plotly_chart(plot_active_learning_pareto(al_cands), width="stretch")

                sel_ids_al = {c.record_id for c in al_cands if c.selected_for_batch}
                batch_recs = [r for r in filtered_pool if r.id in sel_ids_al]
                col_tpl1, col_tpl2 = st.columns(2)
                with col_tpl1:
                    tpl_long_csv = generate_wetlab_assay_template_csv(
                        batch_recs, batch_id=al_batch_label, template_format="long"
                    )
                    st.download_button(
                        label=f"⬇️ Plantilla Multi-Blanco (MIC Cepas + PBMCs + hRBC) — {al_batch_label}",
                        data=tpl_long_csv.encode("utf-8"),
                        file_name=f"wetlab_multitarget_{al_batch_label}.csv",
                        mime="text/csv",
                        width="stretch",
                        key="dl_wetlab_tpl_long",
                    )
                with col_tpl2:
                    tpl_wide_csv = generate_wetlab_assay_template_csv(
                        batch_recs, batch_id=al_batch_label, template_format="wide"
                    )
                    st.download_button(
                        label=f"⬇️ Plantilla Resumen (1 Fila / Péptido) — {al_batch_label}",
                        data=tpl_wide_csv.encode("utf-8"),
                        file_name=f"wetlab_summary_{al_batch_label}.csv",
                        mime="text/csv",
                        width="stretch",
                        key="dl_wetlab_tpl_wide",
                    )

        st.divider()
        st.markdown("#### 2. Ingesta de Resultados Experimentales *Wet-Lab* (Multi-Cepa MIC, Tumoral, PBMCs y Hemólisis)")
        st.caption(
            "Admite **Formato Largo Multi-Blanco** (`batch_id, name, raw_sequence, assay_type, target_name, value, unit, notes` "
            "con `assay_type` en `MIC`, `IC50_TUMOR`, `CC50_HEALTHY` para **PBMCs/células sanas** y `HC50` para **hRBC**) "
            "o **Formato Resumen** (`mic_um`, `ic50_um`, `cc50_healthy_um`, `hc50_um`). Acepta rangos (`4-8`), `>128` y `ug/mL`."
        )
        col_wl1, col_wl2 = st.columns([1.45, 1.0])
        with col_wl1:
            up_wl_csv = st.file_uploader("Subir CSV de resultados experimentales *wet-lab*:", type=["csv", "tsv"], key="p5_wl_uploader")
            wl_sample = (
                "batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes\n"
                "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,MIC,E. coli ATCC 25922,4.0,uM,Microdilucion MH\n"
                "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,MIC,S. aureus ATCC 29213,8.0,uM,Microdilucion MH\n"
                "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,MIC,P. aeruginosa PAO1,16.0,uM,Microdilucion MH\n"
                "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,IC50_TUMOR,MCF-7,9.5,uM,MTT 24h\n"
                "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,CC50_HEALTHY,PBMCs,>128,uM,Donante sano MTT\n"
                "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,HC50,hRBC,148.0,uM,Eritrocitos 1%"
            )
            wl_text_input = st.text_area(
                "O pega aquí el CSV de ensayos experimentales (multi-blanco o resumen):",
                value=wl_sample,
                height=165,
                key="p5_wl_text",
            )
        with col_wl2:
            wl_default_batch = st.text_input("Etiqueta de lote por defecto:", value="DBTL-R1", key="p5_wl_batch")
            wl_retrain_flag = st.checkbox(
                "Recalibrar Suite PLM + Conformal 90% inmediatamente tras ingestar",
                value=True,
                key="p5_wl_retrain",
            )
            if st.button("📥 Ingestar Ensayos Wet-Lab en Bóveda", type="primary", width="stretch", key="btn_ingest_wl"):
                raw_csv = up_wl_csv.read().decode("utf-8", errors="replace") if up_wl_csv is not None else wl_text_input
                parsed_wl, wl_warns = parse_wetlab_assay_csv(raw_csv, default_batch_id=wl_default_batch)
                for wm in wl_warns[:5]:
                    st.warning(wm)
                if parsed_wl:
                    with st.spinner("Registrando mediciones multi-blanco en DuckDB y consolidando GM-MIC / PBMCs / HC50..."):
                        res_wl = ingest_wetlab_results_to_vault(
                            assay_records=parsed_wl,
                            vault=vault_db,
                            retrain_suite=wl_retrain_flag,
                            engine=_get_cached_plm_engine() if wl_retrain_flag else None,
                        )
                    st.session_state["vault_version"] += 1
                    if res_wl["suite_retrained"]:
                        suite_wl = get_or_train_conformal_suite(
                            vault=vault_db,
                            engine=_get_cached_plm_engine(),
                            force_retrain=False,
                        )
                        st.session_state["conformal_plm_suite"] = suite_wl
                        evaluate_pool_with_plm_conformal(
                            st.session_state["peptide_pool"],
                            conformal_suite=suite_wl,
                            filter_cfg=st.session_state["filter_config"],
                            engine=_get_cached_plm_engine(),
                        )
                    n_pool_wl = apply_wetlab_evidence_to_pool(st.session_state["peptide_pool"], parsed_wl)
                    st.success(
                        f"Registradas {res_wl['logged_count']} mediciones individuales "
                        f"→ consolidadas en {res_wl['consolidated_peptides']} péptido(s) "
                        f"(Bóveda: +{res_wl['vault_inserted']} nuevos, {res_wl['vault_updated']} actualizados; "
                        f"Pool activo actualizado: {n_pool_wl}"
                        + (" | Suite PLM+Conformal recalibrada ✅)." if res_wl["suite_retrained"] else ").")
                    )
                    invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                    st.rerun()
                else:
                    st.error("No se pudieron parsear filas válidas del CSV.")

        with st.expander("📋 Historial Auditable y Resumen Consolidado Wet-Lab (`data/wetlab_assays.duckdb`)", expanded=False):
            if DEFAULT_WETLAB_DB_PATH.exists():
                try:
                    wl_log_df = WetLabAssayLog().load_dataframe()
                    if not wl_log_df.empty:
                        st.markdown("**Resumen Consolidado por Péptido (GM-MIC, Tumoral, CC50 PBMCs, HC50 y SI Experimental):**")
                        df_wl_sum = summarize_wetlab_by_peptide(wl_log_df)
                        st.dataframe(style_numeric_dataframe(df_wl_sum), width="stretch")
                        st.markdown("**Mediciones Individuales Registradas (1 fila = 1 ensayo péptido × blanco):**")
                        st.dataframe(wl_log_df, width="stretch")
                    else:
                        st.caption("Aún no se han registrado lotes experimentales wet-lab.")
                except Exception as exc:
                    st.caption(f"No se pudo leer el historial wet-lab: {exc}")
            else:
                st.caption("Aún no se han registrado lotes experimentales wet-lab (la bitácora se creará al ingestar el primer CSV).")

        st.divider()
        st.markdown(
            f"#### 3. Optimización Bayesiana Multiobjetivo de Blancos (`Optuna NSGA-II`: {'✅ Activo' if HAS_OPTUNA else '⚙️ Respaldo'})"
        )
        col_bo1, col_bo2 = st.columns([1.0, 1.4])
        with col_bo1:
            bo_trials = st.slider("Número de evaluaciones Optuna NSGA-II:", 30, 150, 60, 10, key="p5_bo_trials")
        bo_expected_sig = (
            st.session_state["vault_version"],
            st.session_state["filter_config"].targeting_mode,
        )
        with col_bo2:
            if st.button("🎯 Sugerir Blancos Biofísicos Pareto (Siguiente Ronda DBTL)", key="btn_run_p5_bo"):
                df_v_bo = _load_vault_df_cached(st.session_state["vault_version"])
                with st.spinner("Ejecutando Optuna NSGAIISampler sobre evidencia experimental acumulada..."):
                    bo_res = suggest_bayesian_descriptor_targets(
                        vault_df=df_v_bo,
                        targeting_mode=st.session_state["filter_config"].targeting_mode,
                        n_trials=int(bo_trials),
                        n_suggestions=5,
                    )
                st.session_state["p5_bo_result"] = {"sig": bo_expected_sig, "res": bo_res}

        bo_wrap = st.session_state.get("p5_bo_result")
        bo_res_stored = (
            bo_wrap["res"]
            if (isinstance(bo_wrap, dict) and bo_wrap.get("sig") == bo_expected_sig)
            else None
        )
        if bo_res_stored and bo_res_stored.get("suggestions"):
            st.caption(f"Motor: {bo_res_stored['optimizer_backend']}")
            bo_sugs = bo_res_stored["suggestions"]
            bo_rows = [
                {
                    "ID": s.suggestion_id,
                    "Potencia Esp.": s.predicted_potency,
                    "HC50 Esp. (µM)": s.predicted_hc50_um,
                    "Soporte AD": s.ad_support_score,
                    "Carga Obj.": s.target_descriptors.get("net_charge_ph7_4", 0.0),
                    "μH Obj.": s.target_descriptors.get("mu_h", 0.0),
                    "HR Obj.": s.target_descriptors.get("hydrophobic_ratio", 0.0),
                    "Alifático Obj.": s.target_descriptors.get("aliphatic_index", 0.0),
                    "Boman Obj.": s.target_descriptors.get("boman_index", 0.0),
                }
                for s in bo_sugs
            ]
            st.dataframe(style_numeric_dataframe(pd.DataFrame(bo_rows)), width="stretch")
            bo_sel_lbl = st.selectbox(
                "Selecciona una propuesta Bayesiana para enviar al Motor B (Infill NSGA-II en Panel 4):",
                options=[f"{s.suggestion_id} — {s.rationale}" for s in bo_sugs],
                key="p5_bo_sel",
            )
            if st.button("🚀 Enviar Blanco Bayesiano al Motor B (Panel 4)", key="btn_send_bo_p4"):
                idx_bo = [f"{s.suggestion_id} — {s.rationale}" for s in bo_sugs].index(bo_sel_lbl)
                chosen_bo = bo_sugs[idx_bo]
                _set_infill_target_point(chosen_bo.target_descriptors)
                st.success(
                    f"Blanco {chosen_bo.suggestion_id} fijado en `st.session_state['infill_target_point']`. "
                    "Ve al Panel 4 → Motor B para generar mutantes dirigidos a estas coordenadas."
                )
                st.rerun()


# ============================================================================
# PESTAÑA 7 — MANUAL DE USUARIO, FUNCIONES Y FÓRMULAS BIOINFORMÁTICAS
# ============================================================================

with tab_manual:
    st.subheader("📖 Manual de Funciones, Propiedades Fisicoquímicas y Puntajes de CAD-Peptides")
    st.caption(
        "Guía interactiva de referencia sobre los algoritmos, ecuaciones biofísicas, suite ESM-2 + "
        "Conformal 90%, índice de deseabilidad de Derringer-Suich, NSGA-II y validación 3D + Active Learning."
    )

    manual_path = Path(__file__).resolve().parent / "docs" / "manual_usuario_y_calculos.md"
    if manual_path.exists():
        manual_md = manual_path.read_text(encoding="utf-8")
        st.download_button(
            label="⬇️ Descargar Manual Completo (.md)",
            data=manual_md.encode("utf-8"),
            file_name="manual_cad_peptides.md",
            mime="text/markdown",
            width="content",
        )
        with st.expander("⚡ Referencia Rápida de Ecuaciones Clave (LaTeX)", expanded=False):
            st.markdown("**1. Momento Hidrofóbico de Eisenberg ($100^\\circ$/residuo, ventana $w=11$ y global):**")
            st.latex(
                r"\mu_x = \frac{1}{w}\sum_{i=1}^{w} H_i \cos(\delta_i), \quad "
                r"\mu_y = \frac{1}{w}\sum_{i=1}^{w} H_i \sin(\delta_i), \quad "
                r"\mu_H = \sqrt{\mu_x^2 + \mu_y^2}, \quad "
                r"\phi_{\text{polar}} = (\text{atan2}(\mu_y,\mu_x) + 180^\circ) \bmod 360^\circ"
            )
            st.markdown("**2. Vida Media Proteolítica Analítica de Cavaco et al.:**")
            st.latex(
                r"\ln(t_{1/2}) = 2.226 + 0.053 \cdot \text{NP}_{\%} - 1.515 \cdot W_{\text{flag}} "
                r"+ 1.290 \cdot Y_{\text{flag}} - 1.052 \cdot \text{IP}_{\text{flag}}"
            )
            st.markdown("**3. Deseabilidad de Derringer-Suich ($D$) y Versión Conservadora Conformal 90% ($D_{\\text{cons}}$):**")
            st.latex(
                r"D = \left(\prod_{j=1}^{5} d_j^{\,w_j}\right)^{\frac{1}{\sum w_j}}, \qquad "
                r"\mathcal{C}_{90\%}(x) = \left[\hat{y}(x) - q_{0.90}\gamma(x),\; \hat{y}(x) + q_{0.90}\gamma(x)\right]"
            )
            st.markdown("**4. Momento Hidrofóbico 3D (`3D-HM`) y Radio de Giro ($R_g$) en Panel 5:**")
            st.latex(
                r"\text{3D-HM} = \left\|\frac{1}{N}\sum_{i=1}^{N} H_i\,\hat{\mathbf{r}}_{\perp,i}\right\|, \qquad "
                r"R_g = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\|\mathbf{r}_{C_\alpha,i} - \bar{\mathbf{r}}_{C_\alpha}\|^2}"
            )
            st.markdown("**5. Consolidación Wet-Lab Multi-Blanco (Media Geométrica y Techo de Seguridad Humano):**")
            st.latex(
                r"\text{GM-MIC} = \exp\left(\frac{1}{m}\sum_{k=1}^{m}\ln(\text{MIC}_k)\right), \qquad "
                r"S_{\text{seguro}} = \min\left(\text{HC}_{50,\text{hRBC}},\; \text{CC}_{50,\text{PBMCs}}\right)"
            )
        st.markdown(manual_md)
    else:
        st.warning(f"No se encontró el archivo de manual en {manual_path}.")

if st.session_state.get("_pending_destructive_action"):
    _render_destructive_action_dialog()
