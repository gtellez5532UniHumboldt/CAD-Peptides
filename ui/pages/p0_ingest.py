"""Página Panel 0: Ingesta Multimodal, Modificaciones Químicas y Ajuste Racional de Longitud."""

from __future__ import annotations

import uuid

import pandas as pd
import streamlit as st

from src.descriptors_mod1 import enrich_peptide_record
from src.ingest_panel0 import (
    generate_seed_library,
    parse_batch_input,
    parse_modified_sequence_string,
    sliding_window_truncation,
)
from src.models import PeptideRecord
from ui.components import style_numeric_dataframe
from ui.state import ensure_generation_active, get_active_context, invalidate_derived_caches

monomer_dict, peptide_pool, filtered_pool, _vault_db, _selected_ids = get_active_context()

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
            options=["transmembrane_pore", "carpet_surface"],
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
    p0_by_id = {r.id: r for r in filtered_pool}
    p0_ids = list(p0_by_id.keys())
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
