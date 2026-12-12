"""Secciones modulares del Panel 0: Ingesta, catálogo NNAA, truncamiento y biblioteca semilla."""

from __future__ import annotations

import uuid
from typing import List

import pandas as pd
import streamlit as st

from src.descriptors_mod1 import enrich_peptide_record
from src.ingest_panel0 import (
    deduplicate_records_by_chemistry,
    generate_seed_library,
    parse_batch_input,
    parse_modified_sequence_string,
    sliding_window_truncation,
)
from src.models import PeptideRecord
from ui.components import style_numeric_dataframe
from ui.session_schema import ActivePageContext
from ui.state import ensure_generation_active, invalidate_derived_caches


def _incorporate_dedup_records(
    ctx: ActivePageContext,
    new_records: List[PeptideRecord],
    generation: int,
    success_tpl: str,
    all_dup_msg: str,
) -> None:
    unique_recs, n_dups = deduplicate_records_by_chemistry(ctx.state.peptide_pool, new_records)
    if unique_recs:
        ctx.state.peptide_pool.extend(unique_recs)
        ensure_generation_active(generation)
        invalidate_derived_caches(keep_3d_ids=[r.id for r in ctx.state.peptide_pool])
        dup_note = f" ({n_dups} duplicadas omitidas)" if n_dups else ""
        st.success(success_tpl.format(n=len(unique_recs), dup_note=dup_note))
        st.rerun()
    else:
        st.info(all_dup_msg.format(n_dups=n_dups))


def render_p0_sequence_ingest(ctx: ActivePageContext) -> None:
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

    p0_input_source = st.radio(
        "Origen de entrada:",
        options=["Pegar texto", "Subir archivo"],
        horizontal=True,
        key="p0_input_source",
    )

    sample_input = (
        ">Demo_AMP_Orn_Amidated\n"
        "Ac-GIGK[Orn]FLHSAKKFGKAFVGEIMNS-NH2\n"
        ">Demo_AMP_dLys\n"
        "KLAKLAKKLAK[dK]AK-NH2"
    )
    raw_input_text = ""
    uploaded_file = None
    if p0_input_source == "Pegar texto":
        raw_input_text = st.text_area(
            "Introduce una o más secuencias:",
            value=sample_input,
            height=140,
            key="p0_raw_text_area",
        )
    else:
        uploaded_file = st.file_uploader(
            "Cargar archivo (.fasta, .fa, .txt, .csv):",
            type=["fasta", "fa", "txt", "csv"],
            key="p0_file_uploader",
        )

    if st.button("➕ Procesar e Incorporar al Peptide Pool", type="primary"):
        if p0_input_source == "Subir archivo":
            if uploaded_file is None:
                st.warning("Sube primero un archivo `.fasta`, `.txt` o `.csv`.")
                content_to_parse = ""
            else:
                content_to_parse = uploaded_file.read().decode("utf-8", errors="ignore")
        else:
            content_to_parse = raw_input_text

        parse_errors: list[str] = []
        new_records = parse_batch_input(
            content_to_parse,
            input_format=fmt_choice,
            generation=0,
            origin_module="Panel0_Ingest",
            monomer_dict=ctx.monomer_dict,
            errors_out=parse_errors,
        )
        for err_msg in parse_errors[:5]:
            st.warning(f"⚠️ Error de formato: {err_msg}")
        if new_records:
            _incorporate_dedup_records(
                ctx,
                new_records,
                generation=0,
                success_tpl="Se incorporaron {n} secuencias nuevas al Peptide Pool activo{dup_note}.",
                all_dup_msg="Todas las secuencias ({n_dups}) ya existían químicamente en el Peptide Pool.",
            )
        elif content_to_parse.strip():
            st.warning("No se encontraron secuencias válidas para incorporar.")


def render_p0_monomer_catalog(ctx: ActivePageContext) -> None:
    st.markdown("#### 2. Diccionario de Modificaciones y Monómeros No Naturales (`data/monomers/`)")
    nnaa_table = [
        {
            "Token": f"[{code}]",
            "Nombre": info.get("name", ""),
            "Eq. Canónico": info.get("canonical_aa", ""),
            "ΔMW vs Canónico (Da)": float(info.get("delta_mw_vs_canonical", 0.0)),
            "Carga pH 7.4": float(info.get("charge_ph7_4", 0.0)),
            "H (Eisenberg)": float(info.get("eisenberg_hydrophobicity", 0.0)),
        }
        for code, info in ctx.monomer_dict.get("non_natural_monomers", {}).items()
    ]
    with st.container():
        st.dataframe(style_numeric_dataframe(pd.DataFrame(nnaa_table)), width="stretch")

    with st.expander("Ver Modificaciones Terminales Soportadas (`Ac-`, `For-`, `Myr-`, `-NH2`, `-OMe`)"):
        term_rows = [
            {
                "Extremo": side.upper(),
                "Símbolo": k,
                "Nombre": v.get("name"),
                "ΔMW (Da)": float(v.get("delta_mw", 0.0)),
                "ΔCarga": float(v.get("delta_charge_ph7_4", 0.0)),
            }
            for side, group in ctx.monomer_dict.get("terminal_modifications", {}).items()
            for k, v in group.items()
        ]
        st.dataframe(style_numeric_dataframe(pd.DataFrame(term_rows)), width="stretch")


def render_p0_truncation_scanner(ctx: ActivePageContext) -> None:
    st.markdown("#### 3. Ajuste Racional de Longitud por Acoplamiento Hidrofóbico de Membrana (Truncamiento)")
    if not ctx.filtered_pool:
        return
    col_tr1, col_tr2, col_tr3 = st.columns([1.2, 1.2, 1.0])
    p0_by_id = {r.id: r for r in ctx.filtered_pool}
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

    with st.expander("⚙️ Opciones avanzadas de truncamiento (rango personalizado y motivos ancla)", expanded=False):
        c_ta1, c_ta2, c_ta3 = st.columns([0.8, 0.8, 1.4])
        with c_ta1:
            use_custom_len = st.checkbox("Rango de longitud personalizado", value=False, key="p0_trunc_custom_chk")
            custom_min_l = int(
                st.number_input("Long. mín. (aa):", min_value=8, max_value=40, value=18, disabled=not use_custom_len, key="p0_trunc_min_l")
            )
        with c_ta2:
            custom_max_l = int(
                st.number_input("Long. máx. (aa):", min_value=8, max_value=50, value=24, disabled=not use_custom_len, key="p0_trunc_max_l")
            )
        with c_ta3:
            anchor_motifs_raw = st.text_input(
                "Motivos ancla opcionales (separados por coma, ej. GFL, KAVK):",
                value="",
                key="p0_trunc_anchors",
            )

    trunc_candidates = sliding_window_truncation(
        selected_trunc_rec,
        mechanism_mode=trunc_mode,
        custom_min_len=custom_min_l if use_custom_len else None,
        custom_max_len=max(custom_min_l, custom_max_l) if use_custom_len else None,
        anchor_motifs=[m.strip() for m in anchor_motifs_raw.split(",") if m.strip()] if anchor_motifs_raw.strip() else None,
        monomer_dict=ctx.monomer_dict,
    )
    if not trunc_candidates:
        st.info(
            f"La secuencia seleccionada ({selected_trunc_rec.descriptors.length} aa) es más corta "
            "que la ventana mínima del modo elegido."
        )
        return

    cols_trunc = [
        "start_pos", "end_pos", "length", "subsequence", "membrane_matching_score",
        "mu_h", "net_charge_ph7_4", "hydrophobic_ratio", "aliphatic_index",
        "boman_index", "helix_propensity_pct", "flanking_anchor_score",
    ]
    df_trunc = pd.DataFrame([c.__dict__ for c in trunc_candidates[:top_k_trunc]])[cols_trunc]
    with st.container():
        st.dataframe(style_numeric_dataframe(df_trunc), width="stretch")

    opt_labels = [
        f"[{c.start_pos}..{c.end_pos}] ({c.length} aa): {c.subsequence} (Score={c.membrane_matching_score:.3f})"
        for c in trunc_candidates[:top_k_trunc]
    ]
    selected_subseqs = st.multiselect(
        "Selecciona subsecuencias truncadas para enviar al Peptide Pool (Nueva Generación):",
        options=opt_labels,
    )
    if st.button("✂️ Incorporar Subsecuencias Seleccionadas al Pool") and selected_subseqs:
        pending_trunc: list[PeptideRecord] = []
        for label_str in selected_subseqs:
            cand = trunc_candidates[opt_labels.index(label_str)]
            raw_sub = cand.raw_subsequence or cand.subsequence
            can_s, c_info = parse_modified_sequence_string(raw_sub, input_format="AUTO", monomer_dict=ctx.monomer_dict)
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
            enrich_peptide_record(new_rec, monomer_dict=ctx.monomer_dict, filter_cfg=ctx.filter_config)
            pending_trunc.append(new_rec)
        _incorporate_dedup_records(
            ctx,
            pending_trunc,
            generation=selected_trunc_rec.generation + 1,
            success_tpl="Se añadieron {n} subsecuencias truncadas al Peptide Pool{dup_note}.",
            all_dup_msg="Las subsecuencias seleccionadas ya existían en el Peptide Pool.",
        )


def render_p0_seed_library_generator(ctx: ActivePageContext) -> None:
    st.markdown("#### 4. Diversificación Inicial Opcional: Generador de Biblioteca Semilla (Máx. 5 Mutaciones)")
    if not ctx.filtered_pool:
        return
    p0_by_id = {r.id: r for r in ctx.filtered_pool}
    col_sd1, col_sd2, col_sd3 = st.columns(3)
    with col_sd1:
        seed_parent_id = st.selectbox(
            "Secuencia base para diversificar:",
            options=list(p0_by_id.keys()),
            format_func=lambda rid: f"{p0_by_id[rid].name} ({p0_by_id[rid].descriptors.length} aa | {rid[:8]})",
            key="seed_parent_select_id",
        )
        seed_parent = p0_by_id[seed_parent_id]
    with col_sd2:
        max_mut_seed = st.slider(
            "Máximo de mutaciones simultáneas (Límite estricto <= 5):", min_value=1, max_value=5, value=3
        )
    with col_sd3:
        n_seed_vars = st.slider("Número de variantes semilla a generar:", min_value=3, max_value=30, value=8)

    locked_seed_labels = st.multiselect(
        "Posiciones a conservar/bloquear manualmente (sin bloqueos por defecto):",
        options=[f"Pos {i + 1} ({aa})" for i, aa in enumerate(seed_parent.canonical_sequence)],
        default=[],
    )
    locked_seed_indices = [int(lbl.split()[1]) for lbl in locked_seed_labels]

    if st.button("🌱 Generar y Añadir Biblioteca Semilla al Pool"):
        seed_nonce = ctx.state.p0_seed_nonce
        seed_variants = generate_seed_library(
            seed_parent,
            max_mutations=max_mut_seed,
            n_variants=n_seed_vars,
            locked_positions=locked_seed_indices,
            random_seed=42 + seed_nonce,
            monomer_dict=ctx.monomer_dict,
        )
        ctx.state.p0_seed_nonce = seed_nonce + 1
        if seed_variants:
            _incorporate_dedup_records(
                ctx,
                seed_variants,
                generation=seed_parent.generation + 1,
                success_tpl=f"Se generaron {{n}} variantes semilla (Gen_{seed_parent.generation + 1}) y se enviaron al Peptide Pool{{dup_note}}.",
                all_dup_msg="Todas las variantes generadas ya existían en el Peptide Pool.",
            )
