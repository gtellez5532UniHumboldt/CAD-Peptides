"""Secciones de la página Manual: manual general e informes técnicos por módulo (`ref/`)."""

from __future__ import annotations

from typing import Tuple

import streamlit as st

from ui.state import PROJECT_ROOT

_REF_DOC_CATALOG: Tuple[Tuple[str, str], ...] = (
    ("README.md", "Índice maestro y diagrama DBTL (`ref/README.md`)"),
    ("00_panel0_ingesta_quimica.md", "Panel 0 — Ingesta, química y truncamiento (`00_`)"),
    ("01_modulo1_descriptores_desarrollabilidad.md", "Módulo 1 — Descriptores y desarrollabilidad (`01_`)"),
    ("02_modulo2_prediccion_funcional_plm_conformal.md", "Módulo 2 — Predicción funcional, PLM y Conformal (`02_`)"),
    ("03_modulo3_boveda_topologia_msa.md", "Módulo 3 — Bóveda DuckDB, topología UMAP/KDE y MSA (`03_`)"),
    ("04_panel4_mutagenesis_vanguard_moea.md", "Panel 4 — Mutagénesis dirigida y Vanguard MOEA (`04_`)"),
    ("05_panel5_validacion_3d_active_learning.md", "Panel 5 — Validación 3D y Active Learning Wet-Lab (`05_`)"),
    ("06_panel6_autopilot_dbtl_calibracion.md", "Panel 6 — Autopilot DBTL y calibración por familia (`06_`)"),
    ("07_infraestructura_sesiones_reportes_storage.md", "Infraestructura — Esquemas, DuckDB, sesiones y reportes (`07_`)"),
    ("AUDIT_VALIDACION_Y_SESGOS.md", "Auditoría — Validación, sesgos e integridad científica (`P0–P2`)"),
)


def _render_equations_expander() -> None:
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


def _render_ref_reports_tab() -> None:
    ref_dir = PROJECT_ROOT / "ref"
    available = [(fname, lbl) for fname, lbl in _REF_DOC_CATALOG if (ref_dir / fname).exists()]
    if not available:
        st.warning(f"No se encontraron informes técnicos en `{ref_dir}`.")
        return

    labels_by_file = dict(available)
    chosen_file = st.selectbox(
        "Selecciona un informe técnico de referencia (`ref/`):",
        options=[fname for fname, _ in available],
        format_func=lambda k: labels_by_file.get(k, k),
        key="manual_ref_doc_selector",
    )
    doc_path = ref_dir / chosen_file
    doc_md = doc_path.read_text(encoding="utf-8")
    st.download_button(
        label=f"⬇️ Descargar {chosen_file}",
        data=doc_md.encode("utf-8"),
        file_name=chosen_file,
        mime="text/markdown",
        width="content",
        key="dl_manual_ref_doc",
    )
    st.markdown(doc_md)


def render_manual_page() -> None:
    """Renderiza el manual general e informes técnicos por módulo (`ref/`)."""
    st.subheader("📖 Manual de Funciones, Fórmulas y Referencia Técnica por Módulo")
    st.caption(
        "Guía interactiva sobre algoritmos, ecuaciones biofísicas, fronteras de uso, "
        "lógica de negocio e informes técnicos de referencia (`ref/`)."
    )

    tab_manual, tab_ref = st.tabs(
        ["📖 Manual General y Ecuaciones", "📚 Informes Técnicos por Módulo (`ref/`)"]
    )
    with tab_manual:
        manual_path = PROJECT_ROOT / "docs" / "manual_usuario_y_calculos.md"
        if manual_path.exists():
            manual_md = manual_path.read_text(encoding="utf-8")
            st.download_button(
                label="⬇️ Descargar Manual Completo (.md)",
                data=manual_md.encode("utf-8"),
                file_name="manual_cad_peptides.md",
                mime="text/markdown",
                width="content",
            )
            _render_equations_expander()
            st.markdown(manual_md)
        else:
            st.warning(f"No se encontró el archivo de manual en {manual_path}.")

    with tab_ref:
        _render_ref_reports_tab()
