"""Página Manual: Documentación de usuario y referencia rápida de fórmulas."""

from __future__ import annotations

import streamlit as st

from ui.state import PROJECT_ROOT

st.subheader("📖 Manual de Funciones, Propiedades Fisicoquímicas y Puntajes de CAD-Peptides")
st.caption(
    "Guía interactiva de referencia sobre los algoritmos, ecuaciones biofísicas, suite ESM-2 + "
    "Conformal 90%, índice de deseabilidad de Derringer-Suich, NSGA-II y validación 3D + Active Learning."
)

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
