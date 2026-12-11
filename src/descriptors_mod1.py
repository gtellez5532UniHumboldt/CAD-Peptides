"""
Módulo 1: Descriptores Fisicoquímicos y Visualización Multidimensional (src/descriptors_mod1.py).

Implementa:
- Cálculo vectorizado de descriptores globales 1D/2D ampliados (MW, pI EMBOSS, Carga Neta a pH 7.4/7.0,
  Densidad de carga, Índice Alifático de Ikai, GRAVY Kyte-Doolittle, Hidrofobicidad de Eisenberg,
  Razón Hidrofóbica, Índice de Boman, Índice de Inestabilidad de Guruprasad, Aromaticidad de Lobry,
  Flexibilidad de Vihinen, Entropía de Shannon, Coeficiente de Extinción Molar, Costo Energético de
  Biosíntesis de Akashi, fracciones iónicas/polares, vida media analítica de Cavaco y propiedades atómicas).
- Descomposición vectorial exacta del momento hidrofóbico de Eisenberg (100°/residuo):
  magnitud muH, componentes (mu_x, mu_y), ángulo del centro apolar (phi_apolar),
  ángulo del centro polar (phi_polar = (phi_apolar + 180) % 360) y fase angular por residuo.
- Gráficos interactivos en Plotly:
  1. Proyección de rueda helicoidal interactiva (residuos hidrofóbicos y cara apolar en GRIS).
  2. Dispersión 2D del espacio químico con menú ampliado de variables.
  3. Superficie topográfica 3D interpolada (scipy.interpolate.griddata + Plotly Surface).
  4. Clustering jerárquico aglomerativo acoplado a mapa de calor (scipy.cluster.hierarchy + Plotly).
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.interpolate import griddata
from scipy.spatial.distance import pdist

from src.constants import STANDARD_AAS
from src.developability import compute_developability, detect_conformational_warnings
from src.models import (
    ChemicalModInfo,
    FilterConfig,
    HelicalVectorResult,
    PeptideRecord,
    PhysicochemicalDescriptors,
    ResidueWheelPoint,
)

logger = logging.getLogger(__name__)

# Intentar importar librerías opcionales con degradación elegante
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    HAS_PLOTLY = True
except ImportError:  # pragma: no cover
    go = None  # type: ignore
    make_subplots = None  # type: ignore
    HAS_PLOTLY = False

try:
    from Bio.SeqUtils.ProtParam import ProteinAnalysis as _BioProteinAnalysis

    HAS_BIOPYTHON = True
except ImportError:
    _BioProteinAnalysis = None
    HAS_BIOPYTHON = False

try:
    import pyagadir as _pyagadir

    HAS_PYAGADIR = True
except ImportError:
    _pyagadir = None
    HAS_PYAGADIR = False

# ============================================================================
# CONSTANTES Y ESCALAS BIOFÍSICAS VALIDADAS (STANDARD_AAS importado desde src.constants)

# Masas moleculares promedio por residuo (Da, ExPASy / Peptides) + H2O = 18.01528 Da
AA_RESIDUE_MASS: Dict[str, float] = {
    "A": 71.0788,
    "R": 156.1875,
    "N": 114.1038,
    "D": 115.0886,
    "C": 103.1388,
    "E": 129.1155,
    "Q": 128.1307,
    "G": 57.0519,
    "H": 137.1411,
    "I": 113.1594,
    "L": 113.1594,
    "K": 128.1741,
    "M": 131.1926,
    "F": 147.1766,
    "P": 97.1167,
    "S": 87.0782,
    "T": 101.1051,
    "W": 186.2132,
    "Y": 163.1760,
    "V": 99.1326,
}
WATER_MASS: float = 18.01528

# Escala de hidrofobicidad normalizada de Eisenberg (1984)
EISENBERG_SCALE: Dict[str, float] = {
    "A": 0.62,
    "R": -2.53,
    "N": -0.78,
    "D": -0.90,
    "C": 0.29,
    "Q": -0.85,
    "E": -0.74,
    "G": 0.48,
    "H": -0.40,
    "I": 1.38,
    "L": 1.06,
    "K": -1.50,
    "M": 0.64,
    "F": 1.19,
    "P": 0.12,
    "S": -0.18,
    "T": -0.05,
    "W": 0.81,
    "Y": 0.26,
    "V": 1.08,
}

# Escala de hidropatía de Kyte & Doolittle (1982) para GRAVY
KYTE_DOOLITTLE_SCALE: Dict[str, float] = {
    "A": 1.8,
    "R": -4.5,
    "N": -3.5,
    "D": -3.5,
    "C": 2.5,
    "Q": -3.5,
    "E": -3.5,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "L": 3.8,
    "K": -3.9,
    "M": 1.9,
    "F": 2.8,
    "P": -1.6,
    "S": -0.8,
    "T": -0.7,
    "W": -0.9,
    "Y": -1.3,
    "V": 4.2,
}

# Escala de Boman (Radzicka & Wolfenden 1988, signo invertido en kcal/mol según Peptides / modlAMP)
BOMAN_SCALE: Dict[str, float] = {
    "L": -4.92,
    "I": -4.92,
    "V": -4.04,
    "F": -2.98,
    "M": -2.35,
    "W": -2.33,
    "A": -1.81,
    "C": -1.28,
    "G": -0.94,
    "Y": 0.14,
    "P": 0.00,
    "T": 2.57,
    "S": 3.40,
    "H": 4.66,
    "Q": 5.54,
    "K": 5.55,
    "N": 6.64,
    "E": 6.81,
    "D": 8.72,
    "R": 14.92,
}

# Escala de flexibilidad conformacional de Vihinen et al. (1994) (Biopython ProtParam)
VIHINEN_FLEXIBILITY_SCALE: Dict[str, float] = {
    "A": 0.984, "C": 0.906, "E": 1.094, "D": 1.068, "G": 1.031,
    "F": 0.915, "I": 0.927, "H": 0.950, "K": 1.102, "M": 0.952,
    "L": 0.935, "N": 1.048, "Q": 1.037, "P": 1.049, "S": 1.046,
    "R": 1.008, "T": 0.997, "W": 0.904, "V": 0.931, "Y": 0.929,
}

# Costo energético de biosíntesis celular por aminoácido (~equivalentes de fosfato/ATP, Akashi & Gojobori 2002 / peptides.py)
AKASHI_ENERGY_COST: Dict[str, float] = {
    "A": 11.7, "C": 24.7, "D": 12.7, "E": 15.3, "F": 52.0,
    "G": 11.7, "H": 38.3, "I": 32.3, "K": 30.3, "L": 27.3,
    "M": 34.3, "N": 14.7, "P": 20.3, "Q": 16.3, "R": 27.3,
    "S": 11.7, "T": 18.7, "V": 23.3, "W": 74.3, "Y": 50.0,
}

# Constantes pKa EMBOSS (para cálculo de punto isoeléctrico pI por bisección)
PKA_EMBOSS: Dict[str, float] = {
    "N_term": 8.6,
    "C_term": 3.6,
    "K": 10.8,
    "R": 12.5,
    "H": 6.5,
    "D": 3.9,
    "E": 4.1,
    "C": 8.5,
    "Y": 10.1,
}

# Constantes pKa Lehninger (para cálculo de carga neta fisiológica por Henderson-Hasselbalch)
PKA_LEHNINGER: Dict[str, float] = {
    "N_term": 9.69,
    "C_term": 2.34,
    "K": 10.50,
    "R": 12.48,
    "H": 6.00,
    "D": 3.86,
    "E": 4.25,
    "C": 8.33,
    "Y": 10.07,
}

# Residuos hidrofóbicos para Razón Hidrofóbica (definición estándar APD3 / modlAMP)
HYDROPHOBIC_RESIDUES = frozenset({"A", "C", "F", "I", "L", "M", "V"})

# Residuos apolares para la ecuación de vida media de Cavaco et al. (PyAMPA)
CAVACO_NON_POLAR_RESIDUES = frozenset({"A", "C", "G", "I", "L", "M", "F", "P", "W", "Y", "V"})

# Categorías fisicoquímicas para la rueda helicoidal
AA_CATEGORY: Dict[str, str] = {
    "K": "basic",
    "R": "basic",
    "H": "basic",
    "D": "acidic",
    "E": "acidic",
    "S": "polar_neutral",
    "T": "polar_neutral",
    "N": "polar_neutral",
    "Q": "polar_neutral",
    "Y": "polar_neutral",
    "C": "polar_neutral",
    "G": "polar_neutral",
    "A": "hydrophobic",
    "V": "hydrophobic",
    "L": "hydrophobic",
    "I": "hydrophobic",
    "M": "hydrophobic",
    "F": "hydrophobic",
    "W": "hydrophobic",
    "P": "hydrophobic",
}

# Colores en la rueda helicoidal: Residuos hidrofóbicos y cara apolar en GRIS según especificación
CATEGORY_COLORS: Dict[str, str] = {
    "basic": "#2563EB",          # Azul real (Catiónicos: K, R, H)
    "acidic": "#DC2626",         # Rojo carmesí (Aniónicos: D, E)
    "polar_neutral": "#10B981",  # Verde esmeralda (Polares neutros: S, T, N, Q, Y, C, G)
    "hydrophobic": "#64748B",    # Gris pizarra (Hidrofóbicos/Apolares: A, V, L, I, M, F, W, P)
}

CATEGORY_LABELS_ES: Dict[str, str] = {
    "basic": "Básico / Catiónico (+)",
    "acidic": "Ácido / Aniónico (-)",
    "polar_neutral": "Polar Neutro",
    "hydrophobic": "Hidrofóbico / Apolar (Gris)",
}

# Menú ampliado de variables fisicoquímicas, geométricas, atómicas y funcionales para plotear en M1
PLOTTABLE_DESCRIPTOR_LABELS: Dict[str, str] = {
    # Eje Electrostático y Global (peptides.py / Biopython / peptidy)
    "net_charge_ph7_4": "⚡ Carga Neta Fisiológica Sangre (Z, pH 7.4)",
    "net_charge_ph7_0": "⚡ Carga Neta Neutra Referencia (Z, pH 7.0)",
    "net_charge_ph6_4": "⚡ Carga Neta Microambiente Tumoral (Z, pH 6.4)",
    "delta_charge_tumor_blood": "🎯 Selectividad Electrostática Tumor/Sangre (ΔZ 6.4−7.4)",
    "charge_density": "⚡ Densidad de Carga (Z₇.₄ / Longitud)",
    "pi": "⚡ Punto Isoeléctrico (pI, EMBOSS)",
    "basic_fraction": "⚡ Fracción de Residuos Catiónicos (K+R+H/NNAAs)",
    "acidic_fraction": "⚡ Fracción de Residuos Aniónicos (D+E)",
    "k_to_r_ratio": "⚡ Razón Lisina / (Lisina + Arginina)",
    "length": "📏 Longitud de Secuencia (aa)",
    "mw": "⚖️ Masa Molecular (Da)",
    # Eje de Hidrofobicidad, Lipofilicidad y Afinidad (modlAMP / ProtParam / peptides.py)
    "hydrophobic_ratio": "💧 Razón Hidrofóbica (A,C,F,I,L,M,V / L)",
    "aliphatic_index": "💧 Índice Alifático de Ikai (Termoestabilidad)",
    "gravy": "💧 GRAVY — Hidropatía de Kyte-Doolittle",
    "hydrophobicity_eisenberg": "💧 Hidrofobicidad Media de Eisenberg",
    "boman_index": "🧲 Índice de Boman — Afinidad Proteica (kcal/mol)",
    "aromaticity": "🔬 Aromaticidad de Lobry (F+W+Y / L)",
    "polar_neutral_fraction": "💧 Fracción Polar Neutra (S,T,N,Q,Y,C,G)",
    "non_polar_pct": "💧 % Residuos No Polares (Cavaco)",
    # Eje de Anfipaticidad y Estructura Secundaria (Eisenberg / pyagadir / Biopython)
    "mu_h": "🌀 Momento Hidrofóbico de Eisenberg (μH, ventana)",
    "mu_h_global": "🌀 Momento Hidrofóbico Global de Eisenberg (μH global)",
    "mu_x": "🌀 Componente Vectorial Hidrofóbico μx",
    "mu_y": "🌀 Componente Vectorial Hidrofóbico μy",
    "phi_apolar_deg": "🧭 Ángulo del Centro Apolar φ_apolar (°)",
    "phi_polar_deg": "🧭 Ángulo del Centro Polar φ_polar (°)",
    "helix_propensity_pct": "🧬 Propensión a Hélice α (% pyagadir/Chou-Fasman)",
    "sec_struct_helix_frac": "🧬 Fracción Estructura Secundaria: Hélice (V,I,Y,F,W,L)",
    "sec_struct_turn_frac": "🧬 Fracción Estructura Secundaria: Giro (N,P,G,S)",
    "sec_struct_sheet_frac": "🧬 Fracción Estructura Secundaria: Lámina β (E,M,A,L)",
    # Eje de Estabilidad, Desarrollabilidad y Biofísica (ProtParam / AGGRESCAN / SPPS / Cavaco)
    "instability_index": "🛡️ Índice de Inestabilidad de Guruprasad (<40 estable)",
    "half_life_min": "⏱️ Vida Media Proteolítica t1/2 (Cavaco, min)",
    "trypsin_sites": "✂️ Sitios de Clivaje Tripsina Sin Proteger",
    "total_cleavage_sites": "✂️ Total Sitios Proteolíticos Sin Proteger",
    "proteolysis_protection_pct": "🛡️ % Protección Proteolítica (D-aa / NNAAs)",
    "aggregation_score": "🧱 Propensión Agregación Media AGGRESCAN (a3v)",
    "max_aggregation_window": "🧱 Pico Hotspot Agregación AGGRESCAN (a4v 5-aa)",
    "solubility_score": "💧 Solubilidad Acuosa Intrínseca (0–1)",
    "spps_difficulty_score": "⚗️ Dificultad Síntesis Química SPPS (0–100)",
    "developability_score": "🧪 Puntaje Global de Desarrollabilidad Preclínica (0–1)",
    "flexibility_avg": "〰️ Flexibilidad Conformacional Media (Vihinen)",
    "shannon_entropy": "🎲 Entropía de Secuencia de Shannon (bits)",
    "extinction_coeff_reduced": "☀️ Coeficiente de Extinción Molar (M⁻¹cm⁻¹)",
    "biosynthesis_energy_cost": "🔋 Costo Energético de Biosíntesis (ATP/residuo)",
    # Eje Quimioinformático Atómico (RDKit / pyPept)
    "crippen_logp": "🧪 LogP Atómico Wildman-Crippen (RDKit)",
    "crippen_mr": "🧪 Refractividad Molar Wildman-Crippen (RDKit)",
    "tpsa": "🧪 Área de Superficie Polar Topológica TPSA (Å²)",
    "fraction_csp3": "🧪 Fracción de Carbonos Hibridados sp³ (Fsp³)",
    # Eje Funcional y Multi-Predictor (Módulo 2)
    "acp_score": "🎯 Puntaje Integral Anticancerígeno (0–3)",
    "acp_ensemble_prob": "🎯 Consenso Multimodelo Anticancerígeno (5 herramientas)",
    "anticp2_prob": "🎯 Probabilidad AntiCP 2.0",
    "mlacp2_prob": "🎯 Probabilidad MLACP 2.0",
    "xdeep_acpep_prob": "🎯 Probabilidad xDeep-AcPEP (CNN Multitejido)",
    "acp_bc_prob": "🎯 Probabilidad ACP-BC (Bi-LSTM/BERT)",
    "ennaact_prob": "🎯 Probabilidad ENNAACT / ACPP",
    "amp_probability": "🦠 Probabilidad Antimicrobiana PyAMPA",
    "amp_ensemble_prob": "🦠 Consenso Multimodelo Antimicrobiano (5 herramientas)",
    "macrel_amp_prob": "🦠 Probabilidad Antimicrobiana Macrel",
    "ampeppy_prob": "🦠 Probabilidad Antimicrobiana amPEPpy",
    "campr4_prob": "🦠 Probabilidad Antimicrobiana CAMPr4",
    "dbaasp_pga_prob": "🦠 Probabilidad Antibacteriana DBAASP-PGA",
    "cpp_probability": "🚀 Probabilidad Penetración Celular (CPP PyAMPA)",
    "hc50_um": "🩸 Concentración Hemolítica HC50 (HemoPI 2.0, µM)",
    "tox_hemo_sum": "⚠️ Riesgo Combinado Toxicidad + Hemólisis (0–2)",
    "toxicity_prob": "⚠️ Probabilidad de Toxicidad (ToxinPred 3.0)",
    "hemolysis_prob": "⚠️ Probabilidad de Hemólisis (HemoPI 2.0)",
    "selectivity_index": "⚖️ Índice de Selectividad Terapéutica (SI)",
    "desirability_score": "⭐ Deseabilidad Multiobjetivo Derringer-Suich (D)",
    "conservative_desirability": "🛡️ Deseabilidad Conservadora Conformal (LCB/UCB)",
    "ad_distance": "📡 Distancia al Dominio de Aplicabilidad (AD, coseno ESM-2)",
    "acp_ci_low": "🎯 Cota Inferior Conformal 90% Score ACP (LCB)",
    "hc50_ci_low": "🩸 Cota Inferior Conformal 90% HC50 (µM, LCB)",
}

# Propensión intrínseca de Chou-Fasman / Pace-Scholtz para hélice alfa (fallback de pyagadir)
HELIX_PROPENSITY_SCALE: Dict[str, float] = {
    "A": 1.42, "L": 1.21, "E": 1.51, "M": 1.45, "Q": 1.11,
    "K": 1.16, "R": 0.98, "H": 1.00, "V": 1.06, "I": 1.08,
    "W": 1.08, "F": 1.13, "Y": 0.69, "C": 0.70, "T": 0.83,
    "S": 0.77, "D": 1.01, "N": 0.67, "G": 0.57, "P": 0.57,
}

# Matriz de pesos de inestabilidad dipeptídica DIWV de Guruprasad et al. (1990)
_DIWV_ROWS = "ARNDCQEGHILKMFPSTWYV"
_DIWV_MATRIX_RAW: Dict[str, List[float]] = {
    "A": [1.0, 1.0, 1.0, -7.49, 44.94, 1.0, 1.0, 1.0, -7.49, 1.0, 1.0, 1.0, 1.0, 1.0, 20.26, 1.0, 1.0, 1.0, 1.0, 1.0],
    "R": [1.0, 58.28, 13.34, 1.0, 1.0, 20.26, 1.0, -7.49, 20.26, 1.0, 1.0, 1.0, 1.0, 1.0, 20.26, 44.94, 1.0, 58.28, -6.54, 1.0],
    "N": [1.0, 1.0, 1.0, 1.0, -1.88, -6.54, 1.0, -14.03, 1.0, 44.94, 1.0, 24.68, 1.0, -14.03, -1.88, 1.0, -7.49, -9.37, 1.0, 1.0],
    "D": [1.0, -6.54, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -7.49, 1.0, -6.54, 1.0, 20.26, -14.03, 1.0, 1.0, 1.0],
    "C": [1.0, 1.0, 1.0, 20.26, 1.0, -6.54, 1.0, 1.0, 33.6, 1.0, 20.26, 1.0, 33.6, 1.0, 20.26, 1.0, 33.6, 24.68, 1.0, -6.54],
    "Q": [1.0, 1.0, 1.0, 20.26, -6.54, 20.26, 20.26, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -6.54, 20.26, 44.94, 1.0, 1.0, -6.54, -6.54],
    "E": [1.0, 1.0, 1.0, 20.26, 44.94, 20.26, 33.6, 1.0, -6.54, 20.26, 1.0, 1.0, 1.0, 1.0, 20.26, 20.26, 1.0, -14.03, 1.0, 1.0],
    "G": [-7.49, 1.0, -7.49, 1.0, 1.0, 1.0, -6.54, 13.34, 1.0, -7.49, 1.0, -7.49, 1.0, 1.0, 1.0, 1.0, -7.49, 13.34, -7.49, 1.0],
    "H": [1.0, 1.0, 24.68, 1.0, 1.0, 1.0, 1.0, -9.37, 1.0, 44.94, 1.0, 24.68, 1.0, -9.37, -1.88, 1.0, -6.54, -1.88, 44.94, 1.0],
    "I": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 44.94, 1.0, 13.34, 1.0, 20.26, -7.49, 1.0, 1.0, -1.88, 1.0, 1.0, 1.0, 1.0, -7.49],
    "L": [1.0, 20.26, 1.0, 1.0, 1.0, 33.6, 1.0, 1.0, 1.0, 1.0, 1.0, -7.49, 1.0, 1.0, 20.26, 1.0, 1.0, 24.68, 24.68, 1.0],
    "K": [1.0, 33.6, 1.0, 1.0, 1.0, 24.68, 1.0, -7.49, 1.0, -7.49, -7.49, 1.0, 33.6, 1.0, -6.54, 1.0, 1.0, 1.0, 1.0, -7.49],
    "M": [13.34, -6.54, 1.0, 1.0, 1.0, -6.54, 1.0, 1.0, 58.28, 1.0, 1.0, 1.0, -1.88, 1.0, 44.94, 44.94, -1.88, 1.0, 24.68, 1.0],
    "F": [1.0, 1.0, 1.0, 13.34, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -14.03, 1.0, 1.0, 20.26, 1.0, 1.0, 1.0, 33.6, 1.0],
    "P": [20.26, -6.54, 1.0, 1.0, -6.54, 20.26, 18.38, 1.0, 1.0, 1.0, 1.0, 1.0, -6.54, 20.26, 20.26, 20.26, 1.0, -1.88, 1.0, 20.26],
    "S": [1.0, 20.26, 1.0, 1.0, 33.6, 20.26, 20.26, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 44.94, 20.26, 1.0, 1.0, 1.0, 1.0],
    "T": [1.0, 1.0, -14.03, 1.0, 1.0, -6.54, 20.26, -7.49, 1.0, 1.0, 1.0, 1.0, 1.0, 13.34, 1.0, 1.0, 1.0, -14.03, 1.0, 1.0],
    "W": [-14.03, 1.0, 13.34, 1.0, 1.0, 1.0, 1.0, -9.37, 24.68, 1.0, 13.34, 1.0, 24.68, 1.0, 1.0, 1.0, -14.03, 1.0, 1.0, -7.49],
    "Y": [24.68, -15.91, 1.0, 24.68, 1.0, 1.0, -6.54, -7.49, 13.34, 1.0, 1.0, 1.0, 44.94, 1.0, 13.34, 1.0, -7.49, -9.37, 13.34, 1.0],
    "V": [1.0, 1.0, 1.0, -14.03, 1.0, 1.0, 1.0, -7.49, 1.0, 1.0, 1.0, -1.88, 1.0, 1.0, 20.26, 1.0, -7.49, 1.0, -6.54, 1.0],
}


# ============================================================================
# FUNCIONES DE CÁLCULO DE DESCRIPTORES 1D / 2D Y VECTOR DE EISENBERG
# ============================================================================


def calculate_net_charge(
    sequence: str,
    ph: float = 7.4,
    pka_scale: Dict[str, float] = PKA_LEHNINGER,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
    monomer_dict: Optional[Dict[str, dict]] = None,
) -> float:
    """
    Calcula la carga neta teórica exacta a un pH dado empleando Henderson-Hasselbalch.
    Considera modificaciones N-terminal (Ac/For/Myr), C-terminal (NH2/OMe) y los pKa
    de cadena lateral de monómeros no naturales (Orn, Dab, Dap, Cit, D-aa, etc.).
    """
    if not sequence:
        return 0.0

    nnaas = non_natural_positions or {}
    nnaa_defs = (monomer_dict or {}).get("non_natural_monomers", {})

    if n_term_mod in {"Ac", "For", "Myr"}:
        q_pos = 0.0
    else:
        q_pos = 1.0 / (1.0 + 10.0 ** (ph - pka_scale["N_term"]))

    if c_term_mod in {"NH2", "OMe"}:
        q_neg = 0.0
    else:
        q_neg = 1.0 / (1.0 + 10.0 ** (pka_scale["C_term"] - ph))

    for i, aa in enumerate(sequence):
        pos_1 = i + 1
        mod_code = nnaas.get(pos_1)
        if mod_code and mod_code in nnaa_defs:
            m_def = nnaa_defs[mod_code]
            pka_sc = m_def.get("pka_sidechain")
            cat = m_def.get("category", "polar_neutral")
            if pka_sc is not None:
                pka_val = float(pka_sc)
                if cat == "basic":
                    q_pos += 1.0 / (1.0 + 10.0 ** (ph - pka_val))
                elif cat == "acidic":
                    q_neg += 1.0 / (1.0 + 10.0 ** (pka_val - ph))
            continue

        if aa in ("K", "R", "H"):
            q_pos += 1.0 / (1.0 + 10.0 ** (ph - pka_scale[aa]))
        elif aa in ("D", "E", "C", "Y"):
            q_neg += 1.0 / (1.0 + 10.0 ** (pka_scale[aa] - ph))

    return float(q_pos - q_neg)


def calculate_isoelectric_point(
    sequence: str,
    pka_scale: Dict[str, float] = PKA_EMBOSS,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
    monomer_dict: Optional[Dict[str, dict]] = None,
) -> float:
    """Calcula el punto isoeléctrico (pI) por bisección numérica con la escala EMBOSS y NNAAs."""
    if not sequence:
        return 7.0
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        q = calculate_net_charge(
            sequence,
            ph=mid,
            pka_scale=pka_scale,
            n_term_mod=n_term_mod,
            c_term_mod=c_term_mod,
            non_natural_positions=non_natural_positions,
            monomer_dict=monomer_dict,
        )
        if q > 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def calculate_instability_index(sequence: str) -> float:
    """Calcula el índice de inestabilidad de Guruprasad et al. (1990) (<40 predice estabilidad)."""
    length = len(sequence)
    if length < 2:
        return 0.0

    if HAS_BIOPYTHON and _BioProteinAnalysis is not None:
        try:
            clean_seq = "".join(aa for aa in sequence if aa in STANDARD_AAS)
            if len(clean_seq) >= 2:
                return float(_BioProteinAnalysis(clean_seq).instability_index())
        except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
            logger.debug("Biopython instability_index fallback for %r: %s", sequence, exc)

    total = 0.0
    for i in range(length - 1):
        aa1, aa2 = sequence[i], sequence[i + 1]
        if aa1 in _DIWV_MATRIX_RAW and aa2 in _DIWV_ROWS:
            col_idx = _DIWV_ROWS.index(aa2)
            total += _DIWV_MATRIX_RAW[aa1][col_idx]
        else:
            total += 1.0
    return float((10.0 / length) * total)


def calculate_cavaco_half_life(sequence: str, pi_value: float) -> Tuple[float, float]:
    """
    Calcula la vida media peptídica analítica (t1/2 en minutos) mediante la ecuación
    multivariable de Cavaco et al. integrada en PyAMPA:
    ln(t1/2) = 2.226 + (0.053 * NP_pct) - (1.515 * W_flag) + (1.290 * Y_flag) - (1.052 * IP_flag)
    """
    length = len(sequence)
    if length == 0:
        return 0.0, 0.0

    np_count = sum(1 for aa in sequence if aa in CAVACO_NON_POLAR_RESIDUES)
    np_pct = 100.0 * np_count / length
    w_flag = 1.0 if sequence.count("W") >= 1 else 0.0
    y_flag = 1.0 if sequence.count("Y") >= 2 else 0.0
    ip_flag = 1.0 if pi_value > 10.0 else 0.0

    ln_t_half = 2.226 + (0.053 * np_pct) - (1.515 * w_flag) + (1.290 * y_flag) - (1.052 * ip_flag)
    t_half_min = float(math.exp(ln_t_half))
    return t_half_min, float(np_pct)


def estimate_helix_propensity(
    sequence: str,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
) -> float:
    """
    Calcula el porcentaje de propensión a hélice alfa utilizando pyagadir si está disponible,
    o una heurística biofísica calibrada (Chou-Fasman + nucleación helicoidal + efecto de capping
    + corrección por [Aib] inductor helicoidal y disrupción local por D-aminoácidos aislados).
    """
    if not sequence:
        return 0.0

    nnaas = non_natural_positions or {}
    if HAS_PYAGADIR and _pyagadir is not None and not nnaas:
        try:
            ncap = "Ac" if n_term_mod == "Ac" else None
            ccap = "Am" if c_term_mod == "NH2" else None
            res = _pyagadir.predict(sequence, ncap=ncap, ccap=ccap)
            return float(res.get_percent_helix())
        except (ValueError, TypeError, KeyError, RuntimeError, AttributeError) as exc:
            logger.debug("pyagadir helix fallback for %r: %s", sequence, exc)

    scores = [HELIX_PROPENSITY_SCALE.get(aa, 1.0) for aa in sequence]
    # [Aib] induce fuertemente hélice alfa por restricción estérica gem-dimetilo
    n_aib = sum(1 for mod in nnaas.values() if mod == "Aib")
    d_count = sum(1 for mod in nnaas.values() if mod.startswith("d") and len(mod) == 2)
    # D-aa aislados en hélice L rompen localmente la hélice; all-D forma hélice levógira intacta
    d_disruption = 0.0
    if 0 < d_count < len(sequence):
        d_disruption = min(35.0, d_count * 10.5)

    mean_prop = float(np.mean(scores))
    internal_pro = sequence[2:-2].count("P") if len(sequence) > 4 else 0
    capping_bonus = (4.5 if n_term_mod == "Ac" else 0.0) + (5.5 if c_term_mod == "NH2" else 0.0)
    aib_bonus = min(20.0, n_aib * 8.0)

    raw_pct = (mean_prop - 0.65) * 115.0 - (internal_pro * 9.5) + capping_bonus + aib_bonus - d_disruption
    return float(np.clip(raw_pct, 5.0, 98.0))


def _angular_distance_deg(a_deg: float, b_deg: float) -> float:
    """Devuelve la distancia angular mínima en grados [0, 180] entre dos ángulos."""
    return float(abs(((a_deg - b_deg + 180.0) % 360.0) - 180.0))


def compute_helical_vector(
    canonical_sequence: str,
    angle_step_deg: float = 100.0,
    locked_positions: Optional[Sequence[int]] = None,
    chem_info: Optional[ChemicalModInfo] = None,
    monomer_dict: Optional[Dict[str, dict]] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
    window_size: int = 11,
) -> HelicalVectorResult:
    """
    Calcula el vector de momento hidrofóbico de Eisenberg para una hélice alfa (100°/residuo):
      - `mu_h_global`: magnitud exacta global sobre la secuencia completa.
      - `mu_h`: momento hidrofóbico de ventana deslizante (estándar Eisenberg w=11; si
        `window_size <= 0` o `length < window_size`, coincide con `mu_h_global`).
      - `(mu_x, mu_y)` y `phi_apolar_deg` coherentes vectorialmente (`hypot(mu_x, mu_y) == mu_h`).
      - `conformational_warnings`: alertas ante Pro interna, GG, D-aa aislados o longitud extrema.
    """
    length = len(canonical_sequence)
    if length == 0:
        return HelicalVectorResult(angle_step_deg=angle_step_deg, mu_h_window_size=window_size)

    locked_set = set(locked_positions or [])
    non_nat_map = (
        dict(non_natural_positions)
        if non_natural_positions is not None
        else (dict(chem_info.non_natural_positions) if chem_info else {})
    )
    tokens = (
        chem_info.residue_tokens
        if (chem_info and len(chem_info.residue_tokens) == length)
        else [
            f"[{non_nat_map[i + 1]}]" if (i + 1) in non_nat_map else aa
            for i, aa in enumerate(canonical_sequence)
        ]
    )
    nnaa_defs = (monomer_dict or {}).get("non_natural_monomers", {})

    h_values: List[float] = []
    for i, aa in enumerate(canonical_sequence):
        pos_1 = i + 1
        if pos_1 in non_nat_map and non_nat_map[pos_1] in nnaa_defs:
            h_val = float(nnaa_defs[non_nat_map[pos_1]].get("eisenberg_hydrophobicity", EISENBERG_SCALE.get(aa, 0.0)))
        else:
            h_val = float(EISENBERG_SCALE.get(aa, 0.0))
        h_values.append(h_val)

    angles_deg = [(i * angle_step_deg) % 360.0 for i in range(length)]
    angles_rad = [math.radians(a) for a in angles_deg]

    mu_x_global = sum(h * math.cos(rad) for h, rad in zip(h_values, angles_rad, strict=False)) / length
    mu_y_global = sum(h * math.sin(rad) for h, rad in zip(h_values, angles_rad, strict=False)) / length
    mu_h_global = float(math.hypot(mu_x_global, mu_y_global))

    eff_window = int(window_size) if (window_size and window_size > 0 and length >= window_size) else 0
    if eff_window > 0:
        best_mag = -1.0
        best_mx = mu_x_global
        best_my = mu_y_global
        for start in range(length - eff_window + 1):
            mx_w = sum(h_values[k] * math.cos(angles_rad[k]) for k in range(start, start + eff_window)) / eff_window
            my_w = sum(h_values[k] * math.sin(angles_rad[k]) for k in range(start, start + eff_window)) / eff_window
            mag_w = math.hypot(mx_w, my_w)
            if mag_w > best_mag:
                best_mag = mag_w
                best_mx = mx_w
                best_my = my_w
        mu_h_mag = float(best_mag)
        # Usar orientación global para la rueda completa y mantener proyección vectorial consistente
        phi_apolar_deg = float(math.degrees(math.atan2(mu_y_global, mu_x_global)) % 360.0)
        phi_polar_deg = float((phi_apolar_deg + 180.0) % 360.0)
        phi_apolar_rad = math.radians(phi_apolar_deg)
        mu_x = float(mu_h_mag * math.cos(phi_apolar_rad))
        mu_y = float(mu_h_mag * math.sin(phi_apolar_rad))
        _ = (best_mx, best_my)
    else:
        mu_h_mag = mu_h_global
        phi_apolar_deg = float(math.degrees(math.atan2(mu_y_global, mu_x_global)) % 360.0)
        phi_polar_deg = float((phi_apolar_deg + 180.0) % 360.0)
        mu_x = float(mu_x_global)
        mu_y = float(mu_y_global)

    wheel_points: List[ResidueWheelPoint] = []
    for i, aa in enumerate(canonical_sequence):
        pos_1 = i + 1
        ang_deg = angles_deg[i]
        ang_rad = angles_rad[i]
        ring_layer = i // 18
        radius = 1.0 + 0.22 * ring_layer + 0.008 * (i % 18)
        x_coord = float(radius * math.cos(ang_rad))
        y_coord = float(radius * math.sin(ang_rad))

        is_mod = pos_1 in non_nat_map
        mod_code = non_nat_map.get(pos_1, "")
        mod_name = nnaa_defs.get(mod_code, {}).get("name", mod_code) if is_mod else ""
        cat = nnaa_defs.get(mod_code, {}).get("category", AA_CATEGORY.get(aa, "polar_neutral")) if is_mod else AA_CATEGORY.get(aa, "polar_neutral")

        wheel_points.append(
            ResidueWheelPoint(
                index=pos_1,
                token=tokens[i],
                canonical_aa=aa,
                angle_deg=float(ang_deg),
                angle_rad=float(ang_rad),
                x=x_coord,
                y=y_coord,
                hydrophobicity=h_values[i],
                category=cat,
                delta_phi_polar_deg=_angular_distance_deg(ang_deg, phi_polar_deg),
                delta_phi_apolar_deg=_angular_distance_deg(ang_deg, phi_apolar_deg),
                is_locked=(pos_1 in locked_set),
                is_modified=is_mod,
                modification_name=mod_name,
            )
        )

    helix_frac = sum(1 for aa in canonical_sequence if aa in "VIYFWL") / length
    turn_frac = sum(1 for aa in canonical_sequence if aa in "NPGS") / length
    sheet_frac = sum(1 for aa in canonical_sequence if aa in "EMAL") / length

    n_mod = chem_info.n_term_mod if chem_info else None
    c_mod = chem_info.c_term_mod if chem_info else None
    helix_prop_pct = estimate_helix_propensity(
        canonical_sequence,
        n_term_mod=n_mod,
        c_term_mod=c_mod,
        non_natural_positions=non_nat_map,
    )
    conf_warnings = detect_conformational_warnings(canonical_sequence, non_natural_positions=non_nat_map)

    return HelicalVectorResult(
        angle_step_deg=angle_step_deg,
        mu_h=mu_h_mag,
        mu_h_global=mu_h_global,
        mu_h_window_size=eff_window,
        mu_x=mu_x,
        mu_y=mu_y,
        phi_apolar_deg=phi_apolar_deg,
        phi_polar_deg=phi_polar_deg,
        helix_propensity_pct=helix_prop_pct,
        sec_struct_helix_frac=float(helix_frac),
        sec_struct_turn_frac=float(turn_frac),
        sec_struct_sheet_frac=float(sheet_frac),
        conformational_warnings=conf_warnings,
        wheel_points=wheel_points,
    )


def compute_descriptors(
    canonical_sequence: str,
    chem_info: Optional[ChemicalModInfo] = None,
    monomer_dict: Optional[Dict[str, dict]] = None,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
) -> PhysicochemicalDescriptors:
    """
    Calcula todos los descriptores fisicoquímicos 1D/2D del Módulo 1 sobre la secuencia
    propagando modificaciones N/C-terminales y NNAAs en masa, carga (pH 7.4, 7.0 y 6.4),
    punto isoeléctrico, hidrofobicidad de Eisenberg y razón hidrofóbica.
    """
    seq = canonical_sequence.strip().upper()
    length = len(seq)
    if length == 0:
        return PhysicochemicalDescriptors()

    eff_n_term = n_term_mod if n_term_mod is not None else (chem_info.n_term_mod if chem_info else None)
    eff_c_term = c_term_mod if c_term_mod is not None else (chem_info.c_term_mod if chem_info else None)
    non_nat_map = (
        dict(non_natural_positions)
        if non_natural_positions is not None
        else (dict(chem_info.non_natural_positions) if chem_info else {})
    )

    term_defs = (monomer_dict or {}).get("terminal_modifications", {})
    nnaa_defs = (monomer_dict or {}).get("non_natural_monomers", {})

    # 1. Masa Molecular (Da)
    mw = sum(AA_RESIDUE_MASS.get(aa, 110.0) for aa in seq) + WATER_MASS
    if eff_n_term and eff_n_term in term_defs.get("n_term", {}):
        mw += float(term_defs["n_term"][eff_n_term].get("delta_mw", 0.0))
    if eff_c_term and eff_c_term in term_defs.get("c_term", {}):
        mw += float(term_defs["c_term"][eff_c_term].get("delta_mw", 0.0))
    for _, mod_code in non_nat_map.items():
        if mod_code in nnaa_defs:
            mw += float(nnaa_defs[mod_code].get("delta_mw_vs_canonical", 0.0))

    # 2. Carga neta exacta a pH 7.4 (sangre), pH 7.0 (referencia neutra) y pH 6.4 (microambiente tumoral)
    q_ph7_4 = calculate_net_charge(
        seq,
        ph=7.4,
        pka_scale=PKA_LEHNINGER,
        n_term_mod=eff_n_term,
        c_term_mod=eff_c_term,
        non_natural_positions=non_nat_map,
        monomer_dict=monomer_dict,
    )
    q_ph7_0 = calculate_net_charge(
        seq,
        ph=7.0,
        pka_scale=PKA_LEHNINGER,
        n_term_mod=eff_n_term,
        c_term_mod=eff_c_term,
        non_natural_positions=non_nat_map,
        monomer_dict=monomer_dict,
    )
    q_ph6_4 = calculate_net_charge(
        seq,
        ph=6.4,
        pka_scale=PKA_LEHNINGER,
        n_term_mod=eff_n_term,
        c_term_mod=eff_c_term,
        non_natural_positions=non_nat_map,
        monomer_dict=monomer_dict,
    )
    delta_q_tumor = q_ph6_4 - q_ph7_4
    charge_density = q_ph7_4 / length

    # 3. Punto Isoeléctrico (pI, escala EMBOSS con soporte de pKa para NNAAs)
    pi_val = calculate_isoelectric_point(
        seq,
        pka_scale=PKA_EMBOSS,
        n_term_mod=eff_n_term,
        c_term_mod=eff_c_term,
        non_natural_positions=non_nat_map,
        monomer_dict=monomer_dict,
    )

    # 4. Índice Alifático de Ikai (1980): X_A + 2.9 * X_V + 3.9 * (X_I + X_L)
    x_a = 100.0 * seq.count("A") / length
    x_v = 100.0 * seq.count("V") / length
    x_il = 100.0 * (seq.count("I") + seq.count("L")) / length
    aliphatic_index = float(x_a + 2.9 * x_v + 3.9 * x_il)

    # 5. GRAVY (Kyte-Doolittle) e Hidrofobicidad media de Eisenberg (ambos coherentes con NNAAs)
    _nnaa_kd_defaults: Dict[str, float] = {
        "Orn": -3.7,
        "Dab": -3.5,
        "Dap": -3.3,
        "Aib": 2.2,
        "Nle": 3.9,
        "Nva": 3.5,
        "Cha": 4.1,
        "Cit": -3.5,
        "Hyp": -2.5,
    }
    eis_vals: List[float] = []
    kd_vals: List[float] = []
    hydro_count = 0
    n_basic = 0
    n_acidic = 0
    n_polar = 0
    for i, aa in enumerate(seq):
        pos_1 = i + 1
        mod_code = non_nat_map.get(pos_1)
        if mod_code and mod_code in nnaa_defs:
            m_def = nnaa_defs[mod_code]
            eis_vals.append(float(m_def.get("eisenberg_hydrophobicity", EISENBERG_SCALE.get(aa, 0.0))))
            kd_vals.append(
                float(m_def.get("kyte_doolittle", _nnaa_kd_defaults.get(mod_code, KYTE_DOOLITTLE_SCALE.get(aa, 0.0))))
            )
            cat = m_def.get("category", AA_CATEGORY.get(aa, "polar_neutral"))
            if cat == "hydrophobic":
                hydro_count += 1
            elif cat == "basic":
                n_basic += 1
            elif cat == "acidic":
                n_acidic += 1
            else:
                n_polar += 1
        else:
            eis_vals.append(float(EISENBERG_SCALE.get(aa, 0.0)))
            kd_vals.append(float(KYTE_DOOLITTLE_SCALE.get(aa, 0.0)))
            if aa in HYDROPHOBIC_RESIDUES:
                hydro_count += 1
            if aa in ("K", "R", "H"):
                n_basic += 1
            elif aa in ("D", "E"):
                n_acidic += 1
            elif aa in ("S", "T", "N", "Q", "Y", "C", "G"):
                n_polar += 1

    gravy = float(sum(kd_vals) / length)
    hydrophobicity_eisenberg = float(sum(eis_vals) / length)

    # 6. Razón Hidrofóbica (proporción de A, C, F, I, L, M, V y NNAAs hidrofóbicos)
    hydrophobic_ratio = float(hydro_count / length)

    # 7. Índice de Boman (kcal/mol)
    boman_index = float(sum(BOMAN_SCALE.get(aa, 0.0) for aa in seq) / length)

    # 8. Índice de Inestabilidad (Guruprasad)
    instability_index = calculate_instability_index(seq)

    # 9. Aromaticidad (Lobry 1994: frecuencia relativa de F + W + Y)
    aromaticity = float(sum(seq.count(aa) for aa in ("F", "W", "Y")) / length)

    # 10. Flexibilidad conformacional media de Vihinen, Entropía de Shannon, Extinción Molar y Costo Energético
    flexibility_avg = float(sum(VIHINEN_FLEXIBILITY_SCALE.get(aa, 1.0) for aa in seq) / length)

    aa_counts = {aa: seq.count(aa) for aa in STANDARD_AAS}
    aa_frequencies = {aa: round(count / length, 4) for aa, count in aa_counts.items()}

    shannon_entropy = 0.0
    for count in aa_counts.values():
        if count > 0:
            p_i = count / length
            shannon_entropy -= p_i * math.log2(p_i)

    extinction_coeff_reduced = float(seq.count("Y") * 1490 + seq.count("W") * 5500)
    biosynthesis_energy_cost = float(sum(AKASHI_ENERGY_COST.get(aa, 20.0) for aa in seq) / length)

    # 11. Razón K/(K+R)
    n_kr = seq.count("K") + seq.count("R")
    k_to_r = float(seq.count("K") / n_kr) if n_kr > 0 else 0.0

    # 12. Vida media analítica (Cavaco et al.)
    half_life_min, non_polar_pct = calculate_cavaco_half_life(seq, pi_val)

    return PhysicochemicalDescriptors(
        length=length,
        mw=float(mw),
        pi=float(pi_val),
        net_charge_ph7_4=float(q_ph7_4),
        net_charge_ph7_0=float(q_ph7_0),
        net_charge_ph6_4=float(q_ph6_4),
        delta_charge_tumor_blood=float(delta_q_tumor),
        charge_density=float(charge_density),
        aliphatic_index=aliphatic_index,
        gravy=gravy,
        hydrophobicity_eisenberg=hydrophobicity_eisenberg,
        hydrophobic_ratio=hydrophobic_ratio,
        boman_index=boman_index,
        instability_index=instability_index,
        aromaticity=aromaticity,
        flexibility_avg=flexibility_avg,
        shannon_entropy=float(shannon_entropy),
        extinction_coeff_reduced=extinction_coeff_reduced,
        biosynthesis_energy_cost=biosynthesis_energy_cost,
        basic_fraction=float(n_basic / length),
        acidic_fraction=float(n_acidic / length),
        polar_neutral_fraction=float(n_polar / length),
        k_to_r_ratio=k_to_r,
        half_life_min=half_life_min,
        non_polar_pct=non_polar_pct,
        aa_counts=aa_counts,
        aa_frequencies=aa_frequencies,
    )


def enrich_peptide_record(
    record: PeptideRecord,
    monomer_dict: Optional[Dict[str, dict]] = None,
    preserve_experimental_functional: bool = True,
    use_experimental_reference: bool = False,
    filter_cfg: Optional[FilterConfig] = None,
) -> PeptideRecord:
    """
    Calcula y adjunta descriptores fisicoquímicos (M1), vector helicoidal,
    desarrollabilidad preclínica y predicción funcional (M2).
    Si `preserve_experimental_functional=True` y el registro ya trae valores
    experimentales (`is_experimental_ref=True`), conserva dichos valores en
    `experimental_reference` sin perder las métricas funcionales completas.
    """
    from src.functional_mod2 import evaluate_peptide_functional

    record.descriptors = compute_descriptors(
        record.canonical_sequence,
        chem_info=record.chem_info,
        monomer_dict=monomer_dict,
    )
    record.helical = compute_helical_vector(
        record.canonical_sequence,
        angle_step_deg=100.0,
        locked_positions=record.locked_positions,
        chem_info=record.chem_info,
        monomer_dict=monomer_dict,
    )
    record.developability = compute_developability(
        record.canonical_sequence,
        net_charge_ph7_4=record.descriptors.net_charge_ph7_4,
        hydrophobic_ratio=record.descriptors.hydrophobic_ratio,
        n_term_mod=record.chem_info.n_term_mod,
        non_natural_positions=record.chem_info.non_natural_positions,
    )
    has_d_aa = any(
        str(code).lower().startswith("d") and len(str(code)) == 2
        for code in (record.chem_info.non_natural_positions or {}).values()
    )
    existing_exp_snapshot: Optional[Dict[str, float]] = None
    if preserve_experimental_functional and record.functional.is_experimental_ref and record.functional.acp_score > 0:
        existing_exp_snapshot = {
            "acp_score": float(record.functional.acp_score),
            "amp_probability": float(record.functional.amp_probability),
            "toxicity_prob": float(record.functional.toxicity_prob),
            "hemolysis_prob": float(record.functional.hemolysis_prob),
            "hc50_um": float(record.functional.hc50_um),
        }

    record.functional = evaluate_peptide_functional(
        descriptors=record.descriptors,
        helical=record.helical,
        canonical_sequence=record.canonical_sequence,
        n_term_mod=record.chem_info.n_term_mod,
        c_term_mod=record.chem_info.c_term_mod,
        has_d_amino_acids=has_d_aa,
        non_natural_positions=record.chem_info.non_natural_positions,
        developability=record.developability,
        filter_cfg=filter_cfg,
        is_experimental_ref=record.functional.is_experimental_ref,
        use_experimental_reference=use_experimental_reference,
    )
    if existing_exp_snapshot is not None:
        record.functional.experimental_reference = existing_exp_snapshot
    return record


def records_to_dataframe(records: Sequence[PeptideRecord]) -> pd.DataFrame:
    """Convierte una secuencia de PeptideRecord en un DataFrame de Pandas."""
    if not records:
        return pd.DataFrame()
    return pd.DataFrame([r.to_flat_dict() for r in records])


# ============================================================================
# VISUALIZACIONES INTERACTIVAS EN PLOTLY (MÓDULO 1)
# ============================================================================


def plot_helical_wheel(
    record: PeptideRecord,
    polar_arc_half_width_deg: float = 70.0,
    title_prefix: str = "",
) -> "go.Figure":
    """
    Genera una proyección de rueda helicoidal interactiva en Plotly (100°/residuo) con:
    - Círculo guía del cilindro alfa-helicoidal y conexiones secuenciales (i -> i+1).
    - Arco sombreado del hemisferio polar (azul) y del hemisferio apolar (GRIS).
    - Flecha vectorial central del momento hidrofóbico de Eisenberg (mu_H) apuntando a phi_apolar.
    - Diferenciación cromática: Básicos (azul), Ácidos (rojo), Polares neutros (verde) e
      Hidrofóbicos/Apolares (GRIS).
    - Resaltado de posiciones bloqueadas manualmente y aminoácidos modificados.
    """
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar la rueda helicoidal.")

    hel = record.helical
    pts = hel.wheel_points
    fig = go.Figure()

    if not pts:
        fig.update_layout(title="Secuencia vacía")
        return fig

    # 1. Círculo base de la hélice alfa
    theta_circle = np.linspace(0, 2 * np.pi, 180)
    fig.add_trace(
        go.Scatter(
            x=np.cos(theta_circle),
            y=np.sin(theta_circle),
            mode="lines",
            line=dict(color="rgba(148, 163, 184, 0.45)", width=2, dash="dot"),
            name="Cilindro Hélice α",
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # 2. Arco indicador del hemisferio polar (Azul)
    arc_angles = np.radians(
        np.linspace(
            hel.phi_polar_deg - polar_arc_half_width_deg,
            hel.phi_polar_deg + polar_arc_half_width_deg,
            60,
        )
    )
    r_arc = 1.38
    fig.add_trace(
        go.Scatter(
            x=r_arc * np.cos(arc_angles),
            y=r_arc * np.sin(arc_angles),
            mode="lines",
            line=dict(color="rgba(37, 99, 235, 0.65)", width=6),
            name=f"Cara Polar ({hel.phi_polar_deg:.1f}° ± {polar_arc_half_width_deg:.0f}°)",
            hoverinfo="name",
        )
    )

    # Arco indicador del hemisferio apolar en GRIS (#64748B)
    apolar_arc_angles = np.radians(
        np.linspace(
            hel.phi_apolar_deg - polar_arc_half_width_deg,
            hel.phi_apolar_deg + polar_arc_half_width_deg,
            60,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=r_arc * np.cos(apolar_arc_angles),
            y=r_arc * np.sin(apolar_arc_angles),
            mode="lines",
            line=dict(color="rgba(100, 116, 139, 0.78)", width=7),
            name=f"Cara Apolar (Gris, {hel.phi_apolar_deg:.1f}° ± {polar_arc_half_width_deg:.0f}°)",
            hoverinfo="name",
        )
    )

    # 3. Conectores del esqueleto peptídico (i -> i+1)
    fig.add_trace(
        go.Scatter(
            x=[p.x for p in pts],
            y=[p.y for p in pts],
            mode="lines",
            line=dict(color="rgba(100, 116, 139, 0.40)", width=1.5),
            name="Esqueleto (i → i+1)",
            hoverinfo="skip",
        )
    )

    # 4. Flecha central del Vector de Momento Hidrofóbico de Eisenberg (mu_H)
    vec_scale = min(1.15, max(0.35, hel.mu_h * 1.15))
    vx = vec_scale * math.cos(math.radians(hel.phi_apolar_deg))
    vy = vec_scale * math.sin(math.radians(hel.phi_apolar_deg))

    fig.add_trace(
        go.Scatter(
            x=[0.0, vx],
            y=[0.0, vy],
            mode="lines+markers",
            line=dict(color="#475569", width=4),
            marker=dict(size=[6, 12], symbol=["circle", "arrow"], angleref="previous", color="#334155"),
            name=f"Vector μH = {hel.mu_h:.2f} (φ_apolar = {hel.phi_apolar_deg:.1f}°)",
            hovertemplate=(
                f"<b>Momento Hidrofóbico (μH):</b> {hel.mu_h:.3f}<br>"
                f"<b>μx:</b> {hel.mu_x:.3f} | <b>μy:</b> {hel.mu_y:.3f}<br>"
                f"<b>φ_apolar:</b> {hel.phi_apolar_deg:.1f}°<br>"
                f"<b>φ_polar:</b> {hel.phi_polar_deg:.1f}°<extra></extra>"
            ),
        )
    )

    # 5. Nodos de residuos agrupados por categoría fisicoquímica
    for cat_key, cat_label in CATEGORY_LABELS_ES.items():
        cat_pts = [p for p in pts if p.category == cat_key]
        if not cat_pts:
            continue

        labels = [
            f"🔒{p.token}{p.index}" if p.is_locked else f"{p.token}{p.index}"
            for p in cat_pts
        ]
        border_colors = ["#111827" if p.is_locked else "#FFFFFF" for p in cat_pts]
        border_widths = [3.5 if p.is_locked else 1.5 for p in cat_pts]
        hover_texts = [
            (
                f"<b>Posición {p.index}: {p.token}</b> (Canónico: {p.canonical_aa})<br>"
                f"Clase: {cat_label}<br>"
                f"Ángulo (δ_i): {p.angle_deg:.1f}°<br>"
                f"Δφ respecto al centro polar: {p.delta_phi_polar_deg:.1f}°<br>"
                f"Hidrofobicidad (Eisenberg): {p.hydrophobicity:+.2f}<br>"
                f"Estado: {'🔒 BLOQUEADO' if p.is_locked else 'Libre para mutación'}"
                + (f"<br>Modificación: {p.modification_name}" if p.is_modified else "")
            )
            for p in cat_pts
        ]

        fig.add_trace(
            go.Scatter(
                x=[p.x for p in cat_pts],
                y=[p.y for p in cat_pts],
                mode="markers+text",
                name=cat_label,
                text=labels,
                textposition="middle center",
                textfont=dict(color="#FFFFFF", size=11, family="Arial Black"),
                marker=dict(
                    size=34,
                    color=CATEGORY_COLORS[cat_key],
                    line=dict(color=border_colors, width=border_widths),
                ),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=hover_texts,
            )
        )

    title_str = (
        f"{title_prefix}{record.name} ({record.descriptors.length} aa) — "
        f"μH = {hel.mu_h:.2f} | Z = {record.descriptors.net_charge_ph7_4:+.2f} | "
        f"φ_apolar = {hel.phi_apolar_deg:.1f}° / φ_polar = {hel.phi_polar_deg:.1f}°"
    )
    fig.update_layout(
        title=dict(text=title_str, x=0.5, font=dict(size=14)),
        xaxis=dict(
            visible=False,
            range=[-1.65, 1.65],
            scaleanchor="y",
            scaleratio=1.0,
        ),
        yaxis=dict(visible=False, range=[-1.65, 1.65]),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        height=560,
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
    )
    return fig


def plot_chemical_space_2d(
    records: Sequence[PeptideRecord],
    x_col: str = "hydrophobic_ratio",
    y_col: str = "net_charge_ph7_4",
    color_col: str = "hc50_um",
    size_col: str = "mu_h",
    selected_ids: Optional[Sequence[str]] = None,
) -> "go.Figure":
    """
    Gráfico de dispersión 2D interactivo del espacio químico relacionando descriptores
    del Módulo 1 y métricas de actividad/seguridad. Resalta las secuencias en `selected_ids`.
    """
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para graficar el espacio químico 2D.")

    df = records_to_dataframe(records)
    fig = go.Figure()
    if df.empty:
        fig.update_layout(title="Sin péptidos en el pool activo")
        return fig

    sel_set = set(selected_ids or [])
    is_sel = df["id"].isin(sel_set).to_numpy()

    x_label = PLOTTABLE_DESCRIPTOR_LABELS.get(x_col, x_col)
    y_label = PLOTTABLE_DESCRIPTOR_LABELS.get(y_col, y_col)
    c_label = PLOTTABLE_DESCRIPTOR_LABELS.get(color_col, color_col)

    if size_col in df:
        raw_sz = np.abs(df[size_col].astype(float).to_numpy())
        sz_max = max(float(np.max(raw_sz)), 1e-6)
        sizes = np.clip((raw_sz / sz_max) * 22.0 + 10.0, 12.0, 32.0)
    else:
        sizes = np.full(len(df), 16.0)

    if sel_set:
        sizes = np.where(is_sel, sizes + 9.0, sizes)
        line_colors = ["#F59E0B" if s else "#1E293B" for s in is_sel]
        line_widths = [3.5 if s else 1.2 for s in is_sel]
        labels = [
            f"⭐ {n}" if s else ("" if len(df) > 15 else n)
            for n, s in zip(df["name"], is_sel, strict=False)
        ]
        opacities = [1.0 if s else 0.65 for s in is_sel]
    else:
        line_colors = "#1E293B"
        line_widths = 1.5
        if len(df) > 15:
            rank_col = "desirability_score" if "desirability_score" in df else "hc50_um"
            top5_idx = set(df[rank_col].astype(float).nlargest(5).index.tolist()) if rank_col in df else set()
            labels = [n if idx in top5_idx else "" for idx, n in zip(df.index, df["name"], strict=False)]
        else:
            labels = df["name"]
        opacities = 0.92

    fig.add_trace(
        go.Scatter(
            x=df[x_col],
            y=df[y_col],
            mode="markers+text",
            text=labels,
            hovertext=df["name"],
            textposition="top center",
            marker=dict(
                size=sizes,
                color=df[color_col] if color_col in df else "#2563EB",
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title=color_col),
                line=dict(color=line_colors, width=line_widths),
                opacity=opacities,
            ),
            customdata=df[
                [
                    "raw_sequence",
                    "length",
                    "mw",
                    "mu_h",
                    "boman_index",
                    "aliphatic_index",
                    "hc50_um",
                    "acp_score",
                    color_col,
                    "id",
                ]
            ].values,
            hovertemplate=(
                "<b>%{hovertext}</b><br>"
                f"{x_label}: %{{x:.2f}}<br>"
                f"{y_label}: %{{y:.2f}}<br>"
                f"{c_label}: %{{customdata[8]:.2f}}<br>"
                "Secuencia: %{customdata[0]}<br>"
                "Longitud: %{customdata[1]} aa | MW: %{customdata[2]:.2f} Da<br>"
                "μH: %{customdata[3]:.2f} | Boman: %{customdata[4]:.2f} | Alifático: %{customdata[5]:.2f}<br>"
                "HC50: %{customdata[6]:.1f} µM | Score ACP: %{customdata[7]:.2f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=f"Espacio Químico 2D: {y_col} vs. {x_col} (Color: {color_col})",
        xaxis_title=x_label,
        yaxis_title=y_label,
        template="plotly_white",
        height=490,
        clickmode="event+select",
    )
    return fig


def plot_response_surface_3d(
    records: Sequence[PeptideRecord],
    x_col: str = "aliphatic_index",
    y_col: str = "boman_index",
    z_col: str = "hc50_um",
    grid_res: int = 45,
    selected_ids: Optional[Sequence[str]] = None,
    height: int = 560,
) -> "go.Figure":
    """
    Genera una superficie topográfica 3D interpolada con scipy.interpolate.griddata
    y Plotly Surface relacionando dos descriptores fisicoquímicos (X, Y) contra un
    indicador funcional o biofísico (Z).
    """
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar la superficie 3D.")

    df = records_to_dataframe(records)
    fig = go.Figure()
    if df.empty:
        fig.update_layout(title="Sin datos para interpolar superficie 3D")
        return fig

    x_obs = df[x_col].astype(float).to_numpy()
    y_obs = df[y_col].astype(float).to_numpy()
    z_obs = df[z_col].astype(float).to_numpy()

    x_min, x_max = float(np.min(x_obs)), float(np.max(x_obs))
    y_min, y_max = float(np.min(y_obs)), float(np.max(y_obs))
    x_pad = max((x_max - x_min) * 0.18, 0.08)
    y_pad = max((y_max - y_min) * 0.18, 0.08)

    xi = np.linspace(x_min - x_pad, x_max + x_pad, grid_res)
    yi = np.linspace(y_min - y_pad, y_max + y_pad, grid_res)
    gx, gy = np.meshgrid(xi, yi)

    support_x = np.linspace(x_min - x_pad, x_max + x_pad, 6)
    support_y = np.linspace(y_min - y_pad, y_max + y_pad, 6)
    sx_grid, sy_grid = np.meshgrid(support_x, support_y)
    sx_flat, sy_flat = sx_grid.ravel(), sy_grid.ravel()

    scale_x = max(x_max - x_min, 1e-3)
    scale_y = max(y_max - y_min, 1e-3)
    sz_list: List[float] = []
    for sx, sy in zip(sx_flat, sy_flat, strict=False):
        d2 = ((x_obs - sx) / scale_x) ** 2 + ((y_obs - sy) / scale_y) ** 2 + 0.08
        weights = 1.0 / d2
        sz_list.append(float(np.sum(weights * z_obs) / np.sum(weights)))

    pts_x = np.concatenate([x_obs, sx_flat])
    pts_y = np.concatenate([y_obs, sy_flat])
    pts_z = np.concatenate([z_obs, np.array(sz_list)])

    gz = griddata((pts_x, pts_y), pts_z, (gx, gy), method="cubic")
    if np.isnan(gz).any():
        gz_lin = griddata((pts_x, pts_y), pts_z, (gx, gy), method="linear")
        gz_near = griddata((pts_x, pts_y), pts_z, (gx, gy), method="nearest")
        gz = np.where(np.isnan(gz), gz_lin, gz)
        gz = np.where(np.isnan(gz), gz_near, gz)

    fig.add_trace(
        go.Surface(
            x=gx,
            y=gy,
            z=gz,
            colorscale="Turbo",
            opacity=0.84,
            colorbar=dict(title=z_col, x=1.02),
            contours=dict(
                z=dict(show=True, usecolormap=True, highlightcolor="limegreen", project_z=True)
            ),
            name="Superficie Interpolada",
        )
    )

    sel_set = set(selected_ids or [])
    is_sel = df["id"].isin(sel_set).to_numpy()
    scatter3d_sizes = [13 if s else 8 for s in is_sel] if sel_set else 8
    scatter3d_colors = ["#F59E0B" if s else "#FFFFFF" for s in is_sel] if sel_set else "#FFFFFF"
    scatter3d_symbols = ["diamond" if s else "circle" for s in is_sel] if sel_set else "circle"
    scatter3d_labels = [f"⭐ {n}" if s else n for n, s in zip(df["name"], is_sel, strict=False)] if sel_set else df["name"]

    fig.add_trace(
        go.Scatter3d(
            x=x_obs,
            y=y_obs,
            z=z_obs,
            mode="markers+text",
            text=scatter3d_labels,
            textposition="top center",
            marker=dict(
                size=scatter3d_sizes,
                color=scatter3d_colors,
                symbol=scatter3d_symbols,
                line=dict(color="#0F172A", width=3),
            ),
            name="Péptidos en Pool",
            hovertemplate=(
                "<b>%{text}</b><br>"
                f"{x_col}: %{{x:.2f}}<br>"
                f"{y_col}: %{{y:.2f}}<br>"
                f"{z_col}: %{{z:.2f}}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=f"Superficie 3D: {z_col} = f({x_col}, {y_col})",
        scene=dict(
            xaxis_title=x_col,
            yaxis_title=y_col,
            zaxis_title=z_col,
            camera=dict(eye=dict(x=1.55, y=1.45, z=1.15)),
        ),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def plot_hierarchical_clustering(
    records: Sequence[PeptideRecord],
    feature_cols: Optional[Sequence[str]] = None,
    method: str = "ward",
    metric: str = "euclidean",
) -> "go.Figure":
    """
    Ejecuta clustering jerárquico aglomerativo (scipy.cluster.hierarchy) sobre la matriz
    de descriptores estandarizados (Z-score) y genera una figura interactiva acoplando el
    dendrograma superior con el mapa de calor anotado.
    """
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar el clustering jerárquico.")

    default_cols = (
        "mw",
        "net_charge_ph7_4",
        "pi",
        "mu_h",
        "hydrophobic_ratio",
        "aliphatic_index",
        "boman_index",
        "gravy",
        "instability_index",
        "half_life_min",
    )
    cols = list(feature_cols or default_cols)
    df = records_to_dataframe(records)

    if len(df) < 2:
        fig = go.Figure()
        fig.update_layout(title="Se requieren al menos 2 péptidos para el clustering jerárquico.")
        return fig

    names = df["name"].tolist()
    raw_mat = df[cols].astype(float).to_numpy()

    means = np.mean(raw_mat, axis=0)
    stds = np.std(raw_mat, axis=0)
    stds_safe = np.where(stds < 1e-8, 1.0, stds)
    z_mat = (raw_mat - means) / stds_safe

    dist_vec = pdist(z_mat, metric=metric)
    if np.allclose(dist_vec, 0.0):
        dist_vec = dist_vec + 1e-6
    link_method = method if (method != "ward" or metric == "euclidean") else "average"
    Z_link = linkage(dist_vec, method=link_method)
    dendro_info = dendrogram(Z_link, labels=names, no_plot=True)

    ordered_indices = dendro_info["leaves"]
    ordered_names = [names[i] for i in ordered_indices]
    ordered_z = z_mat[ordered_indices, :]
    ordered_raw = raw_mat[ordered_indices, :]

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.28, 0.72],
        vertical_spacing=0.03,
        shared_xaxes=False,
    )

    for icoord, dcoord in zip(dendro_info["icoord"], dendro_info["dcoord"], strict=False):
        x_mapped = [(x - 5.0) / 10.0 for x in icoord]
        fig.add_trace(
            go.Scatter(
                x=x_mapped,
                y=dcoord,
                mode="lines",
                line=dict(color="#334155", width=2),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    z_heatmap = ordered_z.T
    raw_heatmap = ordered_raw.T
    text_annot = [[f"{val:.2f}" for val in row] for row in raw_heatmap]

    fig.add_trace(
        go.Heatmap(
            z=z_heatmap,
            x=list(range(len(ordered_names))),
            y=cols,
            text=text_annot,
            texttemplate="%{text}",
            colorscale="RdBu_r",
            zmid=0.0,
            colorbar=dict(title="Z-score", len=0.70, y=0.35),
            hovertemplate=(
                "Péptido: %{customdata}<br>"
                "Descriptor: %{y}<br>"
                "Valor Real: %{text}<br>"
                "Z-score: %{z:.2f}<extra></extra>"
            ),
            customdata=[ordered_names for _ in cols],
        ),
        row=2,
        col=1,
    )

    x_range = [-0.5, len(ordered_names) - 0.5]
    fig.update_xaxes(
        range=x_range,
        showticklabels=False,
        showgrid=False,
        zeroline=False,
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text=f"Distancia ({link_method})", row=1, col=1)
    fig.update_xaxes(
        range=x_range,
        tickmode="array",
        tickvals=list(range(len(ordered_names))),
        ticktext=ordered_names,
        title_text="Péptidos Agrupados por Similitud Multidimensional",
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Descriptores M1", autorange="reversed", row=2, col=1)

    fig.update_layout(
        title=f"Clustering Jerárquico Aglomerativo + Clustermap Z-Score ({link_method.capitalize()}, {metric})",
        template="plotly_white",
        height=640,
        margin=dict(l=40, r=40, t=60, b=50),
    )
    return fig
