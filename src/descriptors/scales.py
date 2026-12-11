"""Escalas biofísicas validadas, matrices pKa/DIWV y etiquetas del Módulo 1."""

from __future__ import annotations

from typing import Dict, List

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

# Costo energético de biosíntesis celular por aminoácido (~equivalentes ATP, Akashi & Gojobori 2002)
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

HYDROPHOBIC_RESIDUES = frozenset({"A", "C", "F", "I", "L", "M", "V"})
CAVACO_NON_POLAR_RESIDUES = frozenset({"A", "C", "G", "I", "L", "M", "F", "P", "W", "Y", "V"})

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

CATEGORY_COLORS: Dict[str, str] = {
    "basic": "#2563EB",
    "acidic": "#DC2626",
    "polar_neutral": "#10B981",
    "hydrophobic": "#64748B",
}

CATEGORY_LABELS_ES: Dict[str, str] = {
    "basic": "Básico / Catiónico (+)",
    "acidic": "Ácido / Aniónico (-)",
    "polar_neutral": "Polar Neutro",
    "hydrophobic": "Hidrofóbico / Apolar (Gris)",
}

PLOTTABLE_DESCRIPTOR_LABELS: Dict[str, str] = {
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
    "hydrophobic_ratio": "💧 Razón Hidrofóbica (A,C,F,I,L,M,V / L)",
    "aliphatic_index": "💧 Índice Alifático de Ikai (Termoestabilidad)",
    "gravy": "💧 GRAVY — Hidropatía de Kyte-Doolittle",
    "hydrophobicity_eisenberg": "💧 Hidrofobicidad Media de Eisenberg",
    "boman_index": "🧲 Índice de Boman — Afinidad Proteica (kcal/mol)",
    "aromaticity": "🔬 Aromaticidad de Lobry (F+W+Y / L)",
    "polar_neutral_fraction": "💧 Fracción Polar Neutra (S,T,N,Q,Y,C,G)",
    "non_polar_pct": "💧 % Residuos No Polares (Cavaco)",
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
    "crippen_logp": "🧪 LogP Atómico Wildman-Crippen (RDKit)",
    "crippen_mr": "🧪 Refractividad Molar Wildman-Crippen (RDKit)",
    "tpsa": "🧪 Área de Superficie Polar Topológica TPSA (Å²)",
    "fraction_csp3": "🧪 Fracción de Carbonos Hibridados sp³ (Fsp³)",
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

HELIX_PROPENSITY_SCALE: Dict[str, float] = {
    "A": 1.42, "L": 1.21, "E": 1.51, "M": 1.45, "Q": 1.11,
    "K": 1.16, "R": 0.98, "H": 1.00, "V": 1.06, "I": 1.08,
    "W": 1.08, "F": 1.13, "Y": 0.69, "C": 0.70, "T": 0.83,
    "S": 0.77, "D": 1.01, "N": 0.67, "G": 0.57, "P": 0.57,
}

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

_NNAA_KD_DEFAULTS: Dict[str, float] = {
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
