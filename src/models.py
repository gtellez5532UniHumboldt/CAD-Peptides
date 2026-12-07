"""
Esquemas de datos compartidos para PepDesign-Alpha (src/models.py).

Define las estructuras tipadas (dataclasses) para transferencia de objetos entre
los módulos desacoplados (Panel 0, Módulo 1, Módulo 2, Módulo 3 y Panel 4) y
para el estado cíclico en st.session_state["peptide_pool"].
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ResidueWheelPoint:
    """Representación geométrica y fisicoquímica de un residuo en la rueda helicoidal (100°/residuo)."""

    index: int  # Posición 1-based en la secuencia
    token: str  # Símbolo original (ej. 'K', '[Orn]', '[dK]')
    canonical_aa: str  # Equivalente canónico de 1 letra para cálculos de hélice
    angle_deg: float  # Ángulo en grados [0, 360)
    angle_rad: float  # Ángulo en radianes
    x: float  # Coordenada X en la proyección de rueda helicoidal
    y: float  # Coordenada Y en la proyección de rueda helicoidal
    hydrophobicity: float  # Valor en la escala de Eisenberg
    category: str  # 'basic', 'acidic', 'polar_neutral', 'hydrophobic'
    delta_phi_polar_deg: float  # Distancia angular mínima [0, 180] respecto a phi_polar
    delta_phi_apolar_deg: float  # Distancia angular mínima [0, 180] respecto a phi_apolar
    is_locked: bool = False  # Si la posición está bloqueada manualmente por el usuario
    is_modified: bool = False  # Si corresponde a un aminoácido no natural o D-aa
    modification_name: str = ""


@dataclass
class HelicalVectorResult:
    """Resultado del análisis vectorial de hélice alfa y momento hidrofóbico de Eisenberg."""

    angle_step_deg: float = 100.0  # 100 grados por residuo (3.6 residuos/vuelta)
    mu_h: float = 0.0  # Magnitud del momento hidrofóbico de Eisenberg (coherente con mu_x, mu_y)
    mu_h_global: float = 0.0  # Momento hidrofóbico global sobre toda la secuencia
    mu_h_window_size: int = 11  # Ventana usada para el momento hidrofóbico local (0 = global)
    mu_x: float = 0.0  # Componente vectorial X
    mu_y: float = 0.0  # Componente vectorial Y
    phi_apolar_deg: float = 0.0  # Ángulo del centro de la cara apolar [0, 360)
    phi_polar_deg: float = 180.0  # Ángulo del centro de la cara polar (phi_apolar + 180) % 360
    helix_propensity_pct: float = 0.0  # % propensión a hélice alfa (pyagadir / heurística biofísica)
    sec_struct_helix_frac: float = 0.0  # Fracción Biopython Helix [V, I, Y, F, W, L]
    sec_struct_turn_frac: float = 0.0  # Fracción Biopython Turn [N, P, G, S]
    sec_struct_sheet_frac: float = 0.0  # Fracción Biopython Sheet [E, M, A, L]
    conformational_warnings: List[str] = field(default_factory=list)
    wheel_points: List[ResidueWheelPoint] = field(default_factory=list)
    hydrophobic_moment_3d: Optional[float] = None
    helix_content_3d_pct: Optional[float] = None
    mean_plddt_3d: Optional[float] = None
    structure_3d_backend: str = ""
    structure_3d_is_fallback: Optional[bool] = None


@dataclass
class ChemicalModInfo:
    """Información sobre modificaciones químicas, NNAAs y descriptores atómicos (RDKit/pyPept)."""

    raw_input: str = ""
    input_format: str = "FASTA"  # 'FASTA', 'MOD_INLINE', 'BILN', 'HELM', 'SMILES'
    n_term_mod: Optional[str] = None  # Ej. 'Ac', 'For', 'Myr'
    c_term_mod: Optional[str] = None  # Ej. 'NH2', 'OMe'
    residue_tokens: List[str] = field(default_factory=list)
    non_natural_positions: Dict[int, str] = field(default_factory=dict)  # {pos_1based: token}
    smiles: str = ""
    biln: str = ""
    is_smiles_only: bool = False  # True si la entrada SMILES no pudo mapearse a esqueleto canónico
    modification_signature: str = ""  # Firma determinista de extremos + NNAAs para deduplicación
    rdkit_available: bool = False
    exact_mw_atomic: float = 0.0
    crippen_logp: float = 0.0
    crippen_mr: float = 0.0
    tpsa: float = 0.0
    fraction_csp3: float = 0.0


@dataclass
class DevelopabilityReport:
    """Evaluación preclínica determinista de proteólisis, agregación, solubilidad y síntesis SPPS."""

    trypsin_sites: int = 0
    chymotrypsin_sites: int = 0
    elastase_sites: int = 0
    pepsin_sites: int = 0
    total_unprotected_cleavage_sites: int = 0
    protected_cleavage_sites: int = 0
    proteolysis_density_per_10aa: float = 0.0
    proteolysis_protection_pct: float = 0.0
    cleavage_positions: Dict[str, List[int]] = field(default_factory=dict)
    aggregation_score: float = 0.0  # Promedio AGGRESCAN (a3v); >0 indica propensión agregante
    max_aggregation_window: float = 0.0  # Máximo en ventana deslizante de 5 aa (a4v)
    aggregation_hotspots: List[str] = field(default_factory=list)
    solubility_score: float = 0.5  # Solubilidad acuosa intrínseca normalizada [0, 1]
    spps_difficulty_score: float = 0.0  # Dificultad de síntesis SPPS [0 = fácil, 100 = crítica]
    spps_flags: List[str] = field(default_factory=list)
    conformational_warnings: List[str] = field(default_factory=list)
    developability_score: float = 0.5  # Puntaje compuesto [0, 1]
    developability_pass: bool = True
    summary_flags: List[str] = field(default_factory=list)


@dataclass
class PhysicochemicalDescriptors:
    """Descriptores fisicoquímicos 1D/2D globales ampliados del péptido (Módulo 1)."""

    length: int = 0
    mw: float = 0.0  # Masa molecular (Da)
    pi: float = 0.0  # Punto isoeléctrico (pI, EMBOSS)
    net_charge_ph7_4: float = 0.0  # Carga neta real a pH fisiológico sanguíneo (7.4)
    net_charge_ph7_0: float = 0.0  # Carga neta real a pH neutro (7.0, referencia literatura)
    net_charge_ph6_4: float = 0.0  # Carga neta en microambiente tumoral ácido (pH 6.4)
    delta_charge_tumor_blood: float = 0.0  # Ganancia de carga tumor vs. sangre: q(6.4) - q(7.4)
    charge_density: float = 0.0  # Carga neta (pH 7.4) / longitud
    aliphatic_index: float = 0.0  # Índice alifático de Ikai
    gravy: float = 0.0  # Grand Average of Hydropathy (Kyte-Doolittle)
    hydrophobicity_eisenberg: float = 0.0  # Hidrofobicidad media en escala de Eisenberg
    hydrophobic_ratio: float = 0.0  # Proporción de residuos hidrofóbicos (A, C, F, I, L, M, V)
    boman_index: float = 0.0  # Índice de Boman (kcal/mol)
    instability_index: float = 0.0  # Índice de inestabilidad de Guruprasad
    aromaticity: float = 0.0  # Aromaticidad de Lobry (F + W + Y) / L
    flexibility_avg: float = 0.0  # Flexibilidad conformacional media de Vihinen (Biopython)
    shannon_entropy: float = 0.0  # Entropía de secuencia de Shannon (bits, peptides.py)
    extinction_coeff_reduced: float = 0.0  # Coeficiente de extinción molar reducido (M^-1 cm^-1)
    biosynthesis_energy_cost: float = 0.0  # Costo energético medio de biosíntesis (~ATP/residuo, Akashi)
    basic_fraction: float = 0.0  # Fracción de residuos básicos/catiónicos (K + R + H) / L
    acidic_fraction: float = 0.0  # Fracción de residuos ácidos/aniónicos (D + E) / L
    polar_neutral_fraction: float = 0.0  # Fracción de residuos polares neutros (S,T,N,Q,Y,C,G) / L
    k_to_r_ratio: float = 0.0  # Fracción Lys / (Lys + Arg)
    half_life_min: float = 0.0  # Vida media analítica (ecuación de Cavaco, min)
    non_polar_pct: float = 0.0  # % residuos apolares (Cavaco)
    aa_counts: Dict[str, int] = field(default_factory=dict)
    aa_frequencies: Dict[str, float] = field(default_factory=dict)


@dataclass
class FunctionalPrediction:
    """Predicciones funcionales multimodelo (AMP y ACP redundantes), vida media y selectividad (Módulo 2)."""

    # Consenso y suite de predictores Anticancerígenos (ACP)
    acp_score: float = 0.0  # Puntaje integral anticancerígeno (escala 0 a 3)
    acp_ensemble_prob: float = 0.0  # Probabilidad consenso de los 5 modelos ACP (0 a 1)
    anticp2_prob: float = 0.0  # AntiCP 2.0 (Extra-Trees DPC/AAC + MERCI, 0 a 1)
    mlacp2_prob: float = 0.0  # MLACP 2.0 (Meta-modelo RF+SVM+CNN, 0 a 1)
    xdeep_acpep_prob: float = 0.0  # xDeep-AcPEP (CNN multitarea 6 tejidos tumorales, 0 a 1)
    acp_bc_prob: float = 0.0  # ACP-BC (Bi-LSTM + BERT + Química, 0 a 1)
    ennaact_prob: float = 0.0  # ENNAACT / ACPP (Red neuronal anfipática/CTD, 0 a 1)
    tissue_ic50_um: Dict[str, float] = field(default_factory=dict)  # IC50 predicho en 6 tejidos (xDeep-AcPEP)

    # Consenso y suite de predictores Antimicrobianos (AMP)
    amp_probability: float = 0.0  # PyAMPA probabilidad antimicrobiana principal (0 a 1)
    amp_ensemble_prob: float = 0.0  # Probabilidad consenso de los 5 modelos AMP (0 a 1)
    macrel_amp_prob: float = 0.0  # Macrel (RF 22 descriptores baja tasa FP, 0 a 1)
    ampeppy_prob: float = 0.0  # amPEPpy (RF sobre descriptores CTD, 0 a 1)
    campr4_prob: float = 0.0  # CAMPr4 (RF + SVM + ANN sobre firmas AMP, 0 a 1)
    dbaasp_pga_prob: float = 0.0  # DBAASP-PGA (Propensión antibacteriana general, 0 a 1)
    cpp_probability: float = 0.0  # Probabilidad de penetración celular CPP de PyAMPA (0 a 1)

    # Toxicidad, Hemólisis y Estabilidad
    toxicity_prob: float = 0.0  # Probabilidad de toxicidad ToxinPred 3.0 (0 a 1)
    hemolysis_prob: float = 0.0  # Probabilidad de hemólisis HemoPI 2.0 clasificación (0 a 1)
    tox_hemo_sum: float = 0.0  # Suma toxicidad + hemólisis (escala 0 a 2; criterio < 0.7)
    hc50_um: float = 0.0  # Concentración hemolítica 50% HemoPI 2.0 regresión (uM; criterio > 120)
    estimated_ic50_um: float = 15.0  # Concentración efectiva antitumoral/antimicrobiana estimada (uM)
    half_life_min: float = 0.0  # Vida media proteolítica analítica de Cavaco (min)
    selectivity_index: float = 0.0  # Índice de selectividad predicho (SI = HC50 / IC50_est)
    desirability_score: float = 0.0  # Deseabilidad compuesta de Derringer-Suich [0, 1]
    passes_exclusion_filters: bool = False
    is_experimental_ref: bool = False
    filter_reasons: List[str] = field(default_factory=list)
    merci_acp_motifs: List[str] = field(default_factory=list)
    merci_non_acp_motifs: List[str] = field(default_factory=list)
    strain_activities: Dict[str, float] = field(default_factory=dict)
    connector_backends: Dict[str, str] = field(default_factory=dict)
    prediction_source: str = "QSAR_Heuristic_Local"
    is_heuristic_fallback: bool = True
    anti_reward_hack_penalty: float = 0.0
    experimental_reference: Optional[Dict[str, Any]] = None
    # Fase 2: Incertidumbre calibrada (Conformal Prediction 90%) y Dominio de Aplicabilidad (AD)
    conformal_alpha: float = 0.10
    acp_ci_low: float = 0.0
    acp_ci_high: float = 3.0
    amp_ci_low: float = 0.0
    amp_ci_high: float = 1.0
    hc50_ci_low: float = 0.0
    hc50_ci_high: float = 420.0
    tox_ci_high: float = 1.0
    ad_distance: float = 0.0
    ad_status: str = "Not_Evaluated"  # 'In-Domain', 'Borderline', 'Out-of-Domain', 'Not_Evaluated'
    plm_model_id: str = ""
    conservative_desirability: float = 0.0
    # Fase 4 (Depuración multi-fidelidad y calibración por familia)
    channel_predictions: Dict[str, float] = field(default_factory=dict)
    estimated_mic_um: float = 15.0
    epistemic_disagreement: float = 0.0
    chemistry_gap_flags: List[str] = field(default_factory=list)
    calibrated_by_family_id: str = ""
    family_calibration_deltas: Dict[str, float] = field(default_factory=dict)
    prediction_snapshot_pre_wetlab: Optional[Dict[str, Any]] = None


@dataclass
class FilterConfig:
    """Reglas de exclusión configurables y plan de direccionamiento por actividad."""

    min_acp_score: float = 2.5  # Puntaje integral anticancerígeno > 2.5 (escala 0-3)
    min_amp_prob: float = 0.75  # Probabilidad consenso antimicrobiana mínima (escala 0-1)
    max_tox_hemo_sum: float = 0.7  # Suma prob. toxicidad + hemólisis < 0.7 (escala 0-2)
    min_hc50_um: float = 120.0  # HC50 predicha > 120 uM
    targeting_mode: str = "MIXED_DUAL"  # 'MIXED_DUAL', 'AMP_FOCUSED', 'ACP_FOCUSED'
    exclude_out_of_domain: bool = True  # Bloquear viabilidad cuando AD == 'Out-of-Domain'


@dataclass
class TruncationCandidate:
    """Candidato generado por el escáner de truncamiento racional por ventana deslizante."""

    subsequence: str
    raw_subsequence: str
    start_pos: int  # 1-based inclusive
    end_pos: int  # 1-based inclusive
    length: int
    mechanism_mode: str  # 'transmembrane_pore' (20-23 aa) o 'carpet_surface' (12-18 aa)
    mu_h: float
    net_charge_ph7_4: float
    hydrophobic_ratio: float
    aliphatic_index: float
    boman_index: float
    helix_propensity_pct: float
    flanking_anchor_score: float
    membrane_matching_score: float
    rationale: str


@dataclass
class DatabasePeptideEntry:
    """Registro de secuencia en la base de datos local (Módulo 3) con descriptores M1 precalculados."""

    db_id: str
    name: str
    sequence: str
    source_db: str  # 'DBAASP', 'APD3', 'CancerPPD', 'DRAMP', 'CAMPr4'
    activity_category: str  # 'Dual AMP+ACP', 'ACP', 'AMP', 'Hemolytic/Toxic'
    modification_signature: str = "CANONICAL"
    target_organisms: str = ""
    reported_mic_um: Optional[float] = None
    reported_ic50_um: Optional[float] = None
    reported_hc50_um: Optional[float] = None
    length: int = 0
    mw: float = 0.0
    net_charge_ph7_4: float = 0.0
    charge_density: float = 0.0
    pi: float = 0.0
    mu_h: float = 0.0
    phi_apolar_deg: float = 0.0
    phi_polar_deg: float = 180.0
    hydrophobic_ratio: float = 0.0
    aliphatic_index: float = 0.0
    boman_index: float = 0.0
    gravy: float = 0.0
    hydrophobicity_eisenberg: float = 0.0
    instability_index: float = 0.0
    aromaticity: float = 0.0
    flexibility_avg: float = 0.0
    shannon_entropy: float = 0.0
    helix_propensity_pct: float = 0.0
    half_life_min: float = 0.0


@dataclass
class NeighborHit:
    """Vecino cercano encontrado en la base de datos local por k-NN en descriptores y homología."""

    query_name: str
    db_id: str
    neighbor_name: str
    sequence: str
    source_db: str
    activity_category: str
    target_organisms: str
    descriptor_distance: float  # Distancia euclidiana en espacio Z-score de descriptores M1
    sequence_identity_pct: float  # % identidad por alineamiento global (Biopython / Needleman-Wunsch)
    levenshtein_distance: int  # Distancia de edición exacta
    mw: float
    net_charge_ph7_4: float
    mu_h: float
    hydrophobic_ratio: float
    aliphatic_index: float
    boman_index: float
    reported_mic_um: Optional[float] = None
    reported_ic50_um: Optional[float] = None
    reported_hc50_um: Optional[float] = None


@dataclass
class UnexploredHotspot:
    """Zona vacía o subexplorada del espacio químico detectada mediante UMAP / Kohonen SOM."""

    hotspot_id: str
    som_node: Tuple[int, int]
    proj_x: float
    proj_y: float
    occupancy_count: int
    potential_score: float
    target_descriptors: Dict[str, float]  # Coordenadas reales en espacio M1 (ej. carga, muH, HR, AI, Boman)
    nearest_known_peptides: List[str] = field(default_factory=list)
    rationale: str = ""


@dataclass
class MutantCandidate:
    """
    Candidato mutante generado en el Panel 4 (Motor A fisicoquímico o Motor B Infill NSGA-II).
    Contiene el PeptideRecord completo evaluado con M1 y M2, además de métricas diferenciales
    y de optimización multiobjetivo (Frente de Pareto).
    """

    record: PeptideRecord
    parent_id: str
    parent_name: str
    parent_sequence: str
    mutations: List[str] = field(default_factory=list)  # Ej. ['S5K', 'V12R']
    mutated_positions: List[int] = field(default_factory=list)  # Posiciones 1-based modificadas
    hamming_distance: int = 0  # Acotado estrictamente a 1 <= d_H <= 5
    engine_type: str = "MotorA_Physicochemical"  # 'MotorA_Physicochemical' o 'MotorB_Infill_NSGA2'
    intention_or_target: str = ""
    delta_charge: float = 0.0
    delta_mu_h: float = 0.0
    delta_hydrophobic_ratio: float = 0.0
    delta_acp_score: float = 0.0
    delta_hc50_um: float = 0.0
    delta_half_life_min: float = 0.0
    target_distance_xy: float = 0.0  # Distancia normalizada a (X*, Y*) en Motor B
    within_target_tolerance: bool = False
    pareto_rank: int = 1  # 1 = Frente de Pareto óptimo no dominado
    crowding_distance: float = 0.0
    is_knee_point: bool = False  # Punto rodilla óptimo del compromiso Pareto
    potency_score: float = 0.0  # Potencia terapéutica [0, 1] (ACP/AMP o LCB conformal)
    safety_score: float = 0.0  # Seguridad/estabilidad [0, 1] (HC50 + Tox/Hemo + t1/2)
    esm2_llr_delta: float = 0.0  # Suma de LLR evolutivo ESM-2 sobre posiciones mutadas
    rationale: str = ""



@dataclass
class PeptideRecord:
    """
    Registro maestro de un péptido en st.session_state['peptide_pool'].
    Mantiene trazabilidad completa de linaje (id, parent_id, generation, origin_module).
    """

    id: str
    name: str
    raw_sequence: str
    canonical_sequence: str
    parent_id: Optional[str] = None
    generation: int = 0
    origin_module: str = "Panel0_Ingest"
    locked_positions: List[int] = field(default_factory=list)  # 1-based, vacío por defecto
    chem_info: ChemicalModInfo = field(default_factory=ChemicalModInfo)
    descriptors: PhysicochemicalDescriptors = field(default_factory=PhysicochemicalDescriptors)
    helical: HelicalVectorResult = field(default_factory=HelicalVectorResult)
    functional: FunctionalPrediction = field(default_factory=FunctionalPrediction)
    developability: DevelopabilityReport = field(default_factory=DevelopabilityReport)
    notes: str = ""

    def to_flat_dict(self) -> Dict[str, Any]:
        """Convierte el registro en un diccionario plano apto para tablas Pandas y gráficos Plotly."""
        half_life_val = (
            self.functional.half_life_min
            if self.functional.half_life_min > 0.0
            else self.descriptors.half_life_min
        )
        return {
            "id": self.id,
            "name": self.name,
            "generation": f"Gen_{self.generation}",
            "generation_num": self.generation,
            "parent_id": self.parent_id or "-",
            "origin_module": self.origin_module,
            "raw_sequence": self.raw_sequence,
            "canonical_sequence": self.canonical_sequence,
            "length": self.descriptors.length,
            "mw": round(self.descriptors.mw, 2),
            "net_charge_ph7_4": round(self.descriptors.net_charge_ph7_4, 2),
            "net_charge_ph7_0": round(self.descriptors.net_charge_ph7_0, 2),
            "net_charge_ph6_4": round(self.descriptors.net_charge_ph6_4, 2),
            "delta_charge_tumor_blood": round(self.descriptors.delta_charge_tumor_blood, 2),
            "charge_density": round(self.descriptors.charge_density, 3),
            "pi": round(self.descriptors.pi, 2),
            "mu_h": round(self.helical.mu_h, 2),
            "mu_h_global": round(self.helical.mu_h_global, 2),
            "mu_x": round(self.helical.mu_x, 3),
            "mu_y": round(self.helical.mu_y, 3),
            "phi_apolar_deg": round(self.helical.phi_apolar_deg, 1),
            "phi_polar_deg": round(self.helical.phi_polar_deg, 1),
            "hydrophobicity_eisenberg": round(self.descriptors.hydrophobicity_eisenberg, 3),
            "hydrophobic_ratio": round(self.descriptors.hydrophobic_ratio, 2),
            "aliphatic_index": round(self.descriptors.aliphatic_index, 2),
            "boman_index": round(self.descriptors.boman_index, 2),
            "gravy": round(self.descriptors.gravy, 2),
            "instability_index": round(self.descriptors.instability_index, 2),
            "aromaticity": round(self.descriptors.aromaticity, 3),
            "flexibility_avg": round(self.descriptors.flexibility_avg, 3),
            "shannon_entropy": round(self.descriptors.shannon_entropy, 3),
            "extinction_coeff_reduced": round(self.descriptors.extinction_coeff_reduced, 0),
            "biosynthesis_energy_cost": round(self.descriptors.biosynthesis_energy_cost, 2),
            "basic_fraction": round(self.descriptors.basic_fraction, 3),
            "acidic_fraction": round(self.descriptors.acidic_fraction, 3),
            "polar_neutral_fraction": round(self.descriptors.polar_neutral_fraction, 3),
            "k_to_r_ratio": round(self.descriptors.k_to_r_ratio, 3),
            "non_polar_pct": round(self.descriptors.non_polar_pct, 2),
            "helix_propensity_pct": round(self.helical.helix_propensity_pct, 1),
            "hydrophobic_moment_3d": (
                round(self.helical.hydrophobic_moment_3d, 3)
                if self.helical.hydrophobic_moment_3d is not None
                else None
            ),
            "helix_content_3d_pct": (
                round(self.helical.helix_content_3d_pct, 1)
                if self.helical.helix_content_3d_pct is not None
                else None
            ),
            "mean_plddt_3d": (
                round(self.helical.mean_plddt_3d, 1)
                if self.helical.mean_plddt_3d is not None
                else None
            ),
            "structure_3d_backend": self.helical.structure_3d_backend or "",
            "sec_struct_helix_frac": round(self.helical.sec_struct_helix_frac, 3),
            "sec_struct_turn_frac": round(self.helical.sec_struct_turn_frac, 3),
            "sec_struct_sheet_frac": round(self.helical.sec_struct_sheet_frac, 3),
            "half_life_min": round(half_life_val, 2),
            "crippen_logp": round(self.chem_info.crippen_logp, 2),
            "crippen_mr": round(self.chem_info.crippen_mr, 2),
            "tpsa": round(self.chem_info.tpsa, 1),
            "fraction_csp3": round(self.chem_info.fraction_csp3, 3),
            "acp_score": round(self.functional.acp_score, 2),
            "acp_ensemble_prob": round(self.functional.acp_ensemble_prob, 3),
            "anticp2_prob": round(self.functional.anticp2_prob, 3),
            "mlacp2_prob": round(self.functional.mlacp2_prob, 3),
            "xdeep_acpep_prob": round(self.functional.xdeep_acpep_prob, 3),
            "acp_bc_prob": round(self.functional.acp_bc_prob, 3),
            "ennaact_prob": round(self.functional.ennaact_prob, 3),
            "amp_probability": round(self.functional.amp_probability, 3),
            "amp_ensemble_prob": round(self.functional.amp_ensemble_prob, 3),
            "macrel_amp_prob": round(self.functional.macrel_amp_prob, 3),
            "ampeppy_prob": round(self.functional.ampeppy_prob, 3),
            "campr4_prob": round(self.functional.campr4_prob, 3),
            "dbaasp_pga_prob": round(self.functional.dbaasp_pga_prob, 3),
            "cpp_probability": round(self.functional.cpp_probability, 3),
            "toxicity_prob": round(self.functional.toxicity_prob, 3),
            "hemolysis_prob": round(self.functional.hemolysis_prob, 3),
            "tox_hemo_sum": round(self.functional.tox_hemo_sum, 2),
            "hc50_um": round(self.functional.hc50_um, 1),
            "estimated_ic50_um": round(self.functional.estimated_ic50_um, 2),
            "selectivity_index": round(self.functional.selectivity_index, 2),
            "desirability_score": round(self.functional.desirability_score, 3),
            "passes_filters": self.functional.passes_exclusion_filters,
            "viability_status": (
                "✅ VIABLE" if self.functional.passes_exclusion_filters else "❌ EXCLUIDO"
            ),
            "filter_reasons": (
                "Cumple todos los criterios"
                if self.functional.passes_exclusion_filters
                else " | ".join(self.functional.filter_reasons)
            ),
            "merci_acp_motifs": (
                ", ".join(self.functional.merci_acp_motifs)
                if self.functional.merci_acp_motifs
                else "Ninguno"
            ),
            "n_term_mod": self.chem_info.n_term_mod or "Free (NH3+)",
            "c_term_mod": self.chem_info.c_term_mod or "Free (COO-)",
            "n_non_natural": len(self.chem_info.non_natural_positions),
            "trypsin_sites": self.developability.trypsin_sites,
            "total_cleavage_sites": self.developability.total_unprotected_cleavage_sites,
            "proteolysis_protection_pct": round(self.developability.proteolysis_protection_pct, 1),
            "aggregation_score": round(self.developability.aggregation_score, 3),
            "max_aggregation_window": round(self.developability.max_aggregation_window, 2),
            "solubility_score": round(self.developability.solubility_score, 3),
            "spps_difficulty_score": round(self.developability.spps_difficulty_score, 1),
            "developability_score": round(self.developability.developability_score, 3),
            "developability_pass": self.developability.developability_pass,
            "prediction_source": self.functional.prediction_source,
            "ad_status": self.functional.ad_status,
            "ad_distance": round(self.functional.ad_distance, 4),
            "acp_ci_low": round(self.functional.acp_ci_low, 2),
            "acp_ci_high": round(self.functional.acp_ci_high, 2),
            "hc50_ci_low": round(self.functional.hc50_ci_low, 1),
            "hc50_ci_high": round(self.functional.hc50_ci_high, 1),
            "conservative_desirability": round(self.functional.conservative_desirability, 3),
            "estimated_mic_um": round(self.functional.estimated_mic_um, 2),
            "epistemic_disagreement": round(self.functional.epistemic_disagreement, 3),
            "calibrated_by_family_id": self.functional.calibrated_by_family_id,
            "chemistry_gap_count": len(self.functional.chemistry_gap_flags),
            "locked_positions": (
                ",".join(map(str, sorted(self.locked_positions)))
                if self.locked_positions
                else "Ninguna"
            ),
            "notes": self.notes,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serializa el objeto completo a diccionario anidado."""
        return asdict(self)
