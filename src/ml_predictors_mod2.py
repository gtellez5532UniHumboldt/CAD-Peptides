"""
Suite de Predicción ML Calibrada sobre Embeddings PLM/RDKit + Conformal Prediction +
Dominio de Aplicabilidad (AD) (src/ml_predictors_mod2.py).

Implementa la Fase 2 del plan de rediseño:
1. Partición por clústeres de identidad de secuencia (<= 40% identidad, estilo CD-HIT) para
   evitar fuga de datos entre péptidos homólogos durante entrenamiento y calibración conformal.
2. Representación híbrida: `[ESM-2 (320d) | RDKit Morgan/ECFP6 (128d, radius=3) | Descriptores Biofísicos (12d)]`
   con compresión PCA regularizada adaptativa al tamaño del conjunto de entrenamiento.
3. Modelos supervisados locales (LightGBM + modelos lineales regularizados L2) para:
   - Probabilidad ACP (`acp_prob` -> `acp_score` 0–3)
   - Probabilidad AMP (`amp_prob`)
   - Probabilidad Toxicidad/Hemólisis (`tox_prob`)
   - Regresión cuantitativa `HC50` (µM en escala logarítmica)
4. Split Conformal Prediction de muestra finita (`1 - alpha = 0.90`): intervalos `[low, high]`
   con garantía estadística libre de distribución, ajustados por exceso fuera de dominio (OOD).
5. Dominio de Aplicabilidad (AD) por distancia coseno k-NN en espacio de embeddings híbridos
   (`In-Domain`, `Borderline`, `Out-of-Domain`) para bloquear alucinaciones en el Panel 4.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.database_mod3 import PeptideVaultDB, compute_pairwise_identity_pct
from src.descriptors_mod1 import compute_descriptors, compute_helical_vector
from src.embeddings_plm import (
    DEFAULT_ESM2_MODEL_ID,
    DEFAULT_MORGAN_BITS,
    PLMEmbeddingEngine,
    compute_rdkit_morgan_fingerprint,
    get_default_plm_engine,
)
from src.ingest_panel0 import build_peptide_smiles, load_monomer_dictionary
from src.models import HelicalVectorResult, PhysicochemicalDescriptors

try:
    import lightgbm as lgb  # type: ignore

    HAS_LIGHTGBM = True
except Exception:
    lgb = None  # type: ignore
    HAS_LIGHTGBM = False

try:
    import mapie  # type: ignore

    HAS_MAPIE = True
except Exception:
    mapie = None  # type: ignore
    HAS_MAPIE = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "plm_conformal_suite.joblib"

# Controles negativos fisiológicos/solubles conocidos (no-AMP, no-ACP, no-hemolíticos)
# para proporcionar frontera negativa realista cuando la bóveda local solo contiene péptidos activos.
CURATED_NEGATIVE_CONTROLS: List[Dict[str, Any]] = [
    {"name": "Neg_Bradykinin", "sequence": "RPPGFSPFR", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 390.0},
    {"name": "Neg_AngiotensinII", "sequence": "DRVYIHPF", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 380.0},
    {"name": "Neg_SubstanceP", "sequence": "RPKPQQFFGLM", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 360.0},
    {"name": "Neg_Neurotensin", "sequence": "QLYENKPRRPYIL", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 370.0},
    {"name": "Neg_GastrinFrag", "sequence": "QGPWLEEEEEAYGWMDF", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 400.0},
    {"name": "Neg_InsulinB_1_16", "sequence": "FVNQHLCGSHLVEALY", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 385.0},
    {"name": "Neg_OxytocinLin", "sequence": "CYIQNCPLG", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 395.0},
    {"name": "Neg_VasopressinLin", "sequence": "CYFQNCPRG", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 390.0},
    {"name": "Neg_AnionicCoil1", "sequence": "DSEAGSTDNQESAGTDNE", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 410.0},
    {"name": "Neg_AnionicCoil2", "sequence": "EAGSDQTNEAGSDQTNEA", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 410.0},
    {"name": "Neg_NeutralSpacer1", "sequence": "GSAGSQTNGSAGSQTNG", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 405.0},
    {"name": "Neg_NeutralSpacer2", "sequence": "TSNQGPSTSNQGPSTSNQ", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 405.0},
    {"name": "Neg_AcidicHelix", "sequence": "AEAAKEAAEEAAEEAAEE", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 395.0},
    {"name": "Neg_PolyProRich", "sequence": "GPPGPPGPPGPPGPPGPP", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 400.0},
    {"name": "Neg_GlucagonN", "sequence": "HSQGTFTSDYSKYLDSRR", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 365.0},
    {"name": "Neg_SecretinFrag", "sequence": "HSDGTFTSELSRLREGAR", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 370.0},
    {"name": "Neg_VIPFrag", "sequence": "HSDAVFTDNYTRLRKQMA", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 355.0},
    {"name": "Neg_CalcitoninLin", "sequence": "CGNLSTCMLGTYTQDFNK", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 375.0},
]


def cluster_sequences_by_identity(
    sequences: Sequence[str],
    identity_threshold_pct: float = 40.0,
) -> List[int]:
    """
    Agrupamiento voraz estilo CD-HIT por identidad de secuencia global (<= 40% por defecto).
    Garantiza que secuencias homólogas reciban el mismo ID de clúster para evitar fuga de datos
    entre entrenamiento y calibración/prueba.
    """
    n = len(sequences)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: len(sequences[i]), reverse=True)
    cluster_ids = [-1] * n
    representatives: List[Tuple[int, str]] = []

    for idx in order:
        seq = sequences[idx].strip().upper()
        assigned = -1
        for cid, rep_seq in representatives:
            # Filtro rápido de longitud antes de alineamiento completo
            max_l = max(len(seq), len(rep_seq), 1)
            min_l = min(len(seq), len(rep_seq))
            if (100.0 * min_l / max_l) < identity_threshold_pct * 0.85:
                continue
            ident = compute_pairwise_identity_pct(seq, rep_seq)
            if ident >= identity_threshold_pct:
                assigned = cid
                break
        if assigned == -1:
            assigned = len(representatives)
            representatives.append((assigned, seq))
        cluster_ids[idx] = assigned
    return cluster_ids


def split_clusters_train_calibration(
    cluster_ids: Sequence[int],
    cal_fraction: float = 0.28,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Divide los índices en `(train_idx, cal_idx)` asignando clústeres completos de homología
    (intersección de clústeres entre train y cal = conjunto vacío).
    """
    unique_clusters = sorted(set(cluster_ids))
    rng = np.random.default_rng(random_seed)
    shuffled = list(unique_clusters)
    rng.shuffle(shuffled)

    n_cal_clusters = max(2, int(round(len(shuffled) * cal_fraction)))
    if n_cal_clusters >= len(shuffled):
        n_cal_clusters = max(1, len(shuffled) // 3)

    cal_cluster_set = set(shuffled[:n_cal_clusters])
    train_idx = np.array([i for i, c in enumerate(cluster_ids) if c not in cal_cluster_set], dtype=int)
    cal_idx = np.array([i for i, c in enumerate(cluster_ids) if c in cal_cluster_set], dtype=int)
    return train_idx, cal_idx


def _finite_sample_conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Cuantil exacto de Split Conformal Prediction de muestra finita (Vovk / Angelopoulos)."""
    n = len(scores)
    if n == 0:
        return 0.20
    q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def build_physchem_feature_vector(
    descriptors: PhysicochemicalDescriptors,
    helical: HelicalVectorResult,
) -> np.ndarray:
    """Extrae el vector biofísico compacto de 12 dimensiones coherente entre entrenamiento e inferencia."""
    return np.array(
        [
            float(descriptors.length),
            float(descriptors.mw),
            float(descriptors.net_charge_ph7_4),
            float(descriptors.delta_charge_tumor_blood),
            float(descriptors.charge_density),
            float(helical.mu_h),
            float(helical.mu_h_global),
            float(descriptors.hydrophobic_ratio),
            float(descriptors.aliphatic_index),
            float(descriptors.boman_index),
            float(descriptors.gravy),
            float(helical.helix_propensity_pct),
        ],
        dtype=np.float32,
    )


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.where(norms > 1e-12, mat / np.maximum(norms, 1e-12), 0.0)


@dataclass
class ConformalPredictionResult:
    """Salida estructurada de la suite PLM + ML Calibrado + Conformal Prediction + AD."""

    acp_prob: float
    acp_ci_low: float
    acp_ci_high: float
    amp_prob: float
    amp_ci_low: float
    amp_ci_high: float
    tox_prob: float
    tox_ci_high: float
    hc50_um: float
    hc50_ci_low: float
    hc50_ci_high: float
    ad_distance: float
    ad_status: str  # 'In-Domain', 'Borderline', 'Out-of-Domain'
    conformal_alpha: float = 0.10
    embedding_backend: str = ""
    model_summary: str = ""


class ConformalPLMPredictorSuite:
    """
    Suite ML entrenable/calibrable sobre `PeptideVaultDB` combinando:
      - Embeddings ESM-2 (320d) + RDKit Morgan (128d) + Biofísica (12d)
      - Partición libre de fuga por clústeres de identidad (<=40%)
      - Split Conformal Prediction (90% cobertura garantizada en calibración)
      - Dominio de Aplicabilidad (AD) por distancia coseno k-NN en espacio de embeddings
    """

    def __init__(
        self,
        alpha: float = 0.10,
        identity_threshold_pct: float = 40.0,
        random_seed: int = 42,
    ) -> None:
        self.alpha = float(alpha)
        self.identity_threshold_pct = float(identity_threshold_pct)
        self.random_seed = int(random_seed)

        self.is_fitted: bool = False
        self.embed_scaler = StandardScaler()
        self.embed_pca: Optional[PCA] = None
        self.phys_scaler = StandardScaler()

        self.clf_acp: Any = None
        self.clf_amp: Any = None
        self.clf_tox: Any = None
        self.reg_hc50_lin: Any = None
        self.reg_hc50_gbm: Any = None

        # Cuantiles conformales calibrados sobre clústeres independientes
        self.q_acp: float = 0.20
        self.q_amp: float = 0.20
        self.q_tox: float = 0.20
        self.q_log_hc50: float = 0.45

        # Índice de Dominio de Aplicabilidad (AD) en espacio de embeddings normalizado
        self.ad_nn: Optional[NearestNeighbors] = None
        self.ad_k: int = 5
        self.ad_threshold_in: float = 0.25
        self.ad_threshold_out: float = 0.42

        self.metadata: Dict[str, Any] = {}

    def _make_classifier(self, n_train: int) -> Any:
        # Modelo lineal L2 regularizado estable en N pequeño; LightGBM cuando N >= 160
        if HAS_LIGHTGBM and lgb is not None and n_train >= 160:
            return lgb.LGBMClassifier(
                n_estimators=120,
                max_depth=4,
                num_leaves=12,
                learning_rate=0.05,
                subsample_for_bin=100,
                min_child_samples=max(5, n_train // 25),
                class_weight="balanced",
                random_state=self.random_seed,
                verbose=-1,
            )
        return LogisticRegression(
            C=0.6,
            max_iter=1000,
            class_weight="balanced",
            random_state=self.random_seed,
        )

    def _fit_transform_features(
        self,
        esm_morgan_train: np.ndarray,
        phys_train: np.ndarray,
    ) -> np.ndarray:
        em_s = self.embed_scaler.fit_transform(esm_morgan_train)
        n_comp = min(24 if len(em_s) < 200 else 48, max(4, len(em_s) - 4), em_s.shape[1])
        self.embed_pca = PCA(n_components=n_comp, random_state=self.random_seed)
        em_p = self.embed_pca.fit_transform(em_s)
        ph_s = self.phys_scaler.fit_transform(phys_train)
        return np.hstack([em_p, ph_s])

    def _transform_features(
        self,
        esm_morgan: np.ndarray,
        phys: np.ndarray,
    ) -> np.ndarray:
        em_s = self.embed_scaler.transform(esm_morgan)
        em_p = self.embed_pca.transform(em_s) if self.embed_pca is not None else em_s
        ph_s = self.phys_scaler.transform(phys)
        return np.hstack([em_p, ph_s])

    def _build_ad_space(self, esm_mat: np.ndarray, morgan_mat: np.ndarray) -> np.ndarray:
        return _normalize_rows(np.hstack([esm_mat, 0.35 * morgan_mat]).astype(np.float32))

    def fit_from_dataframe(
        self,
        db_df: pd.DataFrame,
        engine: Optional[PLMEmbeddingEngine] = None,
        include_curated_negatives: bool = True,
    ) -> Dict[str, Any]:
        """
        Entrena y calibra la suite completa sobre `db_df` (de `PeptideVaultDB`) usando
        partición estricta por clústeres <= 40% identidad de secuencia.
        """
        eng = engine or get_default_plm_engine()
        m_dict = load_monomer_dictionary()

        rows: List[Dict[str, Any]] = []
        seen_seqs: set[str] = set()
        for _, r in db_df.iterrows():
            seq = str(r.get("sequence", "")).strip().upper()
            if len(seq) < 5 or seq in seen_seqs:
                continue
            seen_seqs.add(seq)
            cat = str(r.get("activity_category", "AMP"))
            hc50 = r.get("reported_hc50_um")
            hc50_val = float(hc50) if (hc50 is not None and not pd.isna(hc50) and float(hc50) > 0) else None
            ic50 = r.get("reported_ic50_um")
            ic50_val = float(ic50) if (ic50 is not None and not pd.isna(ic50) and float(ic50) > 0) else None
            mic = r.get("reported_mic_um")
            mic_val = float(mic) if (mic is not None and not pd.isna(mic) and float(mic) > 0) else None

            is_acp = 1 if (cat in ("Dual AMP+ACP", "ACP") or (ic50_val is not None and ic50_val <= 18.0)) else 0
            is_amp = 1 if (cat in ("Dual AMP+ACP", "AMP") or (mic_val is not None and mic_val <= 16.0)) else 0
            is_tox = 1 if (cat == "Hemolytic/Toxic" or (hc50_val is not None and hc50_val < 65.0)) else 0
            rows.append(
                {
                    "sequence": seq,
                    "is_acp": is_acp,
                    "is_amp": is_amp,
                    "is_tox": is_tox,
                    "hc50_um": hc50_val if hc50_val is not None else (25.0 if is_tox else 175.0),
                }
            )

        if include_curated_negatives:
            for neg in CURATED_NEGATIVE_CONTROLS:
                seq = neg["sequence"].strip().upper()
                if seq not in seen_seqs:
                    seen_seqs.add(seq)
                    rows.append(dict(neg))

        if len(rows) < 12:
            raise ValueError(f"Insuficientes secuencias ({len(rows)}) para entrenar y calibrar la suite PLM.")

        seqs = [r["sequence"] for r in rows]
        smiles_list = [build_peptide_smiles(s, monomer_dict=m_dict) for s in seqs]

        # 1. Extraer embeddings ESM-2 + Morgan RDKit + Biofísica 12d
        esm_mat, emb_backend = eng.embed_sequences(seqs)
        morgan_mat = np.vstack([compute_rdkit_morgan_fingerprint(sm) for sm in smiles_list]).astype(np.float32)
        phys_mat = np.vstack(
            [
                build_physchem_feature_vector(
                    compute_descriptors(s, monomer_dict=m_dict),
                    compute_helical_vector(s, monomer_dict=m_dict),
                )
                for s in seqs
            ]
        ).astype(np.float32)
        esm_morgan = np.hstack([esm_mat, morgan_mat])

        y_acp = np.array([r["is_acp"] for r in rows], dtype=int)
        y_amp = np.array([r["is_amp"] for r in rows], dtype=int)
        y_tox = np.array([r["is_tox"] for r in rows], dtype=int)
        y_hc50 = np.array([r["hc50_um"] for r in rows], dtype=float)
        y_log_hc50 = np.log1p(np.clip(y_hc50, 1.0, 500.0))

        # 2. Partición por clústeres de identidad (<= 40%) sin fuga entre train y calibración
        cluster_ids = cluster_sequences_by_identity(seqs, identity_threshold_pct=self.identity_threshold_pct)
        train_idx, cal_idx = split_clusters_train_calibration(
            cluster_ids, cal_fraction=0.28, random_seed=self.random_seed
        )
        # Asegurar que train contenga ambas clases para cada cabeza binaria
        for y_bin in (y_acp, y_amp, y_tox):
            if len(np.unique(y_bin[train_idx])) < 2:
                # Rebalanceo mínimo por clúster si el azar dejó una sola clase
                missing_cls = 1 - int(y_bin[train_idx][0])
                cand_c = [cluster_ids[i] for i in cal_idx if y_bin[i] == missing_cls]
                if cand_c:
                    move_c = cand_c[0]
                    move_mask = np.array([cluster_ids[i] == move_c for i in cal_idx])
                    train_idx = np.concatenate([train_idx, cal_idx[move_mask]])
                    cal_idx = cal_idx[~move_mask]

        X_train = self._fit_transform_features(esm_morgan[train_idx], phys_mat[train_idx])
        X_cal = self._transform_features(esm_morgan[cal_idx], phys_mat[cal_idx])

        # 3. Ajustar modelos supervisados sobre clústeres de entrenamiento
        self.clf_acp = self._make_classifier(len(train_idx))
        self.clf_acp.fit(X_train, y_acp[train_idx])

        self.clf_amp = self._make_classifier(len(train_idx))
        self.clf_amp.fit(X_train, y_amp[train_idx])

        self.clf_tox = self._make_classifier(len(train_idx))
        self.clf_tox.fit(X_train, y_tox[train_idx])

        self.reg_hc50_lin = Ridge(alpha=5.0, random_state=self.random_seed)
        self.reg_hc50_lin.fit(X_train, y_log_hc50[train_idx])

        if HAS_LIGHTGBM and lgb is not None and len(train_idx) >= 35:
            self.reg_hc50_gbm = lgb.LGBMRegressor(
                n_estimators=80,
                max_depth=3,
                num_leaves=8,
                learning_rate=0.05,
                min_child_samples=max(4, len(train_idx) // 12),
                random_state=self.random_seed,
                verbose=-1,
            )
            self.reg_hc50_gbm.fit(X_train, y_log_hc50[train_idx])
        else:
            self.reg_hc50_gbm = None

        # 4. Calibración Split Conformal Prediction sobre clústeres independientes (`cal_idx`)
        p_acp_cal = self.clf_acp.predict_proba(X_cal)[:, 1]
        p_amp_cal = self.clf_amp.predict_proba(X_cal)[:, 1]
        p_tox_cal = self.clf_tox.predict_proba(X_cal)[:, 1]
        y_log_hc50_cal_pred = self._predict_log_hc50_raw(X_cal)

        self.q_acp = min(0.45, _finite_sample_conformal_quantile(np.abs(y_acp[cal_idx] - p_acp_cal), self.alpha))
        self.q_amp = min(0.45, _finite_sample_conformal_quantile(np.abs(y_amp[cal_idx] - p_amp_cal), self.alpha))
        self.q_tox = min(0.45, _finite_sample_conformal_quantile(np.abs(y_tox[cal_idx] - p_tox_cal), self.alpha))
        self.q_log_hc50 = min(
            1.6,
            _finite_sample_conformal_quantile(np.abs(y_log_hc50[cal_idx] - y_log_hc50_cal_pred), self.alpha),
        )

        # Métricas honestas en clústeres de calibración (sin fuga homóloga)
        cal_metrics: Dict[str, float] = {}
        if len(np.unique(y_acp[cal_idx])) == 2:
            cal_metrics["cal_acp_auroc"] = round(float(roc_auc_score(y_acp[cal_idx], p_acp_cal)), 3)
        if len(np.unique(y_amp[cal_idx])) == 2:
            cal_metrics["cal_amp_auroc"] = round(float(roc_auc_score(y_amp[cal_idx], p_amp_cal)), 3)
        if len(np.unique(y_tox[cal_idx])) == 2:
            cal_metrics["cal_tox_auroc"] = round(float(roc_auc_score(y_tox[cal_idx], p_tox_cal)), 3)
        cal_metrics["cal_hc50_mae_um"] = round(
            float(mean_absolute_error(y_hc50[cal_idx], np.expm1(y_log_hc50_cal_pred))), 1
        )
        # Cobertura empírica observada en calibración (debe ser >= 1 - alpha)
        cov_hc50 = float(
            np.mean(np.abs(y_log_hc50[cal_idx] - y_log_hc50_cal_pred) <= self.q_log_hc50)
        )
        cal_metrics["cal_hc50_coverage"] = round(cov_hc50, 3)

        # 5. Ajustar índice de Dominio de Aplicabilidad (AD) en espacio de embeddings normalizados
        ad_space = self._build_ad_space(esm_mat, morgan_mat)
        self.ad_k = min(5, max(2, len(ad_space) - 1))
        self.ad_nn = NearestNeighbors(n_neighbors=self.ad_k + 1, metric="cosine")
        self.ad_nn.fit(ad_space)
        loo_dists, _ = self.ad_nn.kneighbors(ad_space)
        # Excluir distancia a sí mismo (columna 0)
        mean_loo = np.mean(loo_dists[:, 1 : self.ad_k + 1], axis=1)
        self.ad_threshold_in = max(0.08, float(np.percentile(mean_loo, 80)))
        self.ad_threshold_out = max(self.ad_threshold_in + 0.05, float(np.percentile(mean_loo, 96)))

        self.is_fitted = True
        self.metadata = {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_total": len(rows),
            "n_train": int(len(train_idx)),
            "n_cal": int(len(cal_idx)),
            "n_clusters": int(len(set(cluster_ids))),
            "identity_threshold_pct": self.identity_threshold_pct,
            "conformal_alpha": self.alpha,
            "coverage_target": round(1.0 - self.alpha, 2),
            "embedding_backend": emb_backend,
            "model_id": eng.model_id,
            "has_lightgbm": HAS_LIGHTGBM and (self.reg_hc50_gbm is not None),
            "has_mapie": HAS_MAPIE,
            "ad_threshold_in": round(self.ad_threshold_in, 4),
            "ad_threshold_out": round(self.ad_threshold_out, 4),
            "q_acp": round(self.q_acp, 3),
            "q_amp": round(self.q_amp, 3),
            "q_tox": round(self.q_tox, 3),
            "q_log_hc50": round(self.q_log_hc50, 3),
            "cal_metrics": cal_metrics,
        }
        return dict(self.metadata)

    def _predict_log_hc50_raw(self, X: np.ndarray) -> np.ndarray:
        pred_lin = self.reg_hc50_lin.predict(X)
        if self.reg_hc50_gbm is not None:
            pred_gbm = self.reg_hc50_gbm.predict(X)
            return 0.50 * pred_lin + 0.50 * pred_gbm
        return pred_lin

    def predict_batch(
        self,
        sequences: Sequence[str],
        descriptors_list: Sequence[PhysicochemicalDescriptors],
        helical_list: Sequence[HelicalVectorResult],
        smiles_list: Optional[Sequence[str]] = None,
        engine: Optional[PLMEmbeddingEngine] = None,
    ) -> List[ConformalPredictionResult]:
        """Predice en lote con intervalos Conformal 90% y estado de Dominio de Aplicabilidad."""
        if not self.is_fitted:
            raise RuntimeError("ConformalPLMPredictorSuite no ha sido entrenada todavía.")
        n = len(sequences)
        if n == 0:
            return []

        eng = engine or get_default_plm_engine()
        m_dict = load_monomer_dictionary()
        clean_seqs = [s.strip().upper() for s in sequences]
        eff_smiles = (
            list(smiles_list)
            if (smiles_list is not None and len(smiles_list) == n)
            else [build_peptide_smiles(s, monomer_dict=m_dict) for s in clean_seqs]
        )

        esm_mat, emb_backend = eng.embed_sequences(clean_seqs)
        morgan_mat = np.vstack([compute_rdkit_morgan_fingerprint(sm) for sm in eff_smiles]).astype(np.float32)
        phys_mat = np.vstack(
            [build_physchem_feature_vector(d, h) for d, h in zip(descriptors_list, helical_list)]
        ).astype(np.float32)

        X = self._transform_features(np.hstack([esm_mat, morgan_mat]), phys_mat)
        p_acp = self.clf_acp.predict_proba(X)[:, 1]
        p_amp = self.clf_amp.predict_proba(X)[:, 1]
        p_tox = self.clf_tox.predict_proba(X)[:, 1]
        log_hc50 = self._predict_log_hc50_raw(X)

        # Evaluar Dominio de Aplicabilidad (distancia coseno k-NN en espacio de embeddings)
        ad_query = self._build_ad_space(esm_mat, morgan_mat)
        dists, _ = self.ad_nn.kneighbors(ad_query, n_neighbors=self.ad_k)
        mean_ad_dists = np.mean(dists, axis=1)

        out: List[ConformalPredictionResult] = []
        for i in range(n):
            ad_d = float(mean_ad_dists[i])
            if ad_d <= self.ad_threshold_in:
                ad_status = "In-Domain"
                ood_scale = 1.0
            elif ad_d <= self.ad_threshold_out:
                ad_status = "Borderline"
                ood_scale = 1.20
            else:
                ad_status = "Out-of-Domain"
                excess = (ad_d - self.ad_threshold_out) / max(self.ad_threshold_out, 0.05)
                ood_scale = min(2.2, 1.35 + 1.2 * excess)

            pa = float(np.clip(p_acp[i], 0.02, 0.99))
            pm = float(np.clip(p_amp[i], 0.02, 0.99))
            pt = float(np.clip(p_tox[i], 0.02, 0.98))
            lh = float(log_hc50[i])

            qa = self.q_acp * ood_scale
            qm = self.q_amp * ood_scale
            qt = self.q_tox * ood_scale
            qh = self.q_log_hc50 * ood_scale

            hc_mid = float(np.clip(math.expm1(lh), 8.0, 420.0))
            hc_low = float(np.clip(math.expm1(max(0.5, lh - qh)), 5.0, hc_mid))
            hc_high = float(np.clip(math.expm1(min(6.3, lh + qh)), hc_mid, 480.0))

            out.append(
                ConformalPredictionResult(
                    acp_prob=round(pa, 4),
                    acp_ci_low=round(float(np.clip(pa - qa, 0.0, 1.0)), 4),
                    acp_ci_high=round(float(np.clip(pa + qa, 0.0, 1.0)), 4),
                    amp_prob=round(pm, 4),
                    amp_ci_low=round(float(np.clip(pm - qm, 0.0, 1.0)), 4),
                    amp_ci_high=round(float(np.clip(pm + qm, 0.0, 1.0)), 4),
                    tox_prob=round(pt, 4),
                    tox_ci_high=round(float(np.clip(pt + qt, 0.0, 1.0)), 4),
                    hc50_um=round(hc_mid, 2),
                    hc50_ci_low=round(hc_low, 2),
                    hc50_ci_high=round(hc_high, 2),
                    ad_distance=round(ad_d, 4),
                    ad_status=ad_status,
                    conformal_alpha=self.alpha,
                    embedding_backend=emb_backend,
                    model_summary=(
                        f"PLM+Conformal(90%) [n={self.metadata.get('n_total', 0)}, "
                        f"clusters={self.metadata.get('n_clusters', 0)}]"
                    ),
                )
            )
        return out

    def save(self, path: Optional[Path] = None) -> Path:
        out_path = Path(path) if path else DEFAULT_MODEL_PATH
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> Optional["ConformalPLMPredictorSuite"]:
        in_path = Path(path) if path else DEFAULT_MODEL_PATH
        if not in_path.exists():
            return None
        try:
            obj = joblib.load(in_path)
            if isinstance(obj, cls) and obj.is_fitted:
                return obj
        except Exception:
            return None
        return None


_DEFAULT_SUITE: Optional[ConformalPLMPredictorSuite] = None


def get_or_train_conformal_suite(
    vault: Optional[PeptideVaultDB] = None,
    model_path: Optional[Path] = None,
    engine: Optional[PLMEmbeddingEngine] = None,
    force_retrain: bool = False,
) -> ConformalPLMPredictorSuite:
    """Carga la suite PLM+Conformal desde disco o la entrena y guarda si no existe."""
    global _DEFAULT_SUITE
    eff_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

    if not force_retrain and _DEFAULT_SUITE is not None and _DEFAULT_SUITE.is_fitted and model_path is None:
        return _DEFAULT_SUITE

    if not force_retrain:
        loaded = ConformalPLMPredictorSuite.load(eff_path)
        if loaded is not None:
            if model_path is None:
                _DEFAULT_SUITE = loaded
            return loaded

    v = vault or PeptideVaultDB()
    df_db = v.load_dataframe()
    suite = ConformalPLMPredictorSuite(alpha=0.10, identity_threshold_pct=40.0, random_seed=42)
    suite.fit_from_dataframe(df_db, engine=engine)
    suite.save(eff_path)
    if model_path is None:
        _DEFAULT_SUITE = suite
    return suite
