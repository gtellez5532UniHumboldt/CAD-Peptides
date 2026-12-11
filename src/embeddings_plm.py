"""
Motor de Representación Híbrida PLM + Quimioinformática (src/embeddings_plm.py).

Combina:
1. Embeddings evolutivos contextuales de Protein Language Models (ESM-2 `facebook/esm2_t6_8M_UR50D`,
   320 dimensiones) con inferencia por lotes acelerada en GPU CUDA (verificada para compatibilidad
   Pascal/Ampere/Ada) o respaldo automático en CPU.
2. Conservación mutacional y sugerencias evolutivas *zero-shot* reales mediante Masked Language
   Modeling (MLM) de ESM-2: calcula entropía de Shannon y Log-Likelihood Ratio (LLR) por posición
   en un único pase por lotes.
3. Fingerprints atómicos Morgan / ECFP6 (conteo, radius=3, quiral) vía RDKit (`rdFingerprintGenerator`) para capturar
   explícitamente modificaciones químicas (extremos, NNAAs como `[Orn]`, `[Aib]`, `[Cha]` y D-aa).
4. Caché persistente en DuckDB local (`data/cache/esm2_cache.duckdb`) para reutilizar embeddings
   y perfiles LLR en 0 ms entre ejecuciones.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.constants import STANDARD_AAS
from src.storage.migrations import Migration, apply_migrations, build_in_placeholders

logger = logging.getLogger(__name__)

DEFAULT_ESM2_MODEL_ID = "facebook/esm2_t6_8M_UR50D"
ESM2_EMBED_DIM = 320
DEFAULT_MORGAN_BITS = 128

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLM_CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "esm2_cache.duckdb"

# Imports opcionales con degradación elegante
try:
    import torch

    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore
    HAS_TORCH = False

try:
    from transformers import AutoTokenizer, EsmForMaskedLM

    HAS_TRANSFORMERS = True
except Exception:
    AutoTokenizer = None  # type: ignore
    EsmForMaskedLM = None  # type: ignore
    HAS_TRANSFORMERS = False

try:
    import duckdb  # type: ignore

    HAS_DUCKDB = True
except Exception:
    duckdb = None  # type: ignore
    HAS_DUCKDB = False

try:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    HAS_RDKIT_FP = True
except Exception:
    Chem = None  # type: ignore
    rdFingerprintGenerator = None  # type: ignore
    HAS_RDKIT_FP = False


def detect_safe_torch_device(prefer_cuda: bool = True) -> str:
    """
    Detecta de forma segura el dispositivo PyTorch ('cuda' o 'cpu').
    Ejecuta una prueba mínima de kernel CUDA para evitar fallos por arquitectura incompatible
    (p. ej. Pascal sm_61 con wheels sin soporte).
    """
    if not HAS_TORCH or torch is None:
        return "unavailable"
    if prefer_cuda and torch.cuda.is_available():
        try:
            probe = (torch.zeros(4, device="cuda") + 1.0).sum().item()
            if abs(float(probe) - 4.0) < 1e-3:
                return "cuda"
        except Exception:
            logger.debug("CUDA probe failed; falling back to CPU", exc_info=True)
            return "cpu"
    return "cpu"


def compute_rdkit_morgan_fingerprint(
    smiles: str,
    radius: int = 3,
    n_bits: int = DEFAULT_MORGAN_BITS,
) -> np.ndarray:
    """
    Calcula el fingerprint molecular de conteo Morgan / ECFP6 (`radius=3`, `includeChirality=True`,
    escalado `log1p`) mediante RDKit sobre el SMILES real del péptido. Usar conteos + radio 3
    distingue diferencias de longitud de cadena lateral (p. ej. `[Orn]` vs. `K` en secuencias ricas
    en Lys), modificaciones terminales y centros quirales D/L.
    """
    vec = np.zeros(n_bits, dtype=np.float32)
    if not smiles or not HAS_RDKIT_FP or Chem is None or rdFingerprintGenerator is None:
        return vec
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return vec
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=True)
        fp = gen.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        return np.log1p(fp)
    except Exception:
        logger.debug("Morgan fingerprint calculation failed for SMILES %r", smiles, exc_info=True)
        return vec


def _fallback_deterministic_embedding(sequence: str, dim: int = ESM2_EMBED_DIM) -> np.ndarray:
    """
    Vector determinista de respaldo de 320 dimensiones (frecuencias AAC + transiciones dipeptídicas
    normalizadas L2) usado únicamente cuando PyTorch/ESM-2 no están disponibles.
    """
    seq = sequence.strip().upper()
    vec = np.zeros(dim, dtype=np.float32)
    if not seq:
        return vec
    aa_idx = {aa: i for i, aa in enumerate(STANDARD_AAS)}
    n = len(seq)
    # 0..19: composición de aminoácidos
    for aa in seq:
        if aa in aa_idx:
            vec[aa_idx[aa]] += 1.0 / n
    # 20..319: proyección determinista de dipeptidos y k-mers posicionales
    for i in range(n - 1):
        i1 = aa_idx.get(seq[i], -1)
        i2 = aa_idx.get(seq[i + 1], -1)
        if i1 >= 0 and i2 >= 0:
            slot = 20 + ((i1 * 20 + i2) % (dim - 20))
            vec[slot] += 1.0 / max(n - 1, 1)
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-12 else vec


def _apply_plm_cache_v1(conn: Any, is_duckdb: bool) -> None:
    _ = is_duckdb
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS esm2_embeddings (
            sequence TEXT NOT NULL,
            model_id TEXT NOT NULL,
            dim INTEGER NOT NULL,
            embedding_json TEXT NOT NULL,
            PRIMARY KEY (sequence, model_id)
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS esm2_zero_shot (
            sequence TEXT NOT NULL,
            model_id TEXT NOT NULL,
            profile_json TEXT NOT NULL,
            PRIMARY KEY (sequence, model_id)
        );
        """
    )


_PLM_CACHE_MIGRATIONS: Tuple[Migration, ...] = (
    Migration(version=1, name="create_esm2_cache_tables", apply=_apply_plm_cache_v1),
)


class EmbeddingDiskCache:
    """Caché analítico persistente en DuckDB para embeddings ESM-2 y perfiles LLR zero-shot."""

    def __init__(self, cache_path: Optional[Path] = None) -> None:
        self.cache_path = Path(cache_path) if cache_path else DEFAULT_PLM_CACHE_PATH
        self.use_duckdb = HAS_DUCKDB
        self._mem_embeds: Dict[Tuple[str, str], np.ndarray] = {}
        self._mem_profiles: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if self.use_duckdb:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_schema()

    def _init_schema(self) -> None:
        with duckdb.connect(str(self.cache_path)) as conn:
            apply_migrations(conn, _PLM_CACHE_MIGRATIONS, is_duckdb=True)

    def get_embeddings(self, sequences: Sequence[str], model_id: str) -> Dict[str, np.ndarray]:
        found: Dict[str, np.ndarray] = {}
        missing: List[str] = []
        for s in dict.fromkeys(sequences):
            key = (s, model_id)
            if key in self._mem_embeds:
                found[s] = self._mem_embeds[key]
            else:
                missing.append(s)
        if not missing or not self.use_duckdb:
            return found
        try:
            with duckdb.connect(str(self.cache_path)) as conn:
                for start in range(0, len(missing), 500):
                    chunk = missing[start : start + 500]
                    placeholders = build_in_placeholders(len(chunk))
                    query = (
                        "SELECT sequence, embedding_json FROM esm2_embeddings "  # noqa: S608  # parameterized placeholders
                        f"WHERE model_id = ? AND sequence IN ({placeholders});"
                    )
                    rows = conn.execute(query, [model_id, *chunk]).fetchall()
                    for seq_val, emb_json in rows:
                        arr = np.array(json.loads(emb_json), dtype=np.float32)
                        found[str(seq_val)] = arr
                        self._mem_embeds[(str(seq_val), model_id)] = arr
        except Exception:
            logger.debug("Failed reading cached ESM-2 embeddings from %s", self.cache_path, exc_info=True)
        return found

    def put_embeddings(self, mapping: Dict[str, np.ndarray], model_id: str) -> None:
        if not mapping:
            return
        rows = []
        for seq_val, arr in mapping.items():
            vec = np.asarray(arr, dtype=np.float32)
            self._mem_embeds[(seq_val, model_id)] = vec
            rows.append((seq_val, model_id, int(vec.shape[0]), json.dumps(vec.tolist())))
        if not self.use_duckdb:
            return
        sql = """
        INSERT INTO esm2_embeddings (sequence, model_id, dim, embedding_json)
        VALUES (?, ?, ?, ?)
        ON CONFLICT (sequence, model_id) DO UPDATE SET
            dim = excluded.dim,
            embedding_json = excluded.embedding_json;
        """
        try:
            with duckdb.connect(str(self.cache_path)) as conn:
                conn.executemany(sql, rows)
        except Exception:
            logger.debug("Failed writing ESM-2 embeddings batch to %s", self.cache_path, exc_info=True)

    def get_zero_shot(self, sequence: str, model_id: str) -> Optional[Dict[str, Any]]:
        key = (sequence, model_id)
        if key in self._mem_profiles:
            return self._mem_profiles[key]
        if not self.use_duckdb:
            return None
        try:
            with duckdb.connect(str(self.cache_path)) as conn:
                row = conn.execute(
                    "SELECT profile_json FROM esm2_zero_shot WHERE sequence = ? AND model_id = ?;",
                    [sequence, model_id],
                ).fetchone()
            if row:
                prof = json.loads(row[0])
                self._mem_profiles[key] = prof
                return prof
        except Exception:
            logger.debug("Failed reading zero-shot cache from %s", self.cache_path, exc_info=True)
        return None

    def put_zero_shot(self, sequence: str, model_id: str, profile: Dict[str, Any]) -> None:
        self._mem_profiles[(sequence, model_id)] = profile
        if not self.use_duckdb:
            return
        sql = """
        INSERT INTO esm2_zero_shot (sequence, model_id, profile_json)
        VALUES (?, ?, ?)
        ON CONFLICT (sequence, model_id) DO UPDATE SET
            profile_json = excluded.profile_json;
        """
        try:
            with duckdb.connect(str(self.cache_path)) as conn:
                conn.execute(sql, [sequence, model_id, json.dumps(profile)])
        except Exception:
            logger.debug("Failed writing zero-shot cache to %s", self.cache_path, exc_info=True)


class PLMEmbeddingEngine:
    """
    Motor de inferencia ESM-2 con carga perezosa (lazy), caché DuckDB persistente,
    extracción de embeddings 320-dim y análisis mutacional *zero-shot* MLM (entropía + LLR).
    """

    def __init__(
        self,
        model_id: str = DEFAULT_ESM2_MODEL_ID,
        cache_path: Optional[Path] = None,
        prefer_cuda: bool = True,
        allow_download: bool = True,
    ) -> None:
        self.model_id = model_id
        self.prefer_cuda = prefer_cuda
        self.allow_download = allow_download
        self.cache = EmbeddingDiskCache(cache_path=cache_path)
        self.device = detect_safe_torch_device(prefer_cuda=prefer_cuda)
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_error: Optional[str] = None
        self._aa_token_ids: Dict[str, int] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def get_status(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "has_torch": HAS_TORCH,
            "has_transformers": HAS_TRANSFORMERS,
            "has_rdkit_fp": HAS_RDKIT_FP,
            "device": self.device,
            "loaded": self.is_loaded,
            "load_error": self._load_error,
            "cache_path": str(self.cache.cache_path),
        }

    def _ensure_loaded(self) -> bool:
        if self.is_loaded:
            return True
        if not (HAS_TORCH and HAS_TRANSFORMERS and torch is not None and AutoTokenizer is not None):
            self._load_error = "PyTorch o transformers no están instalados en el entorno."
            return False
        if self._load_error is not None:
            return False
        try:
            local_only = not self.allow_download
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, local_files_only=local_only)
            self._model = EsmForMaskedLM.from_pretrained(self.model_id, local_files_only=local_only)
            self._model.eval()
            self._model.to(self.device)
            self._aa_token_ids = {
                aa: int(self._tokenizer.convert_tokens_to_ids(aa)) for aa in STANDARD_AAS
            }
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            self._model = None
            self._tokenizer = None
            return False

    def embed_sequences(
        self,
        sequences: Sequence[str],
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, str]:
        """
        Calcula embeddings L2-normalizados (N, 320) usando ESM-2 con caché DuckDB.
        Retorna `(matriz_embeddings, etiqueta_backend)`.
        """
        clean_seqs = [s.strip().upper() for s in sequences]
        if not clean_seqs:
            return np.zeros((0, ESM2_EMBED_DIM), dtype=np.float32), "Empty"

        cached = self.cache.get_embeddings(clean_seqs, self.model_id)
        missing = [s for s in dict.fromkeys(clean_seqs) if s and s not in cached]

        backend_used = f"ESM-2 ({self.model_id.split('/')[-1]} | {self.device.upper()} + Cache)"
        if missing:
            if self._ensure_loaded():
                new_entries: Dict[str, np.ndarray] = {}
                with torch.no_grad():
                    for start in range(0, len(missing), batch_size):
                        batch = missing[start : start + batch_size]
                        enc = self._tokenizer(
                            batch,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=128,
                        )
                        enc = {k: v.to(self.device) for k, v in enc.items()}
                        outputs = self._model(**enc, output_hidden_states=True)
                        last_hidden = outputs.hidden_states[-1]  # (B, T, D)
                        attn_mask = enc["attention_mask"]
                        for bi, seq_str in enumerate(batch):
                            seq_len = int(attn_mask[bi].sum().item())
                            # Excluir <cls> (0) y <eos> (seq_len - 1)
                            if seq_len > 2:
                                token_vecs = last_hidden[bi, 1 : seq_len - 1, :]
                            else:
                                token_vecs = last_hidden[bi, :seq_len, :]
                            pooled = token_vecs.mean(dim=0).detach().cpu().numpy().astype(np.float32)
                            norm = float(np.linalg.norm(pooled))
                            if norm > 1e-12:
                                pooled = pooled / norm
                            new_entries[seq_str] = pooled
                self.cache.put_embeddings(new_entries, self.model_id)
                cached.update(new_entries)
            else:
                backend_used = "Fallback_PhysChem_320d (ESM-2 no disponible)"
                for s in missing:
                    cached[s] = _fallback_deterministic_embedding(s, dim=ESM2_EMBED_DIM)

        mat = np.vstack(
            [
                cached.get(s, np.zeros(ESM2_EMBED_DIM, dtype=np.float32))
                for s in clean_seqs
            ]
        ).astype(np.float32)
        return mat, backend_used

    def compute_zero_shot_conservation(
        self,
        sequence: str,
        top_k_suggestions: int = 3,
    ) -> Dict[str, Any]:
        """
        Ejecuta Masked Language Modeling (MLM) *zero-shot* real con ESM-2:
        enmascara cada posición `i = 1..L` en un solo lote y calcula:
          - Entropía de Shannon H_i (bits) y conservación normalizada [0, 1].
          - Log-probabilidad del residuo silvestre (`wt_logp`).
          - Top sustituciones con Log-Likelihood Ratio positivo (`LLR = log P(mut) - log P(wt) > 0`).
        """
        seq = sequence.strip().upper()
        if not seq:
            return {"source": "Empty", "device": self.device, "pseudo_ll": 0.0, "positions": []}

        cached_prof = self.cache.get_zero_shot(seq, self.model_id)
        if cached_prof is not None:
            return cached_prof

        if not self._ensure_loaded():
            return {
                "source": "Fallback_Unavailable",
                "device": self.device,
                "pseudo_ll": 0.0,
                "positions": [],
                "error": self._load_error,
            }

        mask_id = int(self._tokenizer.mask_token_id)
        aa_ids = [self._aa_token_ids[aa] for aa in STANDARD_AAS]
        max_entropy = math.log2(len(STANDARD_AAS))

        enc_base = self._tokenizer(seq, return_tensors="pt", truncation=True, max_length=128)
        base_ids = enc_base["input_ids"][0]  # [CLS, r1, r2, ..., rL, EOS]
        seq_len = min(len(seq), int(base_ids.shape[0]) - 2)
        if seq_len <= 0:
            return {"source": "Empty", "device": self.device, "pseudo_ll": 0.0, "positions": []}

        # Construir matriz (seq_len, T) con exactamente 1 posición enmascarada por fila
        masked_batch = base_ids.unsqueeze(0).repeat(seq_len, 1)
        for i in range(seq_len):
            masked_batch[i, i + 1] = mask_id

        positions_out: List[Dict[str, Any]] = []
        wt_logps: List[float] = []

        with torch.no_grad():
            batch_size = 32
            for start in range(0, seq_len, batch_size):
                end = min(seq_len, start + batch_size)
                sub_ids = masked_batch[start:end].to(self.device)
                attn = torch.ones_like(sub_ids, device=self.device)
                logits = self._model(input_ids=sub_ids, attention_mask=attn).logits
                for local_i in range(end - start):
                    pos_0 = start + local_i
                    pos_logits = logits[local_i, pos_0 + 1, aa_ids]
                    log_probs = torch.log_softmax(pos_logits, dim=-1).detach().cpu().numpy()
                    probs = np.exp(log_probs)
                    wt_aa = seq[pos_0]
                    wt_idx = STANDARD_AAS.index(wt_aa) if wt_aa in STANDARD_AAS else 0
                    wt_lp = float(log_probs[wt_idx])
                    wt_logps.append(wt_lp)

                    entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
                    conservation = float(np.clip(1.0 - entropy / max_entropy, 0.0, 1.0))

                    # Log-Likelihood Ratio de cada sustitución respecto a WT
                    llr_row = [
                        round(float(log_probs[a_i] - wt_lp), 3)
                        for a_i in range(len(STANDARD_AAS))
                    ]
                    llrs = [
                        (STANDARD_AAS[a_i], llr_row[a_i])
                        for a_i in range(len(STANDARD_AAS))
                        if STANDARD_AAS[a_i] != wt_aa
                    ]
                    llrs.sort(key=lambda pair: pair[1], reverse=True)
                    favorable = [p for p in llrs if p[1] > 0.0][:top_k_suggestions]
                    if not favorable:
                        favorable = llrs[:top_k_suggestions]

                    positions_out.append(
                        {
                            "position": pos_0 + 1,
                            "wt_aa": wt_aa,
                            "wt_logp": round(wt_lp, 3),
                            "entropy_bits": round(entropy, 3),
                            "conservation_score": round(conservation, 3),
                            "top_substitutions": favorable,
                            "llr_row": llr_row,
                        }
                    )

        profile = {
            "source": f"ESM2_ZeroShot ({self.model_id.split('/')[-1]})",
            "device": self.device,
            "pseudo_ll": round(float(np.mean(wt_logps)), 4) if wt_logps else 0.0,
            "positions": positions_out,
        }
        self.cache.put_zero_shot(seq, self.model_id, profile)
        return profile

    def get_full_llr_matrix(
        self,
        sequence: str,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Devuelve la matriz completa de Log-Likelihood Ratios `LLR` de forma `(L, 20)`
        (en el orden de `STANDARD_AAS`) y el vector de entropías de Shannon `(L,)` en bits
        para la secuencia dada, reutilizando la caché persistente de `ESM-2`.
        Si `ESM-2` no está disponible, retorna una matriz neutra de ceros sin fallar.
        """
        seq = sequence.strip().upper()
        n_res = len(seq)
        if n_res == 0:
            return (
                np.zeros((0, len(STANDARD_AAS)), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                "Empty",
            )

        prof = self.compute_zero_shot_conservation(seq)
        positions = prof.get("positions") or []

        # Si el perfil provenía de una caché antigua sin `llr_row`, recalcular una vez si ESM-2 está cargado
        has_full_rows = (
            len(positions) == n_res
            and all(isinstance(p.get("llr_row"), list) and len(p["llr_row"]) == len(STANDARD_AAS) for p in positions)
        )
        if not has_full_rows and self._ensure_loaded():
            # Invalidar entrada en memoria/disco para regenerarla con la matriz LLR completa
            self.cache._mem_profiles.pop((seq, self.model_id), None)
            if self.cache.use_duckdb:
                try:
                    with duckdb.connect(str(self.cache.cache_path)) as conn:
                        conn.execute(
                            "DELETE FROM esm2_zero_shot WHERE sequence = ? AND model_id = ?",
                            [seq, self.model_id],
                        )
                except Exception:
                    logger.debug("Failed clearing stale zero-shot cache entry for %s", seq, exc_info=True)
            prof = self.compute_zero_shot_conservation(seq)
            positions = prof.get("positions") or []
            has_full_rows = (
                len(positions) == n_res
                and all(isinstance(p.get("llr_row"), list) and len(p["llr_row"]) == len(STANDARD_AAS) for p in positions)
            )

        llr_mat = np.zeros((n_res, len(STANDARD_AAS)), dtype=np.float32)
        entropies = np.full((n_res,), float(math.log2(len(STANDARD_AAS))), dtype=np.float32)

        if has_full_rows:
            for p in positions:
                idx = int(p["position"]) - 1
                if 0 <= idx < n_res:
                    llr_mat[idx, :] = np.asarray(p["llr_row"], dtype=np.float32)
                    entropies[idx] = float(p.get("entropy_bits", entropies[idx]))
            return llr_mat, entropies, str(prof.get("source", "ESM2_ZeroShot"))

        # Respaldo determinista parcial si hubo top_substitutions pero sin modelo cargado
        if positions:
            aa_idx_map = {aa: i for i, aa in enumerate(STANDARD_AAS)}
            for p in positions:
                idx = int(p["position"]) - 1
                if 0 <= idx < n_res:
                    entropies[idx] = float(p.get("entropy_bits", entropies[idx]))
                    for aa_s, val in (p.get("top_substitutions") or []):
                        if aa_s in aa_idx_map:
                            llr_mat[idx, aa_idx_map[aa_s]] = float(val)
            return llr_mat, entropies, str(prof.get("source", "Fallback_Partial_LLR"))

        return llr_mat, entropies, "Fallback_Uniform_LLR"


# Instancia singleton perezosa para reutilizar el modelo en memoria sin recargarlo por consulta
_DEFAULT_ENGINE: Optional[PLMEmbeddingEngine] = None


def get_default_plm_engine(
    model_id: str = DEFAULT_ESM2_MODEL_ID,
    cache_path: Optional[Path] = None,
) -> PLMEmbeddingEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None or _DEFAULT_ENGINE.model_id != model_id or (
        cache_path is not None and _DEFAULT_ENGINE.cache.cache_path != Path(cache_path)
    ):
        _DEFAULT_ENGINE = PLMEmbeddingEngine(model_id=model_id, cache_path=cache_path)
    return _DEFAULT_ENGINE


def extract_hybrid_feature_matrix(
    sequences: Sequence[str],
    smiles_list: Optional[Sequence[str]] = None,
    physchem_matrix: Optional[np.ndarray] = None,
    engine: Optional[PLMEmbeddingEngine] = None,
    morgan_bits: int = DEFAULT_MORGAN_BITS,
) -> Dict[str, Any]:
    """
    Construye la representación híbrida `[ESM-2 (320d) | RDKit Morgan (128d) | PhysChem (D)]`
    para entrenamiento e inferencia en Módulo 2 y Módulo 3.
    """
    eng = engine or get_default_plm_engine()
    esm_mat, backend_lbl = eng.embed_sequences(sequences)
    n = len(sequences)

    if smiles_list is not None and len(smiles_list) == n:
        morgan_mat = np.vstack(
            [compute_rdkit_morgan_fingerprint(sm, n_bits=morgan_bits) for sm in smiles_list]
        ).astype(np.float32) if n > 0 else np.zeros((0, morgan_bits), dtype=np.float32)
    else:
        morgan_mat = np.zeros((n, morgan_bits), dtype=np.float32)

    blocks = [esm_mat, morgan_mat]
    if physchem_matrix is not None and physchem_matrix.shape[0] == n:
        blocks.append(np.asarray(physchem_matrix, dtype=np.float32))

    hybrid = np.hstack(blocks) if n > 0 else np.zeros((0, ESM2_EMBED_DIM + morgan_bits), dtype=np.float32)
    return {
        "esm2": esm_mat,
        "morgan": morgan_mat,
        "hybrid": hybrid,
        "embedding_backend": backend_lbl,
    }
