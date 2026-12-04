"""
Predictor local moderno de péptidos anticancerígenos (ACP) y bioactivos basado en
`tuankg1028/MTL-Peptide-Classifier` (licencia MIT, HuggingFace).

Arquitectura fiel al repositorio oficial:
  - Codificador compartido congelado `facebook/esm2_t33_650M_UR50D` (hidden_dim=1280)
  - Embedding aprendible por aminoácido combinado (`esm_ratio=0.9`)
  - Extractor paralelo: Transformer de 4 capas + Conv1d (kernel=7) + LayerNorm -> 2560-d
  - Cabezas por tarea (`2560 -> 256 -> 128 -> 2`) con masked average pooling

Solo descarga los artefactos compactos (`heads.pt`, `shared_backbone.pt`,
`ablation_config.json`, ~402 MB) más `facebook/esm2_t33_650M_UR50D` en caché HF,
evaluando todas las cabezas en un solo pase de `encode()` por lote.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.embeddings_plm import detect_safe_torch_device

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    HAS_TORCH = False

try:
    from transformers import EsmModel, EsmTokenizer

    HAS_TRANSFORMERS = True
except Exception:  # pragma: no cover
    EsmModel = None  # type: ignore
    EsmTokenizer = None  # type: ignore
    HAS_TRANSFORMERS = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MTL_MODEL_DIR = PROJECT_ROOT / "data" / "models" / "mtl_peptide_classifier"
MTL_REPO_ID = "tuankg1028/MTL-Peptide-Classifier"
MTL_ESM_MODEL_ID = "facebook/esm2_t33_650M_UR50D"

_STD_AA_RE = re.compile(r"[^ACDEFGHIKLMNPQRSTVWY]")
_REQUIRED_FILES: Tuple[str, ...] = ("ablation_config.json", "shared_backbone.pt", "heads.pt")
_TARGET_HEADS: Tuple[str, ...] = (
    "Anticancer",
    "Anticancer_alt",
    "Antimicrobial",
    "Antibacterial",
    "Toxicity",
    "AntiMRSA",
)

_MTL_SINGLETON: Dict[str, Any] = {}
_MTL_PRED_CACHE: Dict[str, Dict[str, float]] = {}


def is_mtl_acp_installed(model_dir: Optional[Path] = None) -> bool:
    """Verifica que los pesos compactos del modelo MTL y PyTorch/Transformers estén disponibles."""
    if not (HAS_TORCH and HAS_TRANSFORMERS):
        return False
    base = Path(model_dir) if model_dir else DEFAULT_MTL_MODEL_DIR
    return all((base / fn).exists() and (base / fn).stat().st_size > 0 for fn in _REQUIRED_FILES)


def clear_mtl_acp_cache() -> None:
    """Limpia la caché de predicciones en memoria para `MTL-Peptide-Classifier`."""
    _MTL_PRED_CACHE.clear()


def is_mtl_model_loaded() -> bool:
    """Indica si el modelo MTL ESM-2 650M está actualmente cargado en RAM/VRAM."""
    return bool(_MTL_SINGLETON)


def unload_mtl_model() -> None:
    """Libera el modelo cargado de memoria GPU/RAM."""
    _MTL_SINGLETON.clear()
    if HAS_TORCH and torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            logger.debug("torch.cuda.empty_cache() failed during MTL unload", exc_info=True)


def download_mtl_acp_weights(model_dir: Optional[Path] = None, force: bool = False) -> Path:
    """Descarga `ablation_config.json`, `shared_backbone.pt`, `heads.pt` y pre-carga ESM-2 650M."""
    from huggingface_hub import hf_hub_download

    if not (HAS_TORCH and HAS_TRANSFORMERS):
        raise RuntimeError("PyTorch y transformers son requeridos para MTL-Peptide-Classifier.")

    out_dir = Path(model_dir) if model_dir else DEFAULT_MTL_MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in _REQUIRED_FILES:
        target = out_dir / fname
        if target.exists() and target.stat().st_size > 0 and not force:
            continue
        hf_hub_download(repo_id=MTL_REPO_ID, filename=fname, local_dir=str(out_dir))

    # Calentar caché HuggingFace del backbone ESM-2 650M
    EsmTokenizer.from_pretrained(MTL_ESM_MODEL_ID)
    EsmModel.from_pretrained(MTL_ESM_MODEL_ID)
    return out_dir


if HAS_TORCH and nn is not None:

    class SequenceHead(nn.Module):
        """Cabeza clasificadora con masked average pooling fiel a `mtl_peptide_classifier.py`."""

        def __init__(self, input_dim: int, num_classes: int = 2, dropout: float = 0.3) -> None:
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: Any, attention_mask: Any) -> Any:
            mask_expanded = attention_mask.unsqueeze(-1).float()
            x_masked = x * mask_expanded
            x_pooled = x_masked.sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
            return self.fc(x_pooled)


    class MTLPeptideClassifier(nn.Module):
        """Arquitectura completa `MTLPeptideClassifier` (ESM-2 650M congelado + Transformer + CNN)."""

        def __init__(
            self,
            task_configs: Dict[str, Dict[str, int]],
            hidden_dim: int = 1280,
            esm_ratio: float = 0.9,
            num_transformer_layers: int = 4,
            dropout: float = 0.3,
            use_transformer: bool = True,
            use_cnn: bool = True,
            esm_model_id: str = MTL_ESM_MODEL_ID,
        ) -> None:
            super().__init__()
            self.use_transformer = use_transformer
            self.use_cnn = use_cnn
            self.esm_ratio = float(esm_ratio)

            self.esm = EsmModel.from_pretrained(esm_model_id)
            self.esm.requires_grad_(False)
            self.base_embed = nn.Embedding(33, hidden_dim)

            if use_transformer:
                self.transformer = nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(
                        d_model=hidden_dim,
                        nhead=8,
                        dim_feedforward=hidden_dim * 4,
                        dropout=dropout,
                        batch_first=True,
                    ),
                    num_layers=num_transformer_layers,
                )
            if use_cnn:
                self.cnn = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=3)
                self.layer_norm = nn.LayerNorm(hidden_dim)

            self.feature_dim = hidden_dim * 2 if (use_transformer and use_cnn) else hidden_dim
            self.heads = nn.ModuleDict()
            for name, cfg in task_configs.items():
                self.heads[name] = SequenceHead(
                    input_dim=self.feature_dim,
                    num_classes=int(cfg["num_classes"]),
                    dropout=dropout,
                )

        def encode(self, input_ids: Any, attention_mask: Any) -> Any:
            with torch.no_grad():
                esm_out = self.esm(input_ids, attention_mask).last_hidden_state
            base_out = self.base_embed(input_ids)
            x = self.esm_ratio * esm_out + (1.0 - self.esm_ratio) * base_out

            if self.use_transformer and self.use_cnn:
                global_feat = self.transformer(x)
                local_feat = self.cnn(x.transpose(1, 2)).transpose(1, 2)
                local_feat = self.layer_norm(local_feat)
                return torch.cat([global_feat, local_feat], dim=-1)
            if self.use_transformer:
                return self.transformer(x)
            if self.use_cnn:
                return self.layer_norm(self.cnn(x.transpose(1, 2)).transpose(1, 2))
            return x


def _get_or_load_mtl_bundle(model_dir: Optional[Path] = None) -> Tuple[Any, Any, str]:
    base = Path(model_dir) if model_dir else DEFAULT_MTL_MODEL_DIR
    cache_key = str(base.resolve())
    if _MTL_SINGLETON.get("key") == cache_key:
        return _MTL_SINGLETON["model"], _MTL_SINGLETON["tokenizer"], _MTL_SINGLETON["device"]

    cfg = json.loads((base / "ablation_config.json").read_text(encoding="utf-8"))
    device = detect_safe_torch_device(prefer_cuda=True)
    if device == "unavailable":
        device = "cpu"

    backbone_sd = torch.load(base / "shared_backbone.pt", map_location="cpu", weights_only=True)
    heads_sd = torch.load(base / "heads.pt", map_location="cpu", weights_only=True)

    task_configs: Dict[str, Dict[str, int]] = {}
    for head_name, state in heads_sd.items():
        if head_name not in _TARGET_HEADS:
            continue
        # Última capa Linear es fc.6.weight -> [num_classes, 128]
        out_dim = int(state["fc.6.weight"].shape[0]) if "fc.6.weight" in state else 2
        task_configs[head_name] = {"num_classes": out_dim}

    hidden_dim = int(backbone_sd["base_embed"]["weight"].shape[1])
    model = MTLPeptideClassifier(
        task_configs=task_configs,
        hidden_dim=hidden_dim,
        esm_ratio=float(cfg.get("esm_ratio", 0.9)),
        num_transformer_layers=int(cfg.get("num_transformer_layers", 4)),
        dropout=0.3,
        use_transformer=bool(cfg.get("use_transformer", True)),
        use_cnn=bool(cfg.get("use_cnn", True)),
        esm_model_id=MTL_ESM_MODEL_ID,
    )
    model.base_embed.load_state_dict(backbone_sd["base_embed"])
    if "transformer" in backbone_sd and hasattr(model, "transformer"):
        model.transformer.load_state_dict(backbone_sd["transformer"])
    if "cnn" in backbone_sd and hasattr(model, "cnn"):
        model.cnn.load_state_dict(backbone_sd["cnn"])
        model.layer_norm.load_state_dict(backbone_sd["layer_norm"])
    for head_name, head_mod in model.heads.items():
        head_mod.load_state_dict(heads_sd[head_name])

    model = model.to(device).eval()
    tokenizer = EsmTokenizer.from_pretrained(MTL_ESM_MODEL_ID)

    _MTL_SINGLETON.clear()
    _MTL_SINGLETON["key"] = cache_key
    _MTL_SINGLETON["model"] = model
    _MTL_SINGLETON["tokenizer"] = tokenizer
    _MTL_SINGLETON["device"] = device
    return model, tokenizer, device


def run_mtl_acp_batch(
    sequences: Sequence[str],
    model_dir: Optional[Path] = None,
    batch_size: int = 16,
    use_cache: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Ejecuta inferencia batch de `tuankg1028/MTL-Peptide-Classifier` sobre secuencias únicas.
    Devuelve `{raw_upper_seq: {'acp_main_prob', 'acp_alt_prob', 'acp_prob', 'amp_prob', 'antibacterial_prob', 'tox_prob'}}`.
    """
    if not is_mtl_acp_installed(model_dir):
        return {}

    unique_items: List[Tuple[str, str]] = []
    seen: set[str] = set()
    for raw in sequences:
        raw_up = str(raw or "").strip().upper()
        if not raw_up or raw_up in seen:
            continue
        clean = _STD_AA_RE.sub("", raw_up)
        if len(clean) >= 5:
            seen.add(raw_up)
            unique_items.append((raw_up, clean))

    if not unique_items:
        return {}

    results: Dict[str, Dict[str, float]] = {}
    pending: List[Tuple[str, str]] = []
    for raw_up, clean in unique_items:
        if use_cache and clean in _MTL_PRED_CACHE:
            results[raw_up] = dict(_MTL_PRED_CACHE[clean])
        else:
            pending.append((raw_up, clean))

    if not pending:
        return results

    try:
        model, tokenizer, device = _get_or_load_mtl_bundle(model_dir=model_dir)
        # Deduplicar por secuencia limpia para no computar dos veces
        clean_unique: List[str] = list(dict.fromkeys(c for _, c in pending))
        clean_preds: Dict[str, Dict[str, float]] = {}

        for start in range(0, len(clean_unique), max(1, int(batch_size))):
            chunk = clean_unique[start : start + max(1, int(batch_size))]
            spaced = [" ".join(list(seq)) for seq in chunk]
            inputs = tokenizer(
                spaced,
                return_tensors="pt",
                max_length=128,
                padding="max_length",
                truncation=True,
            )
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            with torch.no_grad():
                shared_repr = model.encode(input_ids, attention_mask)
                head_probs: Dict[str, np.ndarray] = {}
                for h_name, head_mod in model.heads.items():
                    logits = head_mod(shared_repr, attention_mask)
                    probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
                    head_probs[h_name] = probs

            for idx, seq_c in enumerate(chunk):
                p_main = float(np.clip(head_probs.get("Anticancer", [0.5])[idx], 0.01, 0.99))
                p_alt = float(np.clip(head_probs.get("Anticancer_alt", [p_main])[idx], 0.01, 0.99))
                p_amp = float(np.clip(head_probs.get("Antimicrobial", [0.5])[idx], 0.01, 0.99))
                p_ab = float(np.clip(head_probs.get("Antibacterial", [p_amp])[idx], 0.01, 0.99))
                p_tox = float(np.clip(head_probs.get("Toxicity", [0.2])[idx], 0.01, 0.99))
                p_acp = 0.5 * p_main + 0.5 * p_alt
                payload = {
                    "acp_main_prob": round(p_main, 4),
                    "acp_alt_prob": round(p_alt, 4),
                    "acp_prob": round(float(np.clip(p_acp, 0.01, 0.99)), 4),
                    "amp_prob": round(p_amp, 4),
                    "antibacterial_prob": round(p_ab, 4),
                    "tox_prob": round(p_tox, 4),
                }
                clean_preds[seq_c] = payload
                _MTL_PRED_CACHE[seq_c] = dict(payload)

        for raw_up, clean in pending:
            if clean in clean_preds:
                results[raw_up] = dict(clean_preds[clean])
    except Exception:
        return results

    return results
