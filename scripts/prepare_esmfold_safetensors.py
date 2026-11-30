"""
Download and convert Meta AI's `facebook/esmfold_v1` checkpoint into local `safetensors`
format for safe, fast offline 3D structure folding in CAD-Peptides.

License Notice:
    The `facebook/esmfold_v1` model weights are provided by Meta Platforms, Inc. under the
    Creative Commons Attribution-NonCommercial 4.0 International License (CC-BY-NC-4.0).
    By running this script you download the weights directly from HuggingFace Hub under
    Meta AI's license terms. Weights (~8.4 GB) are stored locally in
    `data/models/esmfold_v1_safetensors/` and are excluded from Git via `.gitignore`.

Usage (from project root with Python 3.11 `.venv`):
    python scripts/prepare_esmfold_safetensors.py
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors.torch import save_file
import torch


DEFAULT_MODEL_ID = "facebook/esmfold_v1"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "models" / "esmfold_v1_safetensors"
CONFIG_FILES = ("config.json", "special_tokens_map.json", "tokenizer_config.json", "vocab.txt")


def prepare_esmfold_safetensors(
    model_id: str = DEFAULT_MODEL_ID,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    force: bool = False,
) -> Path:
    """Download `facebook/esmfold_v1` snapshot and export `model.safetensors` locally."""
    out_dir = Path(output_dir)
    target_file = out_dir / "model.safetensors"
    if target_file.exists() and not force:
        print(f"[INFO] Local safetensors already exists: {target_file}")
        return target_file

    print(
        "[NOTICE] Downloading Meta AI's `facebook/esmfold_v1` weights from HuggingFace Hub.\n"
        "         Weights are governed by CC-BY-NC-4.0 (Non-Commercial Academic/Research Use).\n"
        "         See https://huggingface.co/facebook/esmfold_v1 for full license terms."
    )
    t0 = time.time()
    snapshot_path = Path(snapshot_download(repo_id=model_id))
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in CONFIG_FILES:
        src = snapshot_path / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    bin_path = snapshot_path / "pytorch_model.bin"
    if not bin_path.exists():
        st_src = snapshot_path / "model.safetensors"
        if st_src.exists():
            shutil.copy2(st_src, target_file)
            print(f"[OK] Copied upstream safetensors to {target_file} in {time.time() - t0:.1f}s")
            return target_file
        raise FileNotFoundError(f"Neither pytorch_model.bin nor model.safetensors found in {snapshot_path}")

    print(f"[INFO] Converting {bin_path.name} -> {target_file} ...")
    state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
    clean_sd = {k: v.detach().contiguous().clone() for k, v in state_dict.items()}
    save_file(clean_sd, str(target_file))
    del state_dict, clean_sd

    size_mb = target_file.stat().st_size / 1e6
    print(f"[OK] Saved {target_file} ({size_mb:.1f} MB) in {time.time() - t0:.1f}s")
    return target_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare local safetensors weights for facebook/esmfold_v1 (CC-BY-NC-4.0)."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="HuggingFace model ID")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--force", action="store_true", help="Overwrite existing model.safetensors")
    args = parser.parse_args()
    prepare_esmfold_safetensors(model_id=args.model_id, output_dir=args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
