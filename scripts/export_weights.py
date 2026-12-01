"""Exports release weights from a Stage II training checkpoint (``latest.pth``).

Writes, to --out_dir:
  * <name>.safetensors           encoder + alignment projection (what `spext.load_spext` expects)
  * <name>_pretrain.safetensors  full SPEXTPretrainModel weights (encoder, MAE decoder, MTP decoder),
                                 without optimizer state; needed for reconstruction-based evaluation
                                 (spectral fidelity) or continued pre-training.
  * SHA256SUMS

Checkpoints written by the original research code (keys ``mae.cls_token`` ...) are
converted to the release layout (``mae.encoder.cls_token`` ...).

Usage:
    python scripts/export_weights.py --checkpoint /path/to/latest.pth --out_dir weights
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spext.model import SPEXTPretrainModel  # noqa: E402
from spext.pretrained import export_release_weights, to_release_layout  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="Stage II latest.pth")
    ap.add_argument("--out_dir", default="weights")
    ap.add_argument("--name", default="spext_vitb8_s2")
    ap.add_argument("--skip_pretrain", action="store_true", help="Only export the encoder file")
    args = ap.parse_args()

    # mmap avoids reading the optimizer state into memory.
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    epoch = ckpt.get("epoch", "unknown")
    full = to_release_layout(ckpt.get("model", ckpt))
    del ckpt

    # Validate keys and shapes against the model definition (meta device: no allocation).
    with torch.device("meta"):
        model = SPEXTPretrainModel()
    model.load_state_dict(full, strict=True, assign=True)
    del model

    for path in export_release_weights(full, args.out_dir, args.name, not args.skip_pretrain, {"source_epoch": epoch}):
        print(f"{path}  {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
