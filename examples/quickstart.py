"""Minimal SPEXT usage: dense patch features and text-to-image similarity.

    python examples/quickstart.py --checkpoint weights/spext_vitb8_s2.safetensors [--image tile.tif]

``--image`` is a Sentinel-2 L2A GeoTIFF whose first 10 bands are B2, B3, B4, B5, B6, B7, B8,
B8A, B11, B12 (digital numbers). SPEXT was trained on L2A values that include the +1000 offset of
processing baseline >= 04.00; pass ``--add_offset`` if your data has it removed. Without
``--image``, a random tensor is used.
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spext import S2_L2A_OFFSET, S2_MEAN, S2_STD, TEXT_ENCODER, load_spext  # noqa: E402


def load_image(path, size=128):
    import rasterio

    with rasterio.open(path) as src:
        x = torch.from_numpy(src.read()[:10].astype("float32"))  # (10, H, W)
    x = F.interpolate(x[None], size=(size, size), mode="bicubic", align_corners=False)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="weights/spext_vitb8_s2.safetensors")
    ap.add_argument("--image", default=None)
    ap.add_argument("--add_offset", action="store_true", help="Add the +1000 L2A offset (for offset-free data)")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_spext(args.checkpoint, device=device)

    raw = load_image(args.image) if args.image else 1000 + torch.rand(1, 10, 128, 128) * 4000
    if args.add_offset:
        raw = raw + S2_L2A_OFFSET
    mean = torch.tensor(S2_MEAN).view(1, -1, 1, 1)
    std = torch.tensor(S2_STD).view(1, -1, 1, 1)
    x = ((raw - mean) / std).to(device)  # z-score with the pre-training statistics

    with torch.no_grad():
        out = model(x)
    print("patch tokens:", tuple(out["patch_tokens"].shape))                # (1, 256, 768) for dense tasks / VLMs
    print("feature map: ", tuple(model.patch_feature_map(x).shape))         # (1, 768, 16, 16)
    print("alignment:   ", tuple(out["alignment_embedding"].shape))         # (1, 1024) in Qwen3-Embedding space

    # Zero-shot scoring against free-text queries (same frozen text encoder as in pre-training).
    from sentence_transformers import SentenceTransformer

    text_model = SentenceTransformer(TEXT_ENCODER, device=device)
    queries = [
        "A satellite image showing agricultural fields with crop cultivation.",
        "A satellite image showing a dense forest.",
        "A satellite image showing a large lake or open water.",
        "A satellite image showing a dense urban area.",
    ]
    text = F.normalize(text_model.encode(queries, convert_to_tensor=True).float(), dim=-1)
    image = model.encode_image(x)  # L2-normalised alignment embedding
    for q, s in zip(queries, (image @ text.T).squeeze(0).tolist()):
        print(f"{s:+.3f}  {q}")


if __name__ == "__main__":
    main()
