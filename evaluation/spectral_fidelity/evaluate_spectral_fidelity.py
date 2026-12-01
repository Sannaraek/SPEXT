"""Spectral-fidelity evaluation of SPEXT on the SSL4EO-S12 validation split (paper Table 2).

Each image is centre-cropped, a random ``--mask_ratio`` of its patches is masked, and the
pre-trained SPEXT pixel decoder reconstructs them. Masked patches are taken from the
prediction and visible patches from the input; the result is de-normalised with the
SSL4EO-S12 band statistics (``spext.constants.S2_MEAN`` / ``S2_STD``). Metrics:

* ``SAM_*_deg``     spectral angle (degrees) between original and reconstructed 10-band
                    vectors, over masked pixels, on raw digital numbers.
* ``per_band_RMSE`` reconstruction error of each band over masked pixels in z-normalised
                    space (units of the band's standard deviation); ``mean_RMSE`` averages
                    the ten bands. See :func:`aggregate_metrics` for the normaliser.
* ``<index>_R2``    pixel-wise R^2 (plus RMSE / MAE) between spectral indices computed from the
                    original and the reconstructed raw bands, pooled over all pixels:
                    NDVI = (B8 - B4) / (B8 + B4), NDWI = (B3 - B8) / (B3 + B8),
                    NDBI = (B11 - B8) / (B11 + B8).

Protocol of the paper: 128 px centre crop, mask ratio 0.75, seed 42, batch size 64, the
whole validation split (acquisitions 0-3), in the order given by a seeded permutation.
Masks are drawn per batch from the seeded generator of the evaluation device, so the
batch size is part of the protocol; the paper numbers were computed on a CUDA GPU.

The model needs the MAE pixel decoder, i.e. the full pre-training weights
``weights/spext_vitb8_s2_pretrain.safetensors`` (or a Stage II ``latest.pth`` training
checkpoint); the encoder-only release file is not sufficient.

Per-pixel spectral angles (on the evaluation device) and index maps (on the CPU) are kept
in memory for the final statistics; use ``--num_samples`` to evaluate a random subset.

Usage (reproduces Table 2):
    python evaluation/spectral_fidelity/evaluate_spectral_fidelity.py \\
        --checkpoint weights/spext_vitb8_s2_pretrain.safetensors \\
        --data_path /path/to/ssl4eo-s12/val \\
        --output_dir results/spectral_fidelity

``--data_path`` is the SSL4EO-S12 validation LMDB (a directory of ``*.lmdb`` shards or a
single LMDB), stored as 12-band S2L2A records like the pre-training data (``spext.data``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from spext.constants import S2_BANDS, S2_MEAN, S2_STD, SSL4EO_DROP_BANDS  # noqa: E402
from spext.data import SentinelLMDBDataset  # noqa: E402
from spext.model import VIT_CONFIGS, SPEXTPretrainModel  # noqa: E402
from spext.pretrained import load_state_dict, to_release_layout  # noqa: E402

# Normalised-difference indices (A - B) / (A + B) as (A, B) positions in ``S2_BANDS``.
_B3, _B4, _B8, _B11 = (S2_BANDS.index(b) for b in ("B3", "B4", "B8", "B11"))
SPECTRAL_INDICES = {
    "NDVI": (_B8, _B4),
    "NDWI": (_B3, _B8),
    "NDBI": (_B11, _B8),
}
SSL4EO_TIME_IDS = [0, 1, 2, 3]  # the four seasonal acquisitions


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────
class SSL4EOFidelityDataset(Dataset):
    """SSL4EO-S12 samples as ``{"bands": z-normalised, "bands_raw": raw}``, each (10, H, W).

    Centre-crops the stored bands, keeps the ten ``S2_BANDS`` and normalises them with the
    SSL4EO-S12 statistics used in pre-training.
    """

    def __init__(self, data_path, img_size: int = 128):
        self.ds = SentinelLMDBDataset(
            data_path,
            transform=transforms.CenterCrop(img_size),
            time_ids=SSL4EO_TIME_IDS,
            dropped_bands=SSL4EO_DROP_BANDS,
        )
        self.mean = torch.tensor(S2_MEAN, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(S2_STD, dtype=torch.float32).view(-1, 1, 1)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        raw = self.ds[idx]
        return {"bands": (raw - self.mean) / (self.std + 1e-8), "bands_raw": raw}


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────
def spectral_angle_mapper(orig: torch.Tensor, recon: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-vector spectral angle in degrees between (N, C) spectra."""
    dot = (orig * recon).sum(dim=-1)
    norm_o = orig.norm(dim=-1).clamp(min=eps)
    norm_r = recon.norm(dim=-1).clamp(min=eps)
    cos_sim = (dot / (norm_o * norm_r)).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos_sim))


def normalized_diff_index(img: torch.Tensor, band_a: int, band_b: int, eps: float = 1e-8) -> torch.Tensor:
    """(A - B) / (A + B) for (B, C, H, W) images, returns (B, H, W)."""
    a, b = img[:, band_a], img[:, band_b]
    return (a - b) / (a + b + eps)


def r_squared(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Coefficient of determination of ``y_pred`` w.r.t. ``y_true`` over all elements."""
    y_true, y_pred = y_true.flatten(), y_pred.flatten()
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return (1.0 - ss_res / ss_tot.clamp(min=1e-8)).item()


def unpatchify(patches: torch.Tensor, patch_size: int, in_chans: int, img_size: int) -> torch.Tensor:
    """Inverse of ``SPEXTMaskedAutoencoder.patchify``: (B, N, p*p*C) -> (B, C, H, W)."""
    p, c = patch_size, in_chans
    h = w = img_size // p
    x = patches.reshape(-1, h, w, p, p, c)
    return x.permute(0, 5, 1, 3, 2, 4).reshape(-1, c, h * p, w * p)


def aggregate_metrics(sam, band_se, n_masked_pixels, idx_orig, idx_recon) -> dict:
    """Reduces the per-batch accumulators of :func:`evaluate` to the reported metrics.

    ``per_band_RMSE`` is ``sqrt(sum of squared errors / n_masked_pixels)`` with
    ``n_masked_pixels`` as accumulated in :func:`evaluate` (paper protocol).
    """
    sam = torch.cat(sam)
    band_rmse = torch.sqrt(torch.stack(band_se).sum(dim=0) / max(n_masked_pixels, 1))
    results = {
        "SAM_mean_deg": sam.mean().item(),
        "SAM_std_deg": sam.std().item(),
        "SAM_median_deg": sam.median().item(),
        "per_band_RMSE": {band: band_rmse[i].item() for i, band in enumerate(S2_BANDS)},
        "mean_RMSE": band_rmse.mean().item(),
    }
    for name in SPECTRAL_INDICES:
        o, r = torch.cat(idx_orig[name]), torch.cat(idx_recon[name])
        results[f"{name}_R2"] = r_squared(o, r)
        results[f"{name}_RMSE"] = ((o - r) ** 2).mean().sqrt().item()
        results[f"{name}_MAE"] = (o - r).abs().mean().item()
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────
def load_pretrain_model(checkpoint, model_size: str, img_size: int, patch_size: int) -> SPEXTPretrainModel:
    """Builds :class:`SPEXTPretrainModel` and loads release (``*_pretrain.safetensors``) or
    Stage II training (``latest.pth``) weights."""
    state_dict = to_release_layout(load_state_dict(checkpoint))
    if not any(k.startswith("mae.decoder_") for k in state_dict):
        raise ValueError(
            f"{checkpoint} has no MAE decoder weights; use the full pre-training weights "
            "(spext_vitb8_s2_pretrain.safetensors) or a Stage II training checkpoint."
        )
    model = SPEXTPretrainModel(img_size=img_size, patch_size=patch_size, model_size=model_size)
    model.load_state_dict(state_dict, strict=True)
    return model.eval()


@torch.no_grad()
def evaluate(model: SPEXTPretrainModel, loader, mask_ratio: float, device, log_every: int = 50) -> dict:
    """Masked reconstruction of every batch in ``loader`` and the spectral-fidelity metrics."""
    mae = model.mae
    patch_size = mae.encoder.patch_size
    mean = torch.tensor(S2_MEAN, dtype=torch.float32).view(1, -1, 1, 1).to(device)
    std = torch.tensor(S2_STD, dtype=torch.float32).view(1, -1, 1, 1).to(device)

    sam, band_se = [], []
    idx_orig = {name: [] for name in SPECTRAL_INDICES}
    idx_recon = {name: [] for name in SPECTRAL_INDICES}
    n_masked_pixels = 0

    for step, batch in enumerate(loader, start=1):
        imgs = batch["bands"].to(device)
        imgs_raw = batch["bands_raw"].to(device)
        B, C, H, W = imgs.shape

        _, latent, mask, ids_restore = mae.encoder.forward_tokens(imgs, mask_ratio)
        pred = mae.forward_decoder(latent, ids_restore)

        # Masked patches from the prediction, visible patches from the input.
        target = mae.patchify(imgs)
        recon_patches = torch.where(mask.unsqueeze(-1).expand_as(target).bool(), pred, target)
        recon = unpatchify(recon_patches, patch_size, C, H)
        recon_raw = recon * std + mean

        hp, wp = H // patch_size, W // patch_size
        spatial_mask = (
            mask.reshape(B, hp, wp)
            .unsqueeze(1)
            .repeat_interleave(patch_size, dim=2)
            .repeat_interleave(patch_size, dim=3)
        )  # (B, 1, H, W), 1 = masked

        # SAM on raw digital numbers, masked pixels only.
        mask_flat = spatial_mask[:, 0].bool()
        for b in range(B):
            pix_o = imgs_raw[b, :, mask_flat[b]].T
            pix_r = recon_raw[b, :, mask_flat[b]].T
            if pix_o.shape[0] == 0:
                continue
            sam.append(spectral_angle_mapper(pix_o, pix_r))

        # Squared error in z-normalised space, masked pixels only.
        band_se.append(((imgs - recon) ** 2 * spatial_mask).sum(dim=(0, 2, 3)).cpu())
        # Paper protocol. spatial_mask has a single channel, so dividing by C makes the
        # reported RMSE sqrt(C) times the per-pixel RMSE over masked pixels.
        n_masked_pixels += spatial_mask.sum().item() / C

        # Spectral indices on raw digital numbers, all pixels.
        for name, (band_a, band_b) in SPECTRAL_INDICES.items():
            idx_orig[name].append(normalized_diff_index(imgs_raw, band_a, band_b).cpu())
            idx_recon[name].append(normalized_diff_index(recon_raw, band_a, band_b).cpu())

        if step % log_every == 0 or step == len(loader):
            print(f"[Fidelity] batch {step}/{len(loader)}", flush=True)

    return aggregate_metrics(sam, band_se, n_masked_pixels, idx_orig, idx_recon)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="spext_vitb8_s2_pretrain.safetensors or a Stage II latest.pth")
    ap.add_argument("--data_path", required=True, help="SSL4EO-S12 validation LMDB (shard directory or single LMDB)")
    ap.add_argument("--output_dir", default="results/spectral_fidelity")
    ap.add_argument("--model_size", default="vit_base", choices=sorted(VIT_CONFIGS))
    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--patch_size", type=int, default=8)
    ap.add_argument("--mask_ratio", type=float, default=0.75)
    ap.add_argument("--batch_size", type=int, default=64, help="Part of the protocol: masks are drawn per batch")
    ap.add_argument("--num_samples", type=int, default=None, help="Random subset size (default: whole split)")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if not 0.0 < args.mask_ratio <= 1.0:
        ap.error("--mask_ratio must be in (0, 1]")
    if args.num_samples is not None and args.num_samples < 1:
        ap.error("--num_samples must be positive")
    return args


def print_summary(res: dict):
    print(f"SAM   {res['SAM_mean_deg']:.2f} +/- {res['SAM_std_deg']:.2f} deg (median {res['SAM_median_deg']:.2f})")
    print(f"RMSE  {res['mean_RMSE']:.4f} (mean over bands)")
    print("      " + "  ".join(f"{b}={v:.4f}" for b, v in res["per_band_RMSE"].items()))
    for name in SPECTRAL_INDICES:
        print(f"{name}  R2={res[f'{name}_R2']:.4f}  RMSE={res[f'{name}_RMSE']:.4f}  MAE={res[f'{name}_MAE']:.4f}")


def main(argv=None):
    args = get_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = SSL4EOFidelityDataset(args.data_path, img_size=args.img_size)
    n = len(dataset) if args.num_samples is None else min(args.num_samples, len(dataset))
    indices = np.random.choice(len(dataset), n, replace=False)
    loader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    print(f"[Fidelity] {n} of {len(dataset)} samples, mask ratio {args.mask_ratio}, device {device}")

    model = load_pretrain_model(args.checkpoint, args.model_size, args.img_size, args.patch_size).to(device)
    t0 = time.time()
    metrics = evaluate(model, loader, args.mask_ratio, device)
    print(f"[Fidelity] Done in {time.time() - t0:.0f}s")
    print_summary(metrics)

    config = {**vars(args), "num_samples_evaluated": n, "num_samples_available": len(dataset)}
    config["torch_version"] = torch.__version__
    out_path = out_dir / "spectral_fidelity.json"
    with open(out_path, "w") as f:
        json.dump({"model": "SPEXT", "metrics": metrics, "config": config}, f, indent=2)
    print(f"[Fidelity] Results written to {out_path}")


if __name__ == "__main__":
    main()
