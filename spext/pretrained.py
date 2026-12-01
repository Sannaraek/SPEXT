"""Loading and exporting SPEXT weights."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from .model import SPEXTEncoder


_ENCODER_PREFIXES = ("cls_token", "pos_embed", "patch_embed.", "blocks.", "norm.", "visionProj.")


def to_release_layout(state_dict: dict) -> dict:
    """Converts a checkpoint of the original research code (``module.mae.cls_token`` ...)
    to the ``SPEXTPretrainModel`` layout (``mae.encoder.cls_token`` ...)."""
    out = {}
    for k, v in state_dict.items():
        k = k.replace("module.", "")
        if k.startswith("mae.") and not k.startswith("mae.encoder.") and k[4:].startswith(_ENCODER_PREFIXES):
            k = "mae.encoder." + k[4:]
        out[k] = v
    return out


def load_state_dict(path) -> dict:
    """Reads a state dict from ``.safetensors`` or ``.pth`` (plain or wrapped in ``{"model": ...}``)."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    return {k.replace("module.", ""): v for k, v in state_dict.items()}


HF_REPO = "sannara/SPEXT"                # Hugging Face model repository that hosts the released weights
RELEASED = ("spext_vitb8_s2", "spext_vitb8_s2_pretrain")


def download_weights(name: str = "spext_vitb8_s2", repo_id: str = HF_REPO, revision: str | None = None) -> Path:
    """Downloads ``<name>.safetensors`` from the Hugging Face Hub (cached) and returns its local path.
    Needs the ``huggingface_hub`` package."""
    if name not in RELEASED:
        raise ValueError(f"unknown weights {name!r}, expected one of {RELEASED}")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=f"{name}.safetensors", revision=revision))


def load_spext(checkpoint="spext_vitb8_s2", device="cpu", img_size: int = 128, **encoder_kwargs) -> SPEXTEncoder:
    """Builds a ViT-B/8 SPEXT encoder and loads pre-trained weights.

    ``checkpoint`` is a local ``.safetensors``/``.pth`` file, or the name of a released file
    (``"spext_vitb8_s2"``), which is then downloaded from the Hugging Face Hub.
    Checkpoints without the alignment projection (``visionProj.*``) yield an encoder
    with ``with_alignment_head=False`` (dense features only).
    """
    if str(checkpoint) in RELEASED and not Path(str(checkpoint)).exists():
        checkpoint = download_weights(str(checkpoint))
    state_dict = load_state_dict(checkpoint)
    with_head = any(k.startswith("visionProj.") for k in state_dict)
    model = SPEXTEncoder(img_size=img_size, with_alignment_head=with_head, **encoder_kwargs)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def export_release_weights(pretrain_state_dict: dict, out_dir, name: str = "spext_vitb8_s2",
                           include_pretrain: bool = True, metadata: dict | None = None) -> list[Path]:
    """Writes the encoder (``<name>.safetensors``) and, optionally, the full pre-training
    weights (``<name>_pretrain.safetensors``) from a ``SPEXTPretrainModel`` state dict,
    plus a ``SHA256SUMS`` file."""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "mae.encoder."
    state = {k: v.detach().cpu().contiguous() for k, v in pretrain_state_dict.items()}
    encoder = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    metadata = {k: str(v) for k, v in (metadata or {}).items()}

    written = [out_dir / f"{name}.safetensors"]
    save_file(encoder, str(written[0]), metadata=metadata)
    if include_pretrain:
        written.append(out_dir / f"{name}_pretrain.safetensors")
        save_file(state, str(written[1]), metadata=metadata)

    with open(out_dir / "SHA256SUMS", "w") as f:
        for path in written:
            f.write(f"{_sha256(path)}  {path.name}\n")
    return written
