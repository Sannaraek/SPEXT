"""Visual-token arms of the RSVQAxBEN benchmark: the shared adapter, the RGB rendering and Llama3-MS-CLIP.

Every arm produces a (B, N, D) bag of patch tokens. The training harness gives all of them the same treatment: a
freshly initialised 2-layer MLP adapter to the language model's width, prefix injection through ``inputs_embeds``,
and the same LoRA configuration in the "+ LoRA" arms. The only exception is the "RGB (Qwen merger)" arm, which uses
Qwen3-VL's own pretrained merger instead of the adapter and is therefore not capacity-matched.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def render_rgb(bands_dn, percentile_clip=(2, 98)):
    """(10, H, W) L2A DN -> uint8 RGB (H, W, 3) from B04, B03, B02, percentile-stretched per channel."""
    rgb = bands_dn[[2, 1, 0]].numpy().astype(np.float32)
    out = np.zeros_like(rgb)
    for i in range(3):
        lo, hi = np.percentile(rgb[i], percentile_clip)
        out[i] = np.clip((rgb[i] - lo) / max(hi - lo, 1e-6), 0, 1)
    return (out.transpose(1, 2, 0) * 255).astype(np.uint8)


class Projection(nn.Module):
    """The adapter shared by every arm: Linear, GELU, Linear, LayerNorm."""

    def __init__(self, in_dim, out_dim=4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim), nn.GELU(),
            nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim),
        )

    def forward(self, x):
        return self.net(x)


class MsclipArm:
    """Llama3-MS-CLIP ViT-B/16 with a 10-band patch embedding. Returns the 196 patch tokens (CLS dropped)."""
    token_dim = 768
    needs_projection = True

    def __init__(self, weights, device):
        import open_clip
        model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained=None)
        v = model.visual
        old = v.conv1
        v.conv1 = nn.Conv2d(10, old.out_channels, kernel_size=old.kernel_size,
                            stride=old.stride, padding=old.padding,
                            bias=old.bias is not None)
        sd = torch.load(weights, map_location="cpu")
        sd = sd.get("state_dict", sd)
        clean = {}
        for k, val in sd.items():
            for pre in ("clip_base_model.model.", "module.", "model."):
                if k.startswith(pre):
                    k = k[len(pre):]
                    break
            clean[k] = val
        model.load_state_dict(clean, strict=False)
        self.visual = model.visual.to(device).eval()
        for p in self.visual.parameters():
            p.requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def tokens(self, bands_norm, **_):
        v = self.visual
        x = bands_norm.to(self.device)
        if x.shape[-1] != 224:                           # the ViT-B/16 expects 224 px
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
        x = v.conv1(x).flatten(2).transpose(1, 2)
        cls = v.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1) + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x)
        x = v.transformer(x)
        x = v.ln_post(x)
        return x[:, 1:]
