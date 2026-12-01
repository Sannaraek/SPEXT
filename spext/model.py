"""SPEXT model definitions.

* :class:`SpectralPatchEmbed`   – wavelength-parameterised patch embedding (paper Sec. 3.1).
* :class:`SPEXTEncoder`         – ViT encoder producing patch tokens (dense tasks, VLM input)
                                  and the alignment token (retrieval). This is the released model.
* :class:`SPEXTMaskedAutoencoder` – encoder + pixel decoder (Stage I, and the MAE branch of Stage II).
* :class:`LatentMTPDecoder`     – Latent Masked Text Prediction decoder (paper Sec. 3.2).
* :class:`SPEXTPretrainModel`   – Stage II model: MAE + MTP + alignment-token ITC (paper Sec. 3.3-3.4).

Parameter names are kept identical to the released checkpoints, so
``SPEXTEncoder().load_state_dict(torch.load(...))`` works with ``strict=True``.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import S2_WAVELENGTHS_NM, TEXT_DIM
from .pos_embed import get_1d_sincos_pos_embed_from_grid, get_2d_sincos_pos_embed

VIT_CONFIGS = {
    "vit_base": dict(embed_dim=768, depth=12, num_heads=12),
    "vit_large": dict(embed_dim=1024, depth=24, num_heads=16),
}


# ─────────────────────────────────────────────────────────────────────────────
# Wavelength-parameterised patch embedding
# ─────────────────────────────────────────────────────────────────────────────
class SpectralPatchEmbed(nn.Module):
    """Grouped band convolutions -> RBF spectral mixing -> Fourier-feature FiLM -> band sum.

    Input: (B, 10, H, W) Sentinel-2 bands in ``constants.S2_BANDS`` order.
    Output: (B, N, D) patch embeddings.
    """

    def __init__(
        self,
        img_size: int = 128,
        patch_size: int = 8,
        embed_dim: int = 768,
        fourier_dim: int = 128,
        rbf_sigma: float = 80.0,
        no_rbf: bool = False,
        no_spectral_modulation: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.no_rbf = no_rbf
        self.no_spectral_modulation = no_spectral_modulation
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.num_bands = len(S2_WAVELENGTHS_NM)

        # 1. Grouped spectral projection: Visible (3), Red-Edge/NIR (5), SWIR (2)
        self.conv_visible = nn.Conv2d(3, 3 * embed_dim, patch_size, patch_size, bias=False)
        self.conv_rededge = nn.Conv2d(5, 5 * embed_dim, patch_size, patch_size, bias=False)
        self.conv_swir = nn.Conv2d(2, 2 * embed_dim, patch_size, patch_size, bias=False)
        for m in (self.conv_visible, self.conv_rededge, self.conv_swir):
            nn.init.kaiming_normal_(m.weight, mode="fan_out")

        wl = torch.tensor(S2_WAVELENGTHS_NM, dtype=torch.float32)

        # 2. Fourier features of the (standardised) central wavelengths
        wl_norm = (wl - wl.mean()) / (wl.std() + 1e-6)
        freqs = 2.0 ** torch.linspace(0, 5, fourier_dim)
        ang = 2 * torch.pi * wl_norm[:, None] * freqs[None, :]
        self.register_buffer("fourier_feats", torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))

        # 3. Row-stochastic RBF kernel on raw nanometres, so sigma has physical meaning
        diff = wl[:, None] - wl[None, :]
        kernel = torch.exp(-(diff**2) / (2 * rbf_sigma**2))
        kernel = kernel / (kernel.sum(dim=1, keepdim=True) + 1e-6)
        self.register_buffer("spectral_kernel", kernel)

        # 4. Wavelength-conditioned FiLM parameters
        self.fourier_to_bias = nn.Linear(2 * fourier_dim, embed_dim)
        self.fourier_to_scale = nn.Linear(2 * fourier_dim, embed_dim)

    def _compute_bias_scale(self):
        bias = self.fourier_to_bias(self.fourier_feats)
        scale = 1.0 + torch.tanh(self.fourier_to_scale(self.fourier_feats))
        shape = (1, 1, self.num_bands, self.embed_dim)
        return bias.view(shape), scale.view(shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        y_vis = self.conv_visible(x[:, 0:3])
        y_re = self.conv_rededge(x[:, 3:8])
        y_sw = self.conv_swir(x[:, 8:10])

        x = torch.cat([y_vis, y_re, y_sw], dim=1)  # (B, 10*D, H', W')
        x = x.flatten(2).transpose(1, 2).view(B, self.num_patches, self.num_bands, self.embed_dim)

        if not self.no_rbf:
            x = torch.einsum("bnid,ci->bncd", x, self.spectral_kernel)
        if not self.no_spectral_modulation:
            bias, scale = self._compute_bias_scale()
            x = x * scale + bias

        return x.sum(dim=2)  # (B, N, D)


class VisionTextProjection(nn.Module):
    """LayerNorm + bias-free linear map between feature spaces."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim, eps=1e-6)
        self.proj = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x):
        return self.proj(self.norm(x))


def _transformer_layer(dim, num_heads, mlp_ratio):
    return nn.TransformerEncoderLayer(
        d_model=dim,
        nhead=num_heads,
        dim_feedforward=int(dim * mlp_ratio),
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )


def _init_linear_and_norm(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


def random_masking(x: torch.Tensor, mask_ratio: float):
    """Per-sample random masking by shuffling. Returns kept tokens, binary mask (1 = removed), restore ids."""
    N, L, D = x.shape
    len_keep = int(L * (1 - mask_ratio))
    noise = torch.rand(N, L, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :len_keep]
    x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))

    mask = torch.ones([N, L], device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, 1, ids_restore)
    return x_masked, mask, ids_restore


# ─────────────────────────────────────────────────────────────────────────────
# Encoder (released model)
# ─────────────────────────────────────────────────────────────────────────────
class SPEXTEncoder(nn.Module):
    """SPEXT ViT encoder with a dual output.

    * ``patch_tokens``        (B, N, D): LayerNorm-ed patch features for dense prediction / VLM input.
    * ``alignment_embedding`` (B, 1024): alignment token projected into the frozen
      Qwen3-Embedding space; compare with sentence embeddings by cosine similarity.
    """

    def __init__(
        self,
        img_size: int = 128,
        patch_size: int = 8,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        text_dim: int = TEXT_DIM,
        rbf_sigma: float = 80.0,
        no_rbf: bool = False,
        no_spectral_modulation: bool = False,
        with_alignment_head: bool = True,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.patch_embed = SpectralPatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            rbf_sigma=rbf_sigma,
            no_rbf=no_rbf,
            no_spectral_modulation=no_spectral_modulation,
        )
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))  # the alignment token
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)
        self.blocks = nn.ModuleList([_transformer_layer(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.visionProj = VisionTextProjection(embed_dim, text_dim) if with_alignment_head else None

        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_2d_sincos_pos_embed(self.embed_dim, int(self.patch_embed.num_patches**0.5), cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        nn.init.normal_(self.cls_token, std=0.02)
        self.apply(_init_linear_and_norm)

    @property
    def grid_size(self):
        return self.patch_embed.grid_size

    def forward_tokens(self, imgs: torch.Tensor, mask_ratio: float = 0.0):
        """Runs the encoder, optionally on a random subset of patches (MAE pre-training).

        Returns ``(cls, patches, mask, ids_restore)`` where ``cls`` is the raw alignment token
        and ``patches`` are the LayerNorm-ed patch tokens. ``mask``/``ids_restore`` are None
        when ``mask_ratio == 0`` (patches then keep their spatial order).
        """
        x = self.patch_embed(imgs)
        x = x + self.pos_embed[:, 1:, :]
        mask = ids_restore = None
        if mask_ratio > 0:
            x, mask, ids_restore = random_masking(x, mask_ratio)

        cls = self.cls_token + self.pos_embed[:, :1, :]
        x = torch.cat([cls.expand(x.size(0), -1, -1), x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return x[:, 0, :], self.norm(x[:, 1:, :]), mask, ids_restore

    def forward(self, imgs: torch.Tensor) -> dict:
        cls, patches, _, _ = self.forward_tokens(imgs)
        return {
            "patch_tokens": patches,
            "alignment_embedding": self.visionProj(cls) if self.visionProj is not None else None,
        }

    @torch.no_grad()
    def encode_image(self, imgs: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Alignment embedding for text-to-image retrieval, shape (B, 1024)."""
        emb = self.forward(imgs)["alignment_embedding"]
        if emb is None:
            raise RuntimeError("Encoder was built without the alignment head (with_alignment_head=False).")
        return F.normalize(emb, dim=-1) if normalize else emb

    @torch.no_grad()
    def patch_feature_map(self, imgs: torch.Tensor) -> torch.Tensor:
        """Patch tokens reshaped to a (B, D, H/p, W/p) feature map."""
        patches = self.forward(imgs)["patch_tokens"]
        h, w = self.grid_size
        return patches.transpose(1, 2).reshape(patches.shape[0], self.embed_dim, h, w)

    def load_stage1_weights(self, path: str, verbose: bool = True):
        """Loads an encoder checkpoint, skipping decoder/projection keys and
        interpolating the positional embedding if the input size differs."""
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state_dict, dict) and "model" in state_dict:
            state_dict = state_dict["model"]
        encoder_sd = {}
        for k, v in state_dict.items():
            if "decoder" in k or "mask_token" in k or "visionProj" in k:
                continue
            k = k.replace("module.", "")
            if k == "pos_embed":
                v = interpolate_pos_embed(v, self.pos_embed)
            encoder_sd[k] = v
        msg = self.load_state_dict(encoder_sd, strict=False)
        if verbose:
            print(f"[Init] Loaded encoder weights from {path}; missing keys: {msg.missing_keys}")
        return msg


def interpolate_pos_embed(ckpt_pos_embed: torch.Tensor, model_pos_embed: torch.Tensor) -> torch.Tensor:
    """Bicubically resizes a (1, 1+N, D) positional embedding to the model's patch grid."""
    n_old = ckpt_pos_embed.shape[1] - 1
    n_new = model_pos_embed.shape[1] - 1
    if n_old == n_new:
        return ckpt_pos_embed
    print(f"[Init] Interpolating pos_embed: {n_old} patches -> {n_new} patches")
    D = ckpt_pos_embed.shape[-1]
    cls_tok, pos_tokens = ckpt_pos_embed[:, :1, :], ckpt_pos_embed[:, 1:, :]
    gs_old, gs_new = int(math.sqrt(n_old)), int(math.sqrt(n_new))
    pos_tokens = pos_tokens.reshape(1, gs_old, gs_old, D).permute(0, 3, 1, 2)
    pos_tokens = F.interpolate(pos_tokens, size=(gs_new, gs_new), mode="bicubic", align_corners=False)
    pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
    return torch.cat((cls_tok, pos_tokens), dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# Masked autoencoder (Stage I; MAE branch of Stage II)
# ─────────────────────────────────────────────────────────────────────────────
class DecoderBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.layer = _transformer_layer(dim, num_heads, mlp_ratio)
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        return self.norm(self.layer(x))


class SPEXTMaskedAutoencoder(nn.Module):
    """SPEXT encoder + lightweight pixel decoder, trained with masked reconstruction.

    ``band_drop`` enables the spatially varying spectral-group dropout used in Stage I:
    for each patch, the Red-Edge/NIR and SWIR groups are zeroed with probability
    ``band_drop`` (Visible with ``0.1 * band_drop``), keeping at least one group per patch.
    The reconstruction target is always the un-dropped image.

    ``legacy_token_order`` reproduces the Stage I run behind the released weights, whose
    decoder scattered visible tokens to ``ids_restore[:, :L_vis]`` instead of their true
    positions ``ids_shuffle[:, :L_vis]``. Leave it off for standard MAE behaviour (Stage II
    always used the standard ordering).
    """

    def __init__(
        self,
        encoder: SPEXTEncoder,
        decoder_embed_dim: int = 512,
        decoder_depth: int = 4,
        decoder_num_heads: int = 16,
        mlp_ratio: float = 4.0,
        in_chans: int = 10,
        norm_pix_loss: bool = False,
        band_drop: float = 0.0,
        legacy_token_order: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.in_chans = in_chans
        self.norm_pix_loss = norm_pix_loss
        self.band_drop = band_drop
        self.legacy_token_order = legacy_token_order
        patch_size = encoder.patch_size
        num_patches = encoder.patch_embed.num_patches

        self.decoder_embed = nn.Linear(encoder.embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, decoder_embed_dim), requires_grad=False)
        self.decoder_blocks = nn.ModuleList(
            [DecoderBlock(decoder_embed_dim, decoder_num_heads, mlp_ratio) for _ in range(decoder_depth)]
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim, eps=1e-6)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * in_chans)

        dec_pos = get_2d_sincos_pos_embed(decoder_embed_dim, int(num_patches**0.5), cls_token=False)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(dec_pos).float().unsqueeze(0))
        nn.init.normal_(self.mask_token, std=0.02)
        for module in (self.decoder_embed, self.decoder_blocks, self.decoder_norm, self.decoder_pred):
            module.apply(_init_linear_and_norm)

    def patchify(self, imgs):
        p = self.encoder.patch_size
        c = imgs.shape[1]
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], c, h, p, w, p)
        return torch.einsum("nchpwq->nhwpqc", x).reshape(imgs.shape[0], h * w, p**2 * c)

    def spectral_group_dropout(self, x):
        if not self.training or self.band_drop <= 0.0 or x.shape[1] != 10:
            return x
        B, _, H, W = x.shape
        P = self.encoder.patch_size
        h, w = H // P, W // P

        probs = torch.tensor([0.1 * self.band_drop, self.band_drop, self.band_drop], device=x.device).view(1, 3, 1, 1)
        keep = torch.rand(B, 3, h, w, device=x.device) > probs

        # Guarantee at least one active spectral group per patch.
        all_dropped = keep.sum(dim=1, keepdim=True) == 0
        if all_dropped.any():
            rescue = torch.zeros_like(keep)
            rescue.scatter_(1, torch.randint(0, 3, (B, 1, h, w), device=x.device), True)
            keep = keep | (rescue & all_dropped)

        keep = keep.repeat_interleave(P, dim=2).repeat_interleave(P, dim=3).to(x.dtype)
        out = x.clone()
        out[:, 0:3] *= keep[:, 0:1]
        out[:, 3:8] *= keep[:, 1:2]
        out[:, 8:10] *= keep[:, 2:3]
        return out

    def forward_decoder(self, latent, ids_restore):
        x = self.decoder_embed(latent)
        B, L_vis, D = x.shape
        L_full = ids_restore.shape[1]
        if self.legacy_token_order:
            mask_tokens = self.mask_token.to(x.dtype).expand(B, L_full - L_vis, D)
            full = torch.zeros(B, L_full, D, device=x.device, dtype=x.dtype)
            full.scatter_(1, ids_restore[:, :L_vis].unsqueeze(-1).expand(-1, -1, D), x)
            full.scatter_(1, ids_restore[:, L_vis:].unsqueeze(-1).expand(-1, -1, D), mask_tokens)
            x = full + self.decoder_pos_embed.to(x.dtype)
        else:
            x = torch.cat([x, self.mask_token.expand(B, L_full - L_vis, D)], dim=1)
            x = torch.gather(x, 1, ids_restore.unsqueeze(-1).expand(-1, -1, D))
            x = x + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        return self.decoder_pred(self.decoder_norm(x))

    def forward_loss(self, imgs, pred, mask):
        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.0e-6) ** 0.5
        loss = ((pred - target) ** 2).mean(dim=-1)  # per-patch MSE
        return (loss * mask).sum() / mask.sum().clamp(min=1.0)  # masked patches only

    def forward(self, imgs, mask_ratio: float = 0.9):
        cls, latent, mask, ids_restore = self.encoder.forward_tokens(self.spectral_group_dropout(imgs), mask_ratio)
        pred = self.forward_decoder(latent, ids_restore)
        loss = self.forward_loss(imgs, pred, mask)
        return loss, pred, mask, cls, latent


# ─────────────────────────────────────────────────────────────────────────────
# Latent Masked Text Prediction
# ─────────────────────────────────────────────────────────────────────────────
class CrossAttnBlock(nn.Module):
    """Pre-norm block: self-attention over sentence slots, cross-attention into visual patches, MLP."""

    def __init__(self, dim, num_heads=4, mlp_ratio=4.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(dim, eps=1e-6)
        self.ln2 = nn.LayerNorm(dim, eps=1e-6)
        self.ln3 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, q, mem, key_padding_mask=None):
        x = self.ln1(q)
        q = q + self.self_attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)[0]
        x = self.ln2(q)
        q = q + self.cross_attn(x, mem, mem, need_weights=False)[0]
        return q + self.mlp(self.ln3(q))


class LatentMTPDecoder(nn.Module):
    """Reconstructs masked sentence embeddings from visible ones and the visual patches.

    Each sequence position is one whole sentence embedded by the frozen text encoder:
    ``[caption_1, ..., caption_k, address]``. The last valid position (the geographic anchor)
    uses its own learnable mask vector.
    """

    def __init__(self, dim, n_blocks=4, n_heads=16, mlp_ratio=4.0, max_len=128, text_dim=TEXT_DIM):
        super().__init__()
        self.blocks = nn.ModuleList([CrossAttnBlock(dim, n_heads, mlp_ratio) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(dim, eps=1e-6)
        self.pred = nn.Linear(dim, text_dim)
        self.mask_sent = nn.Parameter(torch.zeros(1, 1, dim))
        self.mask_addr = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.mask_sent, std=0.02)
        nn.init.normal_(self.mask_addr, std=0.02)
        pos = get_1d_sincos_pos_embed_from_grid(dim, np.arange(max_len))
        self.register_buffer("pos_embed", torch.from_numpy(pos).float().unsqueeze(0), persistent=False)

    def forward(self, vis_tokens, sent_tokens, mask_idx, lengths):
        B, L, _ = sent_tokens.shape
        device = sent_tokens.device
        pad_mask = torch.arange(L, device=device).unsqueeze(0) >= lengths.unsqueeze(1)
        addr_pos = torch.zeros(B, L, dtype=torch.bool, device=device)
        addr_pos.scatter_(1, (lengths - 1).unsqueeze(1), True)

        mask_tok = torch.where(addr_pos.unsqueeze(-1), self.mask_addr.expand(B, L, -1), self.mask_sent.expand(B, L, -1))
        q = torch.where(mask_idx.unsqueeze(-1), mask_tok, sent_tokens) + self.pos_embed[:, :L, :].to(device)
        for blk in self.blocks:
            q = blk(q, vis_tokens, key_padding_mask=pad_mask)
        return self.pred(self.ln_out(q)).masked_fill(pad_mask.unsqueeze(-1), 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Stage II model
# ─────────────────────────────────────────────────────────────────────────────
class SPEXTPretrainModel(nn.Module):
    """Stage II objective: ``alpha * L_MAE + beta * L_MTP + gamma * L_ITC``.

    * MAE: pixel reconstruction of masked patches (``mask_ratio`` of the visual stream).
    * MTP: reconstruct ``mask_ratio_mtp`` of the sentence embeddings by cross-attending to
      the patch tokens; loss is ``(1 - cos) + 0.25 * MSE`` on masked positions.
    * ITC: aligns the projected alignment token with the holistic caption+address embedding;
      loss is ``1 - cos`` (positive pairs only, no in-batch negatives).

    ``itc_on="pooled_patches"`` is the *coupled* ablation: no alignment head, and ITC is
    applied to a projection of the mean-pooled patch tokens, i.e. to the dense stream.
    ``mtp_global=True`` makes the MTP decoder attend to one mean-pooled visual token
    instead of the patch sequence.
    """

    def __init__(
        self,
        img_size: int = 128,
        patch_size: int = 8,
        model_size: str = "vit_base",
        decoder_embed_dim: int = 512,
        decoder_depth: int = 4,
        decoder_num_heads: int = 16,
        mtp_blocks: int = 4,
        mtp_heads: int = 16,
        alpha_mae: float = 0.4,
        beta_mtp: float = 0.3,
        gamma_itc: float = 0.3,
        mask_ratio: float = 0.9,
        mask_ratio_mtp: float = 0.5,
        norm_pix_loss: bool = False,
        text_dim: int = TEXT_DIM,
        rbf_sigma: float = 80.0,
        no_rbf: bool = False,
        no_spectral_modulation: bool = False,
        itc_on: str = "alignment_token",
        mtp_global: bool = False,
    ):
        super().__init__()
        if itc_on not in ("alignment_token", "pooled_patches"):
            raise ValueError(f"itc_on must be 'alignment_token' or 'pooled_patches', got {itc_on!r}")
        vit = VIT_CONFIGS[model_size]
        self.alpha_mae, self.beta_mtp, self.gamma_itc = alpha_mae, beta_mtp, gamma_itc
        self.mask_ratio, self.mask_ratio_mtp = mask_ratio, mask_ratio_mtp
        self.text_dim = text_dim
        self.itc_on = itc_on
        self.mtp_global = mtp_global

        encoder = SPEXTEncoder(
            img_size=img_size,
            patch_size=patch_size,
            text_dim=text_dim,
            rbf_sigma=rbf_sigma,
            no_rbf=no_rbf,
            no_spectral_modulation=no_spectral_modulation,
            with_alignment_head=itc_on == "alignment_token",
            **vit,
        )
        self.mae = SPEXTMaskedAutoencoder(
            encoder,
            decoder_embed_dim=decoder_embed_dim,
            decoder_depth=decoder_depth,
            decoder_num_heads=decoder_num_heads,
            norm_pix_loss=norm_pix_loss,
        )
        self.sent_decoder = LatentMTPDecoder(dim=vit["embed_dim"], n_blocks=mtp_blocks, n_heads=mtp_heads, text_dim=text_dim)
        self.sentenceProj = VisionTextProjection(text_dim, vit["embed_dim"])
        if itc_on == "pooled_patches":
            self.pooledProj = VisionTextProjection(vit["embed_dim"], text_dim)

    @property
    def encoder(self) -> SPEXTEncoder:
        return self.mae.encoder

    def set_encoder_frozen(self, frozen: bool = True):
        """Freezes the ViT backbone (patch embed, blocks, norm, alignment token).
        Decoders and the alignment projection stay trainable."""
        enc = self.encoder
        for module in (enc.patch_embed, enc.blocks, enc.norm):
            for p in module.parameters():
                p.requires_grad = not frozen
        enc.cls_token.requires_grad = not frozen

    @staticmethod
    def cos_mse_loss(pred, target, lambda_c=1.0, lambda_m=0.25, eps=1e-8):
        pred_n = pred / (pred.norm(dim=-1, keepdim=True) + eps)
        tgt_n = target / (target.norm(dim=-1, keepdim=True) + eps)
        cos = 1.0 - (pred_n * tgt_n).sum(-1)
        mse = (pred - target).pow(2).mean(-1)
        return lambda_c * cos + lambda_m * mse

    @staticmethod
    def alignment_loss(img_emb, text_emb):
        return (1.0 - (F.normalize(img_emb, dim=-1) * F.normalize(text_emb, dim=-1)).sum(dim=-1)).mean()

    def _mtp_mask(self, lengths, max_len, device):
        """Random ``mask_ratio_mtp`` mask over valid positions, forcing >=1 masked and >=1 visible slot."""
        B = lengths.shape[0]
        nonpad = torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        mask = (torch.rand(B, max_len, device=device) < self.mask_ratio_mtp) & nonpad

        n_masked = mask.sum(dim=1)
        has_tokens = lengths > 0
        all_masked = (n_masked == lengths) & has_tokens
        none_masked = (n_masked == 0) & has_tokens

        rand_pos = (torch.rand(B, device=device) * lengths.float().clamp(min=1)).long()
        rand_pos = rand_pos.clamp(max=(lengths - 1).clamp(min=0))
        one_hot = torch.zeros_like(mask)
        one_hot.scatter_(1, rand_pos.unsqueeze(1), True)

        mask = mask & ~(all_masked.unsqueeze(1) & one_hot)
        mask = mask | (none_masked.unsqueeze(1) & one_hot)
        return mask, nonpad

    def forward(self, imgs, captions, cap_lengths, address, combined_emb):
        """
        Args:
            imgs:         (B, 10, H, W) normalised Sentinel-2 bands
            captions:     (B, K, 1024) per-sentence caption embeddings, zero-padded
            cap_lengths:  (B,) number of valid caption sentences
            address:      (B, 1024) geographic-anchor sentence embedding
            combined_emb: (B, 1024) embedding of "caption + address" (ITC target)
        """
        device = imgs.device
        B = imgs.size(0)

        # 1. Masked image modelling
        loss_mae, _, _, cls, patches = self.mae(imgs, mask_ratio=self.mask_ratio)

        # 2. Latent MTP over [captions..., address]
        max_cap = captions.size(1)
        lengths = cap_lengths + 1
        max_len = max_cap + 1
        seq = torch.zeros(B, max_len, self.text_dim, device=device)
        seq[:, :max_cap, :] = captions
        seq.scatter_(1, cap_lengths.view(B, 1, 1).expand(-1, 1, self.text_dim), address.unsqueeze(1))

        mask, nonpad = self._mtp_mask(lengths, max_len, device)
        # mtp_global ablation: decoder only sees one mean-pooled visual token (no spatial correspondence).
        vis_mem = patches.mean(dim=1, keepdim=True) if self.mtp_global else patches
        preds = self.sent_decoder(vis_mem, self.sentenceProj(seq), mask, lengths)

        valid = mask & nonpad
        if valid.any():
            loss_mtp = self.cos_mse_loss(preds[valid], seq[valid]).mean()
        else:
            loss_mtp = torch.tensor(0.0, device=device, requires_grad=True)

        # 3. ITC: on the alignment token (decoupled) or on pooled patch tokens (coupled ablation)
        if self.itc_on == "alignment_token":
            img_emb = self.encoder.visionProj(cls)
        else:
            img_emb = self.pooledProj(patches.mean(dim=1))
        loss_itc = self.alignment_loss(img_emb, combined_emb)

        total = self.alpha_mae * loss_mae + self.beta_mtp * loss_mtp + self.gamma_itc * loss_itc
        return {"total": total, "mae": loss_mae.detach(), "mtp": loss_mtp.detach(), "itc": loss_itc.detach()}
