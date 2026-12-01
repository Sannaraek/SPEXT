"""SPEXT encoders for the PANGAEA benchmark (https://github.com/VMarsocci/pangaea-bench).

Copied into ``pangaea/encoders/`` by ``install.sh``. Requires the ``spext`` package
(``pip install -e <SPEXT repo>``) in the PANGAEA environment.

* ``SPEXT_S2_Encoder``      – the pre-trained 10-band Sentinel-2 model.
* ``SPEXT_Landsat_Encoder`` – cross-sensor transfer to the 6 HLS/Landsat bands: the RBF kernel
  and Fourier features are recomputed for the new wavelengths, the Visible and SWIR group
  convolutions and all other weights are transferred, and the single-band NIR group
  convolution is randomly initialised.

Only the patch tokens are passed to the decoder; the alignment token takes part in
attention (as in pre-training) but is dropped from the outputs.
"""

from logging import Logger
from pathlib import Path

import torch
import torch.nn as nn

from pangaea.encoders.base import Encoder
from spext.pos_embed import get_2d_sincos_pos_embed
from spext.pretrained import load_state_dict


class FlexibleSpectralPatchEmbed(nn.Module):
    """SPEXT patch embedding for an arbitrary set of band wavelengths and spectral groups.

    ``channel_groups`` lists the input-band indices of each group, e.g. for Sentinel-2
    ``[(0, 1, 2), (3, 4, 5, 6, 7), (8, 9)]`` (Visible, Red-Edge/NIR, SWIR).
    """

    def __init__(self, wavelengths, channel_groups, img_size=128, patch_size=8, embed_dim=768,
                 fourier_dim=128, rbf_sigma=80.0, no_rbf=False, no_spectral_modulation=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.no_rbf = no_rbf
        self.no_spectral_modulation = no_spectral_modulation
        self.num_patches = (img_size // patch_size) ** 2
        self.n_bands = len(wavelengths)
        self.channel_groups = [list(g) for g in channel_groups]

        self.group_convs = nn.ModuleList()
        for group in self.channel_groups:
            conv = nn.Conv2d(len(group), len(group) * embed_dim, patch_size, patch_size, bias=False)
            nn.init.kaiming_normal_(conv.weight, mode="fan_out")
            self.group_convs.append(conv)

        wl = torch.tensor(wavelengths, dtype=torch.float32)
        wl_norm = (wl - wl.mean()) / (wl.std() + 1e-6)
        freqs = 2.0 ** torch.linspace(0, 5, fourier_dim)
        ang = 2 * torch.pi * wl_norm[:, None] * freqs[None, :]
        self.register_buffer("fourier_feats", torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))

        diff = wl[:, None] - wl[None, :]
        kernel = torch.exp(-(diff**2) / (2 * rbf_sigma**2))
        self.register_buffer("spectral_kernel", kernel / (kernel.sum(dim=1, keepdim=True) + 1e-6))

        self.fourier_to_bias = nn.Linear(2 * fourier_dim, embed_dim)
        self.fourier_to_scale = nn.Linear(2 * fourier_dim, embed_dim)

    def forward(self, x):
        B = x.shape[0]
        x = torch.cat([conv(x[:, group]) for conv, group in zip(self.group_convs, self.channel_groups)], dim=1)
        x = x.flatten(2).transpose(1, 2).view(B, self.num_patches, self.n_bands, self.embed_dim)
        if not self.no_rbf:
            x = torch.einsum("bnid,ci->bncd", x, self.spectral_kernel)
        if not self.no_spectral_modulation:
            shape = (1, 1, self.n_bands, self.embed_dim)
            bias = self.fourier_to_bias(self.fourier_feats).view(shape)
            scale = (1.0 + torch.tanh(self.fourier_to_scale(self.fourier_feats))).view(shape)
            x = x * scale + bias
        return x.sum(dim=2)


class _SPEXTEncoder(Encoder):
    MODEL_NAME = ""
    WAVELENGTHS: list = []
    CHANNEL_GROUPS: list = []

    def __init__(self, encoder_weights: str | Path, input_size: int, input_bands: dict, output_layers: list,
                 output_dim: int | list, download_url: str, embed_dim: int = 768, patch_size: int = 8,
                 depth: int = 12, num_heads: int = 12, mlp_ratio: float = 4.0, rbf_sigma: float = 80.0,
                 no_rbf: bool = False, no_spectral_modulation: bool = False, rgb_only: bool = False):
        super().__init__(
            model_name=self.MODEL_NAME,
            encoder_weights=encoder_weights,
            input_bands=input_bands,
            input_size=input_size,
            embed_dim=embed_dim,
            output_dim=output_dim,
            output_layers=output_layers,
            multi_temporal=False,
            multi_temporal_output=False,
            pyramid_output=False,
            download_url=download_url,
        )
        self.output_layers = output_layers
        self.patch_size = patch_size
        # RGB-only ablation: inputs are dataset-normalised, so zeroing a band holds it at its mean.
        self.non_rgb = [i for i, wl in enumerate(self.WAVELENGTHS) if wl not in (490.0, 560.0, 665.0)] if rgb_only else []
        self.patch_embed = FlexibleSpectralPatchEmbed(
            self.WAVELENGTHS, self.CHANNEL_GROUPS, img_size=input_size, patch_size=patch_size,
            embed_dim=embed_dim, rbf_sigma=rbf_sigma, no_rbf=no_rbf, no_spectral_modulation=no_spectral_modulation,
        )
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=int(embed_dim * mlp_ratio),
                                       dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        pos_embed = get_2d_sincos_pos_embed(embed_dim, int(num_patches**0.5), cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        nn.init.normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, image):
        x = image["optical"].squeeze(2)  # (B, C, H, W)
        if self.non_rgb:
            x = x.clone()
            x[:, self.non_rgb] = 0.0
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:, :]
        cls = self.cls_token + self.pos_embed[:, :1, :]
        x = torch.cat([cls.expand(x.size(0), -1, -1), x], dim=1)

        grid = self.input_size // self.patch_size
        last = max(self.output_layers)
        output = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.output_layers:
                patches = x[:, 1:]
                if i == last:
                    patches = self.norm(patches)  # final LayerNorm, as in pre-training
                output.append(patches.permute(0, 2, 1).reshape(x.shape[0], -1, grid, grid).contiguous())
        return output

    def _source_state_dict(self):
        return {k: v for k, v in load_state_dict(self.encoder_weights).items() if not k.startswith("visionProj.")}

    def _load(self, loadable, missing, incompatible, logger):
        self.load_state_dict(loadable, strict=False)
        self.parameters_warning(missing, incompatible, logger)
        logger.info(f"[{self.MODEL_NAME}] loaded {len(loadable)} tensors from {self.encoder_weights}")


class SPEXT_S2_Encoder(_SPEXTEncoder):
    """Pre-trained SPEXT on the 10 Sentinel-2 bands (missing bands are zero-padded by PANGAEA)."""

    MODEL_NAME = "spext_s2"
    WAVELENGTHS = [490.0, 560.0, 665.0, 705.0, 740.0, 783.0, 842.0, 865.0, 1610.0, 2190.0]
    CHANNEL_GROUPS = [(0, 1, 2), (3, 4, 5, 6, 7), (8, 9)]

    def load_encoder_weights(self, logger: Logger) -> None:
        renames = {"patch_embed.conv_visible": "patch_embed.group_convs.0",
                   "patch_embed.conv_rededge": "patch_embed.group_convs.1",
                   "patch_embed.conv_swir": "patch_embed.group_convs.2"}
        source = {}
        for k, v in self._source_state_dict().items():
            for old, new in renames.items():
                k = k.replace(old, new)
            source[k] = v

        own = {**dict(self.named_parameters()), **dict(self.named_buffers())}
        loadable = {k: v for k, v in source.items() if k in own and v.shape == own[k].shape}
        params = dict(self.named_parameters())
        missing = {k: p.shape for k, p in params.items() if k not in source}
        incompatible = {k: (p.shape, source[k].shape) for k, p in params.items()
                        if k in source and source[k].shape != p.shape}
        self._load(loadable, missing, incompatible, logger)


class SPEXT_Landsat_Encoder(_SPEXTEncoder):
    """SPEXT transferred to HLS/Landsat: B2 (490), B3 (560), B4 (665), B8A (865), B11 (1610), B12 (2190)."""

    MODEL_NAME = "spext_landsat"
    WAVELENGTHS = [490.0, 560.0, 665.0, 865.0, 1610.0, 2190.0]
    CHANNEL_GROUPS = [(0, 1, 2), (3,), (4, 5)]

    def load_encoder_weights(self, logger: Logger) -> None:
        source = self._source_state_dict()
        params = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
        loadable, incompatible = {}, {}

        # Transformer blocks, norm, alignment token, positional embedding: direct transfer.
        for k, v in source.items():
            if k.startswith("patch_embed."):
                continue
            target = params.get(k, buffers.get(k))
            if target is None:
                continue
            if v.shape == target.shape:
                loadable[k] = v
            elif k in params:
                incompatible[k] = (target.shape, v.shape)

        # Visible and SWIR group convolutions and the FiLM projections transfer directly.
        # The spectral kernel and Fourier features stay recomputed for the Landsat wavelengths,
        # and the 1-band NIR convolution keeps its random initialisation.
        transfer = {"patch_embed.conv_visible.weight": "patch_embed.group_convs.0.weight",
                    "patch_embed.conv_swir.weight": "patch_embed.group_convs.2.weight"}
        for suffix in ("fourier_to_bias.weight", "fourier_to_bias.bias", "fourier_to_scale.weight", "fourier_to_scale.bias"):
            transfer[f"patch_embed.{suffix}"] = f"patch_embed.{suffix}"
        for src, dst in transfer.items():
            if src in source:
                if source[src].shape == params[dst].shape:
                    loadable[dst] = source[src]
                else:
                    incompatible[dst] = (params[dst].shape, source[src].shape)

        missing = {k: p.shape for k, p in params.items() if k not in loadable and k not in incompatible}
        logger.info(f"[{self.MODEL_NAME}] randomly initialised: {sorted(missing)}")
        self._load(loadable, missing, incompatible, logger)
