"""SPEXT: a decoupled multi-spectral foundation model for Earth Observation."""

from .constants import S2_BANDS, S2_L2A_OFFSET, S2_MEAN, S2_STD, S2_WAVELENGTHS_NM, TEXT_ENCODER
from .model import (
    LatentMTPDecoder,
    SpectralPatchEmbed,
    SPEXTEncoder,
    SPEXTMaskedAutoencoder,
    SPEXTPretrainModel,
)
from .pretrained import download_weights, load_spext, load_state_dict

__version__ = "1.0.0"

__all__ = [
    "S2_BANDS",
    "S2_L2A_OFFSET",
    "S2_MEAN",
    "S2_STD",
    "S2_WAVELENGTHS_NM",
    "TEXT_ENCODER",
    "LatentMTPDecoder",
    "SpectralPatchEmbed",
    "SPEXTEncoder",
    "SPEXTMaskedAutoencoder",
    "SPEXTPretrainModel",
    "download_weights",
    "load_spext",
    "load_state_dict",
]
