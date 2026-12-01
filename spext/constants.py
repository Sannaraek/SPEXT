"""Band definitions and normalisation statistics used by SPEXT."""

# SPEXT consumes 10 Sentinel-2 surface-reflectance bands in this order
# (B01, B09 and B10 are excluded).
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

# Central wavelengths (nm) of S2_BANDS. These parameterise the RBF spectral
# kernel and the Fourier wavelength features of the patch embedding.
S2_WAVELENGTHS_NM = [490.0, 560.0, 665.0, 705.0, 740.0, 783.0, 842.0, 865.0, 1610.0, 2190.0]

# Spectral families processed by separate grouped convolutions:
# Visible (B2-B4), Red-Edge/NIR (B5-B8A), SWIR (B11-B12).
S2_GROUPS = {"visible": (0, 3), "rededge_nir": (3, 8), "swir": (8, 10)}

# ---------------------------------------------------------------------------
# Pre-training statistics (raw digital numbers, applied before band dropping)
# ---------------------------------------------------------------------------

# SSL4EO-S12 S2L2A, 12 bands: B1 B2 B3 B4 B5 B6 B7 B8 B8A B9 B11 B12
SSL4EO_S2L2A_MEAN = [1793.243, 1924.863, 2184.553, 2340.936, 2671.402, 3240.082,
                     3468.412, 3563.244, 3627.704, 3711.071, 3416.714, 2849.625]
SSL4EO_S2L2A_STD = [1160.144, 1201.092, 1219.943, 1397.225, 1400.035, 1373.136,
                    1429.17, 1485.025, 1447.836, 1652.703, 1471.002, 1365.307]
SSL4EO_DROP_BANDS = [0, 9]  # B1, B9

# fMoW-Sentinel, 13 bands: B1 B2 B3 B4 B5 B6 B7 B8 B8A B9 B10 B11 B12
FMOW_S2_MEAN = [1370.19, 1184.38, 1120.77, 1136.26, 1263.74, 1645.40, 1846.87,
                1762.60, 1972.62, 582.73, 14.77, 1732.16, 1247.92]
FMOW_S2_STD = [633.15, 650.28, 712.13, 965.23, 948.98, 1108.07, 1258.36,
               1233.15, 1364.39, 472.38, 14.31, 1310.37, 1087.60]
FMOW_DROP_BANDS = [0, 9, 10]  # B1, B9, B10

# The SSL4EO statistics restricted to S2_BANDS. Use these to normalise your own
# Sentinel-2 L2A imagery (10 bands in S2_BANDS order) for inference.
S2_MEAN = [m for i, m in enumerate(SSL4EO_S2L2A_MEAN) if i not in SSL4EO_DROP_BANDS]
S2_STD = [s for i, s in enumerate(SSL4EO_S2L2A_STD) if i not in SSL4EO_DROP_BANDS]

# SPEXT was pre-trained on the SSL4EO-S12 v1.1 Zarr release, whose L2A digital numbers include
# the +1000 BOA_ADD_OFFSET of Sentinel-2 processing baseline >= 04.00 (DN = 10000 * reflectance
# + 1000), and the statistics above describe that data. Add this offset to L2A data from which it
# has been removed (DN = 10000 * reflectance) before normalising with S2_MEAN / S2_STD.
S2_L2A_OFFSET = 1000.0

# Frozen sentence encoder that defines the text embedding space (1024-d).
TEXT_ENCODER = "Qwen/Qwen3-Embedding-0.6B"
TEXT_DIM = 1024
