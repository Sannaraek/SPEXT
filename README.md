# SPEXT: A Decoupled Multi-Spectral Foundation Model for Earth Observation and Vision-Language Grounding

SPEXT is a ViT-B/8 foundation model for 10-band Sentinel-2 imagery. One forward pass produces two outputs:

* **Patch tokens** for dense prediction (segmentation, change detection) and as visual input to a VLM.
* An **alignment token**, projected into the frozen [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) text space, for zero-shot text-to-image retrieval.

The two streams receive different supervision. Pixel reconstruction (MAE) and **Latent Masked Text Prediction (MTP)**
act on the patch tokens. The image-text alignment loss (ITC) acts only on the dedicated alignment token, so it does
not compress the dense spectral features. The patch embedding is parameterised by the physical band wavelengths:
grouped band convolutions, an RBF kernel that mixes bands by wavelength proximity, and Fourier-feature FiLM
modulation.

<p align="center"><img src="assets/architecture.png" width="900" alt="SPEXT pre-training: the visual branch encodes masked multi-spectral imagery and reconstructs pixels, a vision-language decoder reconstructs masked sentence embeddings from the patch tokens, and the alignment token is matched to the caption embedding"></p>

This repository contains the model, the pre-trained weights, the pre-training and data-preparation code, the prompt
templates, and the code for the PANGAEA, zero-shot retrieval, VLM-grounding (RSVQAxBEN) and spectral-fidelity
evaluations.

## Contents

- [Installation](#installation)
- [Pre-trained weights](#pre-trained-weights)
- [Quickstart](#quickstart)
- [Repository structure](#repository-structure)
- [Pre-training](#pre-training)
- [Evaluation](#evaluation)
- [Implementation details](#implementation-details)
- [License](#license) · [Citation](#citation) · [Acknowledgements](#acknowledgements)

## Installation

```bash
git clone <this repository> spext && cd spext
conda create -n spext python=3.11 -y && conda activate spext
pip install -e ".[all]"        # or: pip install -e ".[hub]"  (model and weights only)
```

Developed with Python 3.11, PyTorch 2.12 and CUDA 12.6. The model itself only needs `torch`, `torchvision`,
`numpy` and `safetensors`.

## Pre-trained weights

The weights are on the Hugging Face Hub at [`Sannaraek/SPEXT`](https://huggingface.co/Sannaraek/SPEXT).
`load_spext("spext_vitb8_s2")` downloads and caches them. To keep local copies in `weights/` instead:

```bash
huggingface-cli download Sannaraek/SPEXT --local-dir weights
cd weights && sha256sum -c --ignore-missing SHA256SUMS
```

| File | Size | Contents | Use |
|---|---|---|---|
| `spext_vitb8_s2.safetensors` | 353 MB | Encoder (87.5 M params) + alignment projection | Feature extraction, fine-tuning, retrieval, PANGAEA |
| `spext_vitb8_s2_pretrain.safetensors` | 565 MB | Encoder + MAE pixel decoder + MTP decoder | Spectral-fidelity evaluation, continued pre-training |

Both files come from the final Stage II checkpoint (epoch 50). The PANGAEA results below were produced with these
encoder weights.

## Quickstart

```python
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from spext import S2_MEAN, S2_STD, TEXT_ENCODER, load_spext

model = load_spext("weights/spext_vitb8_s2.safetensors", device="cuda")

# x: Sentinel-2 L2A digital numbers incl. the +1000 offset, bands [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12], 128 x 128 px
x = 1000 + torch.rand(1, 10, 128, 128) * 4000
x = (x - torch.tensor(S2_MEAN).view(1, -1, 1, 1)) / torch.tensor(S2_STD).view(1, -1, 1, 1)
x = x.cuda()

with torch.no_grad():
    out = model(x)
out["patch_tokens"]          # (1, 256, 768)  dense features
model.patch_feature_map(x)   # (1, 768, 16, 16)
out["alignment_embedding"]   # (1, 1024)      in the Qwen3-Embedding space

text_model = SentenceTransformer(TEXT_ENCODER, device="cuda")
text = F.normalize(text_model.encode(["A satellite image showing a dense forest."], convert_to_tensor=True), dim=-1)
similarity = model.encode_image(x) @ text.T
```

`examples/quickstart.py` runs the same steps on a GeoTIFF (`--image tile.tif`).

**Input format.** The model expects 10 Sentinel-2 bands in the order `B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12`
(B1, B9 and B10 are not used), at 128 x 128 px (patch size 8, 16 x 16 tokens). Inputs are L2A digital numbers
z-scored with `spext.S2_MEAN` / `spext.S2_STD`, the statistics of the pre-training data.

> **L2A offset.** The pre-training data (SSL4EO-S12 v1.1 Zarr release) stores L2A values *with* the +1000
> `BOA_ADD_OFFSET` of Sentinel-2 processing baseline >= 04.00, i.e. `DN = 10000 * reflectance + 1000`. If your data
> has the offset removed (`DN = 10000 * reflectance`, e.g. the SSL4EO-S12 v1.1 tar release), add
> `spext.S2_L2A_OFFSET` (1000) before normalising. PANGAEA normalises each dataset with its own statistics, so the
> benchmark is unaffected.

## Repository structure

```
spext/                    Python package
  model.py                SpectralPatchEmbed, SPEXTEncoder, SPEXTMaskedAutoencoder, LatentMTPDecoder, SPEXTPretrainModel
  data.py                 LMDB datasets and pre-training augmentation
  pretrained.py           load_spext(), weight export
  constants.py            band order, wavelengths, normalisation statistics
  training.py             LR schedule, checkpointing, distributed setup
pretrain/
  stage1_mae.py           Stage I: MAE on fMoW-Sentinel
  stage2_multimodal.py    Stage II: MAE + MTP + ITC on SSL4EO-S12 (and all ablations)
data_prep/                fMoW / SSL4EO-S12 conversion to LMDB, sentence embeddings, shard index
evaluation/
  pangaea/                SPEXT encoders, configs and patch for the PANGAEA benchmark
  retrieval/              zero-shot text-to-image retrieval (EuroSAT-MS, METER-ML, BigEarthNet)
  rsvqa/                  VLM grounding: a frozen Qwen3-VL answers RSVQAxBEN questions from visual tokens
  spectral_fidelity/      reconstruction fidelity (SAM, per-band RMSE, NDVI/NDWI/NDBI R^2)
templates/retrieval/      narrative and bare-name prompts for each retrieval dataset
scripts/                  data preparation / pre-training launchers, weight export
examples/quickstart.py
```

## Pre-training

SPEXT is trained from scratch in two stages on about 1.7 M Sentinel-2 tiles (4 x GH200 GPUs, global batch 2048).

| | Stage I: spectral warm-up | Stage II: multi-modal grounding |
|---|---|---|
| Data | fMoW-Sentinel, ~712k tiles | SSL4EO-S12 v1.1 S2L2A, ~1M tiles (4 seasons) + captions |
| Objective | MAE | 0.4 MAE + 0.3 MTP + 0.3 ITC |
| Epochs | 100 (10 warm-up) | 50 (5 warm-up, decoders only at first) |
| Crop / mask ratio | 96 px / 0.75 | 128 px / 0.9 visual, 0.5 sentences |

### 1. Data

**Stage I.** Download [fMoW-Sentinel](https://purl.stanford.edu/vg497cb6002) (13-band GeoTIFFs with `train.csv`).

**Stage II** needs three inputs per (location, season):

1. **Bands:** SSL4EO-S12 v1.1 S2L2A from the Zarr release
   [`embed2scale/SSL4EO-S12-v1.1-Zarr`](https://huggingface.co/datasets/embed2scale/SSL4EO-S12-v1.1-Zarr)
   (`train/S2L2A/ssl4eos12_train_seasonal_data_*.zarr.zip`, 64 locations x 4 seasons per archive, values include the
   +1000 L2A offset). This is the release SPEXT was trained on. The converter also reads the archives of
   [`embed2scale/SSL4EO-S12-v1.1`](https://huggingface.co/datasets/embed2scale/SSL4EO-S12-v1.1) (one location per
   archive, packed in `.tar` shards), but those values have the offset removed and no longer match `S2_MEAN`.
2. **Captions:** `ssl4eos12_train_seasonal_data_*.csv` from
   [`ibm-esa-geospatial/Llama3-SSL4EO-S12-v1.1-captions`](https://huggingface.co/datasets/ibm-esa-geospatial/Llama3-SSL4EO-S12-v1.1-captions).
3. **Geographic anchor sentences:** `ssl4eos12_train_metadata_*.csv` with columns `sample_id` (`"<id>_<season>"`)
   and `prompt_address`, e.g. *"Patch of land during dry season near Chiclayo, Lambayeque, Peru."* They are built by
   reverse-geocoding each tile centroid against [Natural Earth](https://www.naturalearthdata.com/) layers. The
   template is *"Patch of [type] during [season] near [location]"*, with the season taken from the acquisition date
   and latitude.

   These CSVs are published with the weights as `ssl4eos12_anchor_metadata.tar.gz`
   (40 MB compressed, 346 MB unpacked) on the [Hugging Face repository](https://huggingface.co/Sannaraek/SPEXT): 3,812 files under
   `train/` and 34 under `val/`.

   ```bash
   sha256sum -c - <<< "128d60c534a66cb2e51aee70f8324e95ddb940522ec69ceaa201b73004734c74  ssl4eos12_anchor_metadata.tar.gz"
   mkdir -p /data/ssl4eo/metadata && tar -xzf ssl4eos12_anchor_metadata.tar.gz -C /data/ssl4eo/metadata
   # -> /data/ssl4eo/metadata/train/...  and  /data/ssl4eo/metadata/val/...
   ```

   Point `SSL4EO_METADATA` at the `train/` subdirectory. **Keep the two split apart:** the default
   `--meta_pattern` of `embed_ssl4eo_text.py` is `ssl4eos12_*_metadata_*.csv`, which matches train and
   val alike, and files are keyed by their trailing chunk number — so
   `ssl4eos12_train_metadata_000001.csv` and `ssl4eos12_val_metadata_000001.csv` collide, and one would
   silently displace the other.

All sentences are embedded once with the frozen Qwen3-Embedding-0.6B. Each training record stores the 12 raw bands,
one embedding per caption sentence, the anchor embedding and the embedding of "caption + anchor":

```bash
FMOW_ROOT=/data/fmow-sentinel SSL4EO_S2L2A=/data/ssl4eo/S2L2A \
SSL4EO_CAPTIONS=/data/ssl4eo/captions SSL4EO_METADATA=/data/ssl4eo/metadata/train \
bash scripts/prepare_data.sh
```

### 2. Training

```bash
NPROC=4 bash scripts/pretrain.sh
```

The script runs `pretrain/stage1_mae.py` and then `pretrain/stage2_multimodal.py`. Both are `torchrun` scripts whose
defaults are the settings behind the released weights. Checkpoints are resumable: re-running the same command
continues from `latest.pth`, and `--stop_epoch` splits a run across jobs. Stage II ends by writing
`spext_vitb8_s2.safetensors` and `spext_vitb8_s2_pretrain.safetensors`. `scripts/export_weights.py` does the same for
any Stage II `latest.pth`.

### 3. Ablations

The paper's ablations are flags of `pretrain/stage2_multimodal.py`:

| Experiment | Flags |
|---|---|
| Architecture: no RBF mixing / no wavelength modulation | `--no_rbf` / `--no_spectral_modulation` |
| RBF bandwidth | `--rbf_sigma 40` (or `80`, `120`) |
| Objectives: MAE / MAE+MTP / MAE+ITC | `--alpha_mae 1 --beta_mtp 0 --gamma_itc 0` / `--alpha_mae 0.5 --beta_mtp 0.5 --gamma_itc 0` / `--alpha_mae 0.5 --beta_mtp 0 --gamma_itc 0.5` |
| ITC on the dense stream (coupled) instead of the alignment token | `--itc_on pooled_patches` |
| Loss weighting (alpha/beta/gamma) and masking ratio | `--alpha_mae --beta_mtp --gamma_itc`, `--mask_ratio` |
| Caption noise | `--caption_noise swap --noise_ratio 0.5` (or `dropout`) |
| Text supervision / MTP spatial access / RGB-only input / no Stage I | `--text_mode caption_only`, `--mtp_global`, `--rgb_only`, omit `--stage1_weights` |

In the paper, all ablation and sensitivity runs continue pre-training from the Stage I weights for 20 epochs
(`--epochs 20 --warmup_epochs 2`).

## Evaluation

### PANGAEA benchmark

SPEXT plugs into [PANGAEA](https://github.com/VMarsocci/pangaea-bench) through a small plugin. `install.sh` clones
PANGAEA at the commit used for the paper, applies `pangaea.patch`, and adds the SPEXT encoders and configs. The patch
changes SpaceNet7 to two classes with a temporal axis, fixes the sliding-window index for non-square grids, and adds
an optional per-sample prediction dump.

```bash
bash evaluation/pangaea/install.sh pangaea-bench
cd pangaea-bench && pip install -e . && pip install -e ..     # in your PANGAEA environment
DATA_ROOT=/data/pangaea bash ../evaluation/pangaea/run_benchmark.sh                     # full training data
DATA_ROOT=/data/pangaea LABEL_FRACTION=0.1 bash ../evaluation/pangaea/run_benchmark.sh  # 10% split
```

`run_benchmark.sh` fine-tunes UperNet decoders on the eight tasks with the standard PANGAEA recipe (seed 234).
`encoder=spext_landsat` evaluates cross-sensor transfer on HLS Burn Scars: the kernel is recomputed for the six
Landsat wavelengths and only the single-band NIR convolution is re-initialised.

Test mIoU reported in the paper (full training data):

| HLS Burns | MADOS | PASTIS | Sen1Floods11 | xView2 | CropTypeMapping | SpaceNet7 | AI4SmallFarms | **Average** |
|---|---|---|---|---|---|---|---|---|
| 81.57 | 69.35 | 41.28 | 90.04 | 47.88 | 57.53 | 59.05 | 34.18 | **60.11** |

### Zero-shot retrieval

```bash
python evaluation/retrieval/zero_shot_retrieval.py --dataset eurosat     --data_root /data/EuroSAT_MS   --checkpoint weights/spext_vitb8_s2.safetensors
python evaluation/retrieval/zero_shot_retrieval.py --dataset meterml     --data_root /data/METERML_MS   --checkpoint weights/spext_vitb8_s2.safetensors
python evaluation/retrieval/zero_shot_retrieval.py --dataset bigearthnet --data_root /data/BigEarthNet --checkpoint weights/spext_vitb8_s2.safetensors
```

Each class query is built from its narrative description in `templates/retrieval/<dataset>.json`. The description
is inserted into two templates and prefixed with a Qwen3-Embedding instruction; the two embeddings are averaged.
Add `--prompts bare` to query with plain class names instead. Images are ranked by
`log(softmax_classes(5 cos) * softmax_images(5 cos))`. The script reports mAP@100, full-ranking mAP and, for
single-label datasets, top-1/top-5 accuracy. BigEarthNet is loaded through `torchgeo`. METER-ML's 14 annotated types
are merged into its 7 classes.

Zero-shot retrieval, mAP@100:

| Model | EuroSAT | BigEarthNet | METER-ML | Average |
|---|---|---|---|---|
| RemoteCLIP | 34.34 | 26.62 | 20.08 | 27.01 |
| Llama3-RGB-CLIP | 52.72 | 28.84 | 25.60 | 35.72 |
| OpenCLIP L/14 | 56.92 | 28.57 | 28.99 | 38.16 |
| Llama3-MS-CLIP | 63.03 | 35.62 | 29.72 | 42.79 |
| **SPEXT** | **68.74** | **46.44** | **29.95** | **48.38** |

### VLM grounding (RSVQAxBEN)

A frozen Qwen3-VL-8B-Instruct answers [RSVQAxBEN](https://zenodo.org/records/5084904) questions from SPEXT patch
tokens through a small adapter. The same adapter and recipe are given to Llama3-MS-CLIP tokens and to Qwen3-VL's own
RGB tokens. Setup, commands and the full results table are in [`evaluation/rsvqa/README.md`](evaluation/rsvqa/README.md).

| Visual tokens | Language model | Overall accuracy |
|---|---|---|
| SPEXT | frozen | **81.09** |
| Llama3-MS-CLIP | frozen | 77.03 |
| RGB (Qwen3-VL vision tower) | frozen | 75.81 |

### Spectral fidelity

```bash
python evaluation/spectral_fidelity/evaluate_spectral_fidelity.py \
    --checkpoint weights/spext_vitb8_s2_pretrain.safetensors \
    --data_path /data/ssl4eo/val/shards --output_dir results/spectral_fidelity
```

This masks 75% of the patches of each SSL4EO-S12 validation tile and reconstructs them with the pre-trained pixel
decoder. It then reports the spectral angle (SAM), per-band RMSE in units of the band standard deviation, and R^2 of
NDVI, NDWI and NDBI. The validation split is prepared like the training bands (`data_prep/ssl4eo_bands_to_lmdb.py`).

## Implementation details

These describe the code as released, i.e. the configuration that produced the weights.

* **ITC** is `1 - cos(proj(alignment token), e_text)`, with only the positive pairs and no in-batch negatives.
  `e_text` is the un-normalised Qwen3-Embedding of "caption + anchor sentence".
* **MTP** reconstructs 50% of the sentence slots `[caption sentences..., anchor]`. A 4-block decoder cross-attends to
  the visible patch tokens, and the loss on masked slots is `(1 - cos) + 0.25 * MSE`. Every sample keeps at least one
  masked and one visible slot. Caption-sentence and anchor targets are L2-normalised embeddings.
* **Stage II schedule.** The LR warms up linearly for `--warmup_epochs` (5), then follows cosine decay to zero. The
  encoder (patch embedding, blocks, final norm, alignment token) is frozen while `epoch < warmup_epochs` (epochs 1-4)
  so that the decoders adapt to the Stage I features first. The Stage I positional embedding (12 x 12 grid) is
  bicubically resized to the 16 x 16 grid.
* **Stage I** (defaults of `stage1_mae.py`):
  * 96 px crops, 75% masking, 8-block pixel decoder, weight decay 0.01.
  * Spatially varying spectral-group dropout: per patch, Red-Edge/NIR and SWIR are dropped with p = 0.3 and Visible
    with p = 0.03; the reconstruction target is the full image.
  * `--legacy_token_order`, on by default, reproduces how the original Stage I decoder placed the visible tokens:
    `ids_restore` instead of their true positions. Pass `--no-legacy_token_order` for standard MAE.
* **Augmentation.** `RandomResizedCrop(scale=(0.2, 1.0), bicubic)` and horizontal flip, followed by per-band
  z-scoring. The four SSL4EO-S12 seasons are separate samples.
* **Numerical check.** On identical inputs and seeds, the released model classes reproduce the losses of the
  original training code exactly, and the released encoder is bit-identical to the checkpoint used in the paper.

## License

The code is released under the [MIT License](LICENSE). The PANGAEA plugin (`evaluation/pangaea/`) is meant to run
inside PANGAEA, which is licensed under GPL-3.0. The datasets and the Qwen3-Embedding model have their own licenses.

## Citation

```bibtex
@inproceedings{ek2026spext,
  title     = {{SPEXT}: A Decoupled Multi-Spectral Foundation Model for Earth Observation and Vision-Language Grounding},
  author    = {Ek, Sannara and Tang, Chong and Koch, Dirk and Weddell, Alex and Chauhan, Jagmohan and Mullins, Robert},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgements

This work builds on [SSL4EO-S12 v1.1](https://huggingface.co/datasets/embed2scale/SSL4EO-S12-v1.1),
the [Llama3-SSL4EO-S12 captions](https://huggingface.co/datasets/ibm-esa-geospatial/Llama3-SSL4EO-S12-v1.1-captions),
[fMoW-Sentinel](https://purl.stanford.edu/vg497cb6002),
[Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B),
[PANGAEA](https://github.com/VMarsocci/pangaea-bench),
[RSVQAxBEN](https://zenodo.org/records/5084904), [reBEN](https://bigearth.net/),
[Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct),
[Llama3-MS-CLIP](https://huggingface.co/ibm-esa-geospatial/Llama3-MS-CLIP-base), and the fixed sine-cosine
positional embeddings of [MAE](https://github.com/facebookresearch/mae).

This work was supported by the Engineering and Physical Sciences Research Council (EPSRC), under the project Perfect
Recollection for Clearer Insight (grant number EP/Y036077/1). The authors acknowledge the use of resources provided
by the Isambard-AI National AI Research Resource (AIRR).
