"""Zero-shot text-to-image retrieval with the SPEXT alignment token.

Each class is a text query: its prompts (``templates/retrieval/<dataset>.json``) are embedded
with the frozen Qwen3-Embedding-0.6B encoder, L2-normalised, averaged and re-normalised.
Images are embedded with the alignment head of SPEXT (``SPEXTEncoder.encode_image``).
Scores are ``log(softmax_classes(5 * cos) * softmax_images(5 * cos))``; per class this ranks
images by p(class | image), since the second factor is constant for a given class.

Reported metrics: ``mAP@100`` (for each class, AP over the top-100 retrieved images, normalised
by the relevant images among them), ``mAP`` (AP over the full ranking) and, for single-label
datasets, top-1/top-5 accuracy. The paper reports mAP@100 for EuroSAT and METER-ML and the
full-ranking mAP for BigEarthNet.

Datasets (--data_root):
  eurosat      EuroSAT-MS: <root>/<ClassName>/*.tif, 13-band GeoTIFFs (all 27,000 images)
  meterml      METER-ML:   <root>/test_images/<id>/sentinel-2-{10m,20m}.npy and <root>/test_dataset.geojson
  bigearthnet  BigEarthNet-S2 v1 test split via torchgeo (``torchgeo.datasets.BigEarthNet``)

Usage:
    python evaluation/retrieval/zero_shot_retrieval.py --dataset meterml --data_root /data/METERML_MS \
        --checkpoint weights/spext_vitb8_s2.safetensors [--prompts bare]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from spext.constants import S2_L2A_OFFSET, S2_MEAN, S2_STD, TEXT_ENCODER  # noqa: E402
from spext.pretrained import load_spext  # noqa: E402

LOGIT_SCALE = 5.0
# METER-ML statistics, in the wavelength order the loader emits:
# [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12].
#
# These were previously a 4-element rotation of the truth at indices 3-6, because they had been
# computed on the raw concatenation order [B2, B3, B4, B8, B5, B6, B7, B8A, B11, B12] while
# ``METERML.__getitem__`` already reorders to wavelength. B5 was therefore normalised with B8's
# statistics, B6 with B5's, B7 with B6's and B8 with B7's. That costs SPEXT more than it would an
# ordinary 10-channel encoder, because the patch embedding is parameterised by physical band
# wavelength, so a misaligned band lands in the wrong spectral slot.
#
# Measured directly on the reordered METER-ML test split (1,018 images, bicubically resized to
# 128 px). Correcting this improved every prompt/scoring combination tested, by +0.26 to +13.84
# mAP@100. The previous vectors are recoverable by rotating indices 3-6.
METERML_MEAN = [1127.7, 1201.2, 1248.3, 1360.0, 2201.6, 2617.2, 2529.2, 2847.3, 2193.5, 1411.1]
METERML_STD = [743.3, 532.5, 482.9, 668.8, 753.4, 967.3, 969.2, 1076.1, 1018.3, 897.5]


# ─────────────────────────────────────────────────────────────────────────────
# Datasets: each returns (10-band float tensor in S2_BANDS order, target)
# ─────────────────────────────────────────────────────────────────────────────
# The 13-band EuroSAT GeoTIFFs store B8A LAST: B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B8A
# (torchgeo's ``EuroSAT.all_band_names``; confirmed on the files by per-band means -- stored index
# 9 is the near-zero cirrus band B10, index 12 the NIR-bright B8A). SPEXT's 10 bands in order:
EUROSAT_BAND_INDEX = [1, 2, 3, 4, 5, 6, 7, 12, 10, 11]   # B02..B08, B8A, B11, B12
# The earlier ``np.delete(arr, [0, 9, 10])`` assumed B8A at index 8 (fMoW-Sentinel order) and
# therefore fed B09 / B12 / B8A into the B8A / B11 / B12 slots. Every EuroSAT number measured
# before this fix (including the paper's) used that scrambled selection.


class EuroSATMS(Dataset):
    """EuroSAT multi-spectral; selects SPEXT's 10 bands from the 13 stored ones."""

    def __init__(self, root, class_names, transform):
        import tifffile

        self.read = tifffile.imread
        self.transform = transform
        self.samples = []
        for label, name in enumerate(class_names):
            files = sorted((Path(root) / name).glob("*.tif"))
            if not files:
                raise FileNotFoundError(f"No images in {Path(root) / name}")
            self.samples += [(f, label) for f in files]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        arr = self.read(path).astype(np.float32)[..., EUROSAT_BAND_INDEX]  # (H, W, 10)
        return self.transform(torch.from_numpy(arr).permute(2, 0, 1)), label


class METERML(Dataset):
    """METER-ML test split: 10 m (B2, B3, B4, B8) and 20 m (B5, B6, B7, B8A, B11, B12) bands,
    the latter bicubically upsampled to 10 m; the 14 annotated types are merged to 7 classes.

    Multi-label. 27 of the 1,018 test samples carry a compound type such as
    ``RefineriesAndTerminals-WWTreatment``, meaning both facilities are present in the tile.
    Collapsing those to a single class (as this loader previously did via ``label_merge``) makes a
    correct retrieval by the discarded class count as a false positive, so both components are
    marked relevant. ``label_merge`` still handles the non-compound aliases, e.g. the
    ``"Roundabout "`` type, and remains the fallback when a component is not a class name.
    """

    def __init__(self, root, class_names, label_merge, transform):
        self.root = Path(root) / "test_images"
        self.transform = transform
        self.n_classes = len(class_names)
        index = {c: i for i, c in enumerate(class_names)}
        with open(Path(root) / "test_dataset.geojson") as f:
            features = json.load(f)["features"]
        folder_type = {os.path.basename(ft["properties"]["Image_Folder"]): ft["properties"]["Type"] for ft in features}
        self.samples = []
        for folder in sorted(os.listdir(self.root)):
            if folder not in folder_type or not (self.root / folder / "sentinel-2-10m.npy").exists():
                continue
            raw = folder_type[folder]
            parts = [p for p in raw.split("-") if p in index]
            if not parts:
                parts = [label_merge[raw]]
            self.samples.append((folder, sorted({index[p] for p in parts})))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        folder, labels = self.samples[idx]
        t10 = torch.from_numpy(np.load(self.root / folder / "sentinel-2-10m.npy").astype(np.float32)).permute(2, 0, 1)
        t20 = torch.from_numpy(np.load(self.root / folder / "sentinel-2-20m.npy").astype(np.float32)).permute(2, 0, 1)
        if t20.shape[-2:] != t10.shape[-2:]:
            t20 = F.interpolate(t20[None], size=t10.shape[-2:], mode="bicubic", align_corners=False)[0]
        bands = torch.stack([t10[0], t10[1], t10[2], t20[0], t20[1], t20[2], t10[3], t20[3], t20[4], t20[5]])
        target = torch.zeros(self.n_classes)
        target[labels] = 1.0
        return self.transform(bands), target


class BigEarthNetS2(Dataset):
    """BigEarthNet-S2 v1 test split (19 classes) from torchgeo; drops B01 and B09."""

    BANDS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]

    def __init__(self, root, transform):
        from torchgeo.datasets import BigEarthNet

        self.ds = BigEarthNet(root=root, split="test", bands="s2", num_classes=19)
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds[idx]
        return self.transform(sample["image"][self.BANDS].float()), sample["label"].float()


def build_dataset(name, root, spec, add_l2a_offset=False):
    """Builds the evaluation dataset.

    ``add_l2a_offset`` prepends ``+S2_L2A_OFFSET`` (1000) to the EuroSAT and BigEarthNet
    pipelines. SPEXT was pre-trained on SSL4EO-S12 L2A digital numbers that *include* the
    +1000 BOA_ADD_OFFSET, and ``S2_MEAN`` / ``S2_STD`` are the statistics of those values.
    EuroSAT (L1C) and BigEarthNet-S2 v1 (L2A, pre-baseline-04.00) carry no such offset, so
    normalising them with ``S2_MEAN`` directly shifts the input by roughly -0.8 sigma relative
    to pre-training. Passing --add_l2a_offset removes that mismatch. METER-ML is unaffected: it
    is normalised with its own statistics.
    """
    bicubic = transforms.InterpolationMode.BICUBIC
    classes = list(spec["narrative"])
    offset = [transforms.Lambda(lambda x: x + S2_L2A_OFFSET)] if add_l2a_offset else []
    if name == "eurosat":
        tf = transforms.Compose([transforms.Resize((128, 128), interpolation=bicubic),
                                 *offset, transforms.Normalize(S2_MEAN, S2_STD)])
        return EuroSATMS(root, classes, tf), classes, False
    if name == "meterml":
        tf = transforms.Compose([transforms.Resize((128, 128), interpolation=bicubic),
                                 transforms.Normalize(METERML_MEAN, METERML_STD)])
        return METERML(root, classes, spec["label_merge"], tf), classes, True  # multi-label: see METERML
    if name == "bigearthnet":
        tf = transforms.Compose([transforms.Resize(128, antialias=True),
                                 *offset, transforms.Normalize(S2_MEAN, S2_STD)])
        return BigEarthNetS2(root, tf), classes, True
    raise ValueError(name)


# ─────────────────────────────────────────────────────────────────────────────
# Embedding and scoring
# ─────────────────────────────────────────────────────────────────────────────
def class_prompts(spec, classes, mode):
    if mode == "bare":
        return [[spec["bare_names"][c]] for c in classes]
    return [[spec["prefix"] + t.format(c=spec["narrative"][c]) for t in spec["templates"]] for c in classes]


@torch.no_grad()
def embed_classes(text_model, prompts):
    weights = []
    for texts in prompts:
        emb = text_model.encode(texts, convert_to_tensor=True, show_progress_bar=False).float()
        emb = F.normalize(emb, dim=-1).mean(dim=0)
        weights.append(emb / emb.norm())
    return torch.stack(weights)  # (C, 1024)


@torch.no_grad()
def embed_images(model, loader, device):
    feats, targets = [], []
    for imgs, target in tqdm(loader, desc="images", ncols=80):
        feats.append(model.encode_image(imgs.to(device)).cpu())
        targets.append(target)
    return torch.cat(feats), torch.cat(targets)


def dual_softmax_scores(img_feats, txt_feats, logit_scale=LOGIT_SCALE):
    logits = logit_scale * img_feats.float() @ txt_feats.float().t()  # (N, C)
    return torch.log(torch.softmax(logits, dim=1) * torch.softmax(logits, dim=0) + 1e-9)


def map_at_k(scores, relevant, k=100):
    """Mean over classes of AP within the top-k images retrieved for each class query."""
    aps = []
    for c in range(scores.shape[1]):
        top = torch.argsort(scores[:, c], descending=True)[:k]
        rel = relevant[top, c]
        if not rel.any():
            aps.append(0.0)
            continue
        hits = torch.cumsum(rel.double(), 0)
        ranks = torch.arange(1, len(rel) + 1, dtype=torch.float64)
        aps.append((hits / ranks)[rel].mean().item())
    return float(np.mean(aps))


def mean_average_precision(scores, relevant):
    """Mean over classes (with at least one positive) of AP over the full ranking."""
    from sklearn.metrics import average_precision_score

    y, s = relevant.numpy(), scores.numpy()
    return float(np.mean([average_precision_score(y[:, c], s[:, c]) for c in range(y.shape[1]) if y[:, c].any()]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["eurosat", "meterml", "bigearthnet"])
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--checkpoint", required=True, help="spext_vitb8_s2.safetensors (encoder with alignment head)")
    ap.add_argument("--prompts", default="narrative", choices=["narrative", "bare"],
                    help="Narrative templates (paper) or bare class names (prompt-sensitivity ablation)")
    ap.add_argument("--templates", default=None, help="Prompt file (default: templates/retrieval/<dataset>.json)")
    ap.add_argument("--text_model", default=TEXT_ENCODER)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--add_l2a_offset", action="store_true",
                    help="Add +1000 (S2_L2A_OFFSET) before normalising EuroSAT / BigEarthNet, "
                         "which carry no BOA_ADD_OFFSET while S2_MEAN/S2_STD assume one. "
                         "No effect on METER-ML (own statistics). See build_dataset().")
    ap.add_argument("--output", default=None, help="JSON file for the results")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    templates = args.templates or REPO_ROOT / "templates" / "retrieval" / f"{args.dataset}.json"
    with open(templates) as f:
        spec = json.load(f)
    dataset, classes, multilabel = build_dataset(args.dataset, args.data_root, spec, args.add_l2a_offset)
    print(f"[Retrieval] {args.dataset}: {len(dataset)} images, {len(classes)} classes, {args.prompts} prompts")

    from sentence_transformers import SentenceTransformer

    model = load_spext(args.checkpoint, device=args.device)
    text_model = SentenceTransformer(args.text_model, device=args.device)
    txt = embed_classes(text_model, class_prompts(spec, classes, args.prompts)).cpu()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    img, targets = embed_images(model, loader, args.device)

    scores = dual_softmax_scores(img, txt)
    if multilabel:
        relevant = targets.bool()
    else:
        relevant = F.one_hot(targets.long(), len(classes)).bool()
    results = {"mAP@100": map_at_k(scores, relevant), "mAP": mean_average_precision(scores, relevant)}
    if not multilabel:
        top5 = scores.topk(min(5, len(classes)), dim=1).indices
        results["top1_acc"] = (top5[:, 0] == targets).float().mean().item()
        results["top5_acc"] = (top5 == targets[:, None]).any(dim=1).float().mean().item()

    print(" | ".join(f"{k} {100 * v:.2f}" for k, v in results.items()))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump({"dataset": args.dataset, "prompts": args.prompts, "num_images": len(dataset),
                       "metrics": results, "config": {k: str(v) for k, v in vars(args).items()}}, f, indent=2)


if __name__ == "__main__":
    main()
