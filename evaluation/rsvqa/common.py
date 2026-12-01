"""Shared paths and definitions for the RSVQAxBEN VLM-grounding benchmark.

RSVQAxBEN (Lobry et al. 2021, Zenodo record 5084904, CC-BY-4.0) pairs each BigEarthNet patch with 25 questions built
from its CORINE land-cover labels, with a geographic train/val/test split. Its images are BigEarthNet v1. We read the
same patches' 10 Sentinel-2 bands from reBEN (BigEarthNet v2), matched through the ``s2v1_name`` column of reBEN's
metadata.parquet.

Paths are read from environment variables:

    RSVQA_QA_DIR        RSVQAxBEN json files (images, questions, answers) for the test split
    RSVQA_TRAIN_QA_DIR  the same for the train split (defaults to RSVQA_QA_DIR)
    BEN_ROOT            reBEN BigEarthNet-S2 folder (tile/patch/patch_Bxx.tif)
    BEN_META            reBEN metadata.parquet
    RSVQA_OUT           working folder for the index, band and token caches and the runs (default ./rsvqa_work)
    SPEXT_CKPT          SPEXT weights (default weights/spext_vitb8_s2.safetensors)
    MSCLIP_WEIGHTS      Llama3_MS_CLIP_weights.pt from huggingface.co/ibm-esa-geospatial/Llama3-MS-CLIP-base
"""
import os
import re
from pathlib import Path


def _path(var, default=None):
    v = os.environ.get(var, default)
    return Path(v) if v is not None else None


QA_DIR = _path("RSVQA_QA_DIR")
TRAIN_QA_DIR = _path("RSVQA_TRAIN_QA_DIR", os.environ.get("RSVQA_QA_DIR"))
BEN_ROOT = _path("BEN_ROOT")
BEN_META = _path("BEN_META")
OUT = _path("RSVQA_OUT", "rsvqa_work")

BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]   # SPEXT order
TILE_RE = re.compile(r"^(S2[AB]_MSIL2A_\d{8}T\d{6}_N\d+_R\d+_T\w+?)_\d+_\d+$")
SIZE = 120

SPEXT_CKPT = os.environ.get("SPEXT_CKPT", "weights/spext_vitb8_s2.safetensors")
MSCLIP_WEIGHTS = os.environ.get("MSCLIP_WEIGHTS")
VLM = "Qwen/Qwen3-VL-8B-Instruct"
# Llama3-MS-CLIP's own input statistics (msclip/inference/utils.py, pretrained_data_stats["ms"]):
# SSL4EO-S12 L2A means with the +1000 offset removed, B02..B08, B8A, B11, B12.
MS_MEANS = [925.161, 1183.128, 1338.041, 1667.254, 2233.633, 2460.96, 2555.569, 2619.542, 2406.497, 1841.645]
MS_STDS = [1205.586, 1223.713, 1399.638, 1403.298, 1378.513, 1434.924, 1491.141, 1454.089, 1473.248, 1365.08]


def need(value, var):
    """Fail with a clear message when a required path is not set."""
    if value is None:
        raise SystemExit(f"set the environment variable {var} (see evaluation/rsvqa/README.md)")
    return value


def qa_files(split):
    qa, train_qa = need(QA_DIR, "RSVQA_QA_DIR"), need(TRAIN_QA_DIR, "RSVQA_TRAIN_QA_DIR")
    qdir = train_qa if split == "train" else qa
    return (qdir / f"RSVQAxBEN_split_{split}_images.json",
            qdir / f"RSVQAxBEN_split_{split}_questions.json",
            qdir / f"RSVQAxBEN_split_{split}_answers.json")


# ── Pre-registered class groups (fixed before any model was trained or scored) ──────────────
# Presence questions are grouped by the CORINE classes they mention. Artificial surfaces are
# recognisable from visible-light texture. Agriculture, forest/semi-natural and water/wetland
# classes are where red-edge and SWIR carry the signal. A question mentioning classes from several
# groups is "mixed", LC questions are "lc".
GROUP_KEYWORDS = {
    "artificial": ["artificial", "urban", "industrial", "commercial", "transport", "road",
                   "rail", "port area", "airport", "mineral extraction", "dump", "construction",
                   "sport", "leisure"],
    "agriculture": ["agricultur", "arable", "irrigated", "rice", "permanent crop", "vineyard",
                    "fruit tree", "olive", "pasture", "annual crop", "cultivation", "agro-forestry"],
    "forest_seminatural": ["forest", "grassland", "heath", "moor", "sclerophyllous", "woodland",
                           "shrub", "scrub", "herbaceous", "beach", "dune", "sand", "bare rock",
                           "sparsely vegetated", "burnt", "glacier", "snow", "open spaces",
                           "semi natural", "semi-natural"],
    "water_wetland": ["water", "wetland", "marsh", "peat", "saline", "intertidal", "lagoon",
                      "estuar", "sea and ocean", "ocean"],
}
SPECTRAL_GROUPS = ("agriculture", "forest_seminatural", "water_wetland")


def question_group(question, qtype):
    if qtype != "presence":
        return "lc"
    t = question.lower()
    # these phrases contain another group's keyword without referring to that group
    t = t.replace("non-agricultural", "").replace("agro-forestry", "agro-fxrestry")
    hits = {g for g, kws in GROUP_KEYWORDS.items() if any(k in t for k in kws)}
    if "agro-fxrestry" in t:
        hits.add("agriculture")
    if len(hits) == 1:
        return hits.pop()
    return "mixed" if hits else "other"


# ── CORINE nomenclature used to split LC answers into classes (for the secondary F1 metric) ──
CLC_NAMES = [
    # level 3 (BigEarthNet v1, 43 classes)
    "continuous urban fabric", "discontinuous urban fabric", "industrial or commercial units",
    "road and rail networks and associated land", "port areas", "airports",
    "mineral extraction sites", "dump sites", "construction sites", "green urban areas",
    "sport and leisure facilities", "non-irrigated arable land", "permanently irrigated land",
    "rice fields", "vineyards", "fruit trees and berry plantations", "olive groves", "pastures",
    "annual crops associated with permanent crops", "complex cultivation patterns",
    "land principally occupied by agriculture with significant areas of natural vegetation",
    "agro-forestry areas", "broad-leaved forest", "coniferous forest", "mixed forest",
    "natural grassland", "moors and heathland", "sclerophyllous vegetation",
    "transitional woodland/shrub", "beaches dunes sands", "bare rock", "sparsely vegetated areas",
    "burnt areas", "inland marshes", "peatbogs", "salt marshes", "salines", "intertidal flats",
    "water courses", "water bodies", "coastal lagoons", "estuaries", "sea and ocean",
    # level 2
    "urban fabric", "industrial commercial and transport units", "mine dump and construction sites",
    "artificial non-agricultural vegetated areas", "arable land", "permanent crops",
    "heterogeneous agricultural areas", "forests", "scrub and/or herbaceous vegetation associations",
    "open spaces with little or no vegetation", "inland wetlands", "coastal wetlands",
    "maritime wetlands", "inland waters", "marine waters",
    # level 1
    "artificial surfaces", "artificial areas", "agricultural areas", "forest and semi natural areas",
    "wetlands",
]
_CLC_SORTED = sorted({re.sub(r"\s+", " ", n) for n in CLC_NAMES}, key=len, reverse=True)


def normalise_answer(s):
    return re.sub(r"\s+", " ", s.strip().lower().rstrip(".").strip())


def lc_classes(s):
    """Greedy longest-match of CORINE names inside an LC answer (commas removed first)."""
    t = " " + normalise_answer(s).replace(",", " ") + " "
    t = re.sub(r"\s+", " ", t)
    found = set()
    for name in _CLC_SORTED:
        key = " " + name + " "
        while key in t:
            found.add(name)
            t = t.replace(key, " | ", 1)
    return found
