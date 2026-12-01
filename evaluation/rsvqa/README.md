# VLM grounding on RSVQAxBEN

A frozen Qwen3-VL-8B-Instruct answers RSVQAxBEN questions from visual tokens injected as a prefix. The comparison
changes only the source of the visual tokens: SPEXT, Llama3-MS-CLIP, or Qwen3-VL's own vision tower on an RGB
rendering. The protocol was fixed before any arm was trained (paper, appendix "RSVQAxBEN").

## Data

* **RSVQAxBEN** (Lobry et al. 2021, [Zenodo 5084904](https://zenodo.org/records/5084904), CC-BY-4.0). 25 questions
  per BigEarthNet patch, generated from its CORINE labels: presence (yes/no) and land-cover (LC) questions, with a
  geographic split. The full official train and test splits are used. No hyper-parameter is tuned, so the validation
  split is not used.
* **Images:** each patch's 10 Sentinel-2 bands (B02 to B12 without B01, B09, B10) read from
  [reBEN](https://bigearth.net/) (BigEarthNet v2) and matched to the RSVQAxBEN (v1) images through the `s2v1_name`
  column of reBEN's `metadata.parquet`. Patches that reBEN removed are dropped. Coverage is written by
  `build_index.py`.

## Arms

| Arm (`--arm`) | Visual tokens | Connector | Language model | In the paper |
|---|---|---|---|---|
| `spext_frozen` | SPEXT patch tokens, 256 x 768 | new 2-layer MLP adapter | frozen | SPEXT |
| `msclip_frozen` | Llama3-MS-CLIP ViT-B/16 patch tokens, 196 x 768 | new 2-layer MLP adapter | frozen | Llama3-MS-CLIP |
| `rgb_fresh_frozen` | Qwen3-VL vision tower on RGB, before its merger, 256 x 1152 | new 2-layer MLP adapter | frozen | RGB (adapter) |
| `rgb_fresh_lora` | the same | new 2-layer MLP adapter | LoRA | RGB (adapter) + LoRA |
| `rgb_native_lora` | Qwen3-VL vision tower after its pretrained merger, 64 x 4096 | Qwen3-VL's merger | LoRA | RGB (Qwen merger) + LoRA |
| `spext_lora` | SPEXT patch tokens | new 2-layer MLP adapter | LoRA | not reported |

Each encoder gets its native input: SPEXT the +1000 L2A offset and the SSL4EO-S12 statistics at 128 px,
Llama3-MS-CLIP its own offset-free statistics at 224 px, and the RGB arms B04/B03/B02, percentile-stretched, at
128 px through Qwen3-VL's processor (which upsamples to its minimum of 256 x 256 px). The adapter is
Linear, GELU, Linear, LayerNorm (`arms.Projection`). The merger arm is not capacity-matched, because its
vision-to-language mapping is pretrained.

## Training and scoring (the same for every arm)

* `[visual tokens][question + "\n"][answer + eos]` through `inputs_embeds`, loss on the answer tokens only.
* AdamW, learning rate 1e-3 for the adapter and 1e-4 for LoRA (rank 32, alpha 64, dropout 0.05, on the language
  model's q, v, o and gate projections), weight decay 0.01, 1,000-step linear warm-up, cosine decay to 10%,
  16 questions per GPU on 4 GPUs (global batch 64), one epoch over every training question, seed 0.
* **Presence:** whichever of "yes" and "no" has the higher next-token logit. Accuracy and balanced accuracy.
* **LC:** greedy generation, at most 96 tokens. Exact match of the normalised answer (primary) and CORINE class-set
  F1 (secondary).
* **OA** is the accuracy over all test questions. **AA** is the mean of presence accuracy and LC exact match.
* Presence questions are also grouped by the CORINE classes they mention (`common.GROUP_KEYWORDS`, fixed in
  advance).

## Run

```bash
export RSVQA_QA_DIR=/data/RSVQAxBEN            # RSVQAxBEN_split_{train,test}_{images,questions,answers}.json
export BEN_ROOT=/data/reBEN/BigEarthNet-S2      # reBEN tiles
export BEN_META=/data/reBEN/metadata.parquet
export RSVQA_OUT=/scratch/rsvqa                 # caches and runs (the token caches need several hundred GB)
export SPEXT_CKPT=weights/spext_vitb8_s2.safetensors
export MSCLIP_WEIGHTS=/path/to/Llama3_MS_CLIP_weights.pt   # huggingface.co/ibm-esa-geospatial/Llama3-MS-CLIP-base

cd evaluation/rsvqa
for s in train test; do python build_index.py --split $s; done          # 1. question index
for s in train test; do python cache_bands.py --split $s; done          # 2. bands (--task/--ntasks to split)
for e in spext msclip rgb; do for s in train test; do                    # 3. visual tokens
    python cache_tokens.py --encoder $e --split $s; done; done
torchrun --standalone --nproc_per_node 4 train_eval.py --arm spext_frozen   # 4. one arm
```

Each arm writes `metrics.json` and its per-question predictions to `$RSVQA_OUT/runs/<arm>/`. Step 3 needs the
`open_clip_torch` package for Llama3-MS-CLIP and `transformers` with Qwen3-VL support for the RGB arms.
`--max_train` and `--max_test` run a quick smoke test on a sample of questions.

## Results reported in the paper

Test split, 2.72M questions. OA: overall accuracy. Pres. bal.: balanced presence accuracy.

| Visual tokens | Language model | OA | AA | Pres. | Pres. bal. | LC exact | LC F1 |
|---|---|---|---|---|---|---|---|
| SPEXT | frozen | **81.09** | **62.46** | **91.47** | **90.97** | **33.45** | **68.25** |
| Llama3-MS-CLIP | frozen | 77.03 | 55.98 | 88.76 | 88.52 | 23.19 | 59.50 |
| RGB (adapter) | frozen | 75.81 | 54.54 | 87.67 | 87.39 | 21.41 | 54.59 |
| RGB (adapter) | LoRA | 75.35 | 53.98 | 87.26 | 86.65 | 20.70 | 54.09 |
| RGB (Qwen merger) | LoRA | 74.61 | 53.15 | 86.57 | 85.65 | 19.74 | 52.42 |

Each arm is a single training run (seed 0).
