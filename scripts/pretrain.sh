#!/usr/bin/env bash
# Two-stage SPEXT pre-training on one node (paper setting: 4 GPUs x 512 images per GPU).
#   NPROC=4 DATA=data RUNS=runs bash scripts/pretrain.sh
set -euo pipefail
NPROC="${NPROC:-4}"
DATA="${DATA:-data}"
RUNS="${RUNS:-runs}"

# Stage I: 100 epochs of MAE on fMoW-Sentinel (96 px crops).
torchrun --standalone --nproc_per_node="$NPROC" pretrain/stage1_mae.py \
    --data_path "$DATA/fmow/lmdb_train" --output_dir "$RUNS/stage1"

# Stage II: 50 epochs of MAE + MTP + ITC on SSL4EO-S12 (128 px crops).
torchrun --standalone --nproc_per_node="$NPROC" pretrain/stage2_multimodal.py \
    --data_path "$DATA/ssl4eo/shards" --stage1_weights "$RUNS/stage1/encoder.pth" --output_dir "$RUNS/stage2"
