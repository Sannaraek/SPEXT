#!/usr/bin/env bash
# Fine-tunes SPEXT on the eight PANGAEA tasks of the paper (UperNet decoders).
# Run from the PANGAEA root (see install.sh):
#   DATA_ROOT=/data/pangaea bash /path/to/SPEXT/evaluation/pangaea/run_benchmark.sh
# Optional: ENCODER=spext_s2 (default) | spext_landsat, LABEL_FRACTION=0.1 for the 10% split,
# SEED=234 (PANGAEA default), WORK_DIR=results/pangaea, NPROC=1.
set -euo pipefail

: "${DATA_ROOT:?set DATA_ROOT to the directory holding the PANGAEA datasets}"
ENCODER="${ENCODER:-spext_s2}"
LABEL_FRACTION="${LABEL_FRACTION:-1}"
SEED="${SEED:-234}"
WORK_DIR="${WORK_DIR:-results/pangaea}"
NPROC="${NPROC:-1}"

# dataset | decoder | preprocessing | task | data sub-directory
TASKS=(
    "hlsburnscars|seg_upernet|seg_default|segmentation|hlsburnscars"
    "mados|seg_upernet|seg_focus_crop|segmentation|mados"
    "pastis|seg_upernet_mt_ltae|seg_resize|segmentation|PASTIS-HD"
    "sen1floods11|seg_upernet|seg_default|segmentation|sen1floods11_v1.1"
    "xview2|seg_siamupernet_conc|seg_default|change_detection|xView2"
    "croptypemapping|seg_upernet_mt_ltae|seg_resize|segmentation|croptypemapping"
    "spacenet7|seg_upernet|seg_default|segmentation|spacenet7"
    "ai4smallfarms|seg_upernet|seg_default|segmentation|ai4smallfarms"
)

for entry in "${TASKS[@]}"; do
    IFS='|' read -r dataset decoder preproc task subdir <<< "$entry"
    echo "=== $ENCODER on $dataset (labels: $LABEL_FRACTION, seed: $SEED)"
    torchrun --nnodes=1 --nproc_per_node="$NPROC" pangaea/run.py \
        --config-name=train \
        dataset="$dataset" \
        encoder="$ENCODER" \
        decoder="$decoder" \
        preprocessing="$preproc" \
        criterion=cross_entropy \
        task="$task" \
        seed="$SEED" \
        limited_label_train="$LABEL_FRACTION" \
        work_dir="$WORK_DIR" \
        dataset.root_path="$DATA_ROOT/$subdir"
done
