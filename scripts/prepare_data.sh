#!/usr/bin/env bash
# Builds the pre-training data. Set the input locations, then run:
#   bash scripts/prepare_data.sh
#
#   FMOW_ROOT        fMoW-Sentinel root (GeoTIFFs) with train.csv
#   SSL4EO_S2L2A     SSL4EO-S12-v1.1-Zarr train/S2L2A directory (ssl4eos12_train_seasonal_data_*.zarr.zip)
#   SSL4EO_CAPTIONS  directory of ssl4eos12_train_seasonal_data_*.csv (Llama3-SSL4EO-S12-v1.1-captions)
#   SSL4EO_METADATA  directory of ssl4eos12_train_metadata_*.csv (geographic anchor sentences)
#   OUT              output root (default: data)
set -euo pipefail
OUT="${OUT:-data}"

# Stage I: fMoW-Sentinel
python data_prep/fmow_to_lmdb.py --root "$FMOW_ROOT" --csv "$FMOW_ROOT/train.csv" --out_dir "$OUT/fmow/lmdb_train"
python data_prep/build_shard_index.py --data_path "$OUT/fmow/lmdb_train"

# Stage II: SSL4EO-S12 bands + frozen Qwen3-Embedding sentence embeddings
python data_prep/ssl4eo_bands_to_lmdb.py --in_dir "$SSL4EO_S2L2A" --out_dir "$OUT/ssl4eo/bands"
python data_prep/embed_ssl4eo_text.py --caps_dir "$SSL4EO_CAPTIONS" --meta_dir "$SSL4EO_METADATA" --out_dir "$OUT/ssl4eo/text"
python data_prep/build_training_shards.py --bands_dir "$OUT/ssl4eo/bands" --text_dir "$OUT/ssl4eo/text" --out_dir "$OUT/ssl4eo/shards"
