#!/usr/bin/env bash
# Installs PANGAEA at the commit used in the paper and adds the SPEXT encoders.
#   bash evaluation/pangaea/install.sh [target_dir]
set -euo pipefail

PANGAEA_COMMIT=ca19b837a16797cd809225225b671473c7c93768
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPEXT_ROOT="$(cd "$HERE/../.." && pwd)"
TARGET="${1:-pangaea-bench}"

git clone https://github.com/VMarsocci/pangaea-bench "$TARGET"
cd "$TARGET"
git checkout "$PANGAEA_COMMIT"
git apply "$HERE/pangaea.patch"
cp "$HERE/encoders/spext_encoder.py" pangaea/encoders/
cp "$HERE"/configs/encoder/*.yaml configs/encoder/

mkdir -p pretrained_models
if [ -f "$SPEXT_ROOT/weights/spext_vitb8_s2.safetensors" ]; then
    ln -sf "$SPEXT_ROOT/weights/spext_vitb8_s2.safetensors" pretrained_models/spext_vitb8_s2.safetensors
fi

echo "PANGAEA installed in $(pwd). Next, in your PANGAEA environment:"
echo "  pip install -e .  &&  pip install -e $SPEXT_ROOT"
