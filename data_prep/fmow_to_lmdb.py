"""Converts fMoW-Sentinel GeoTIFFs into LMDB shards for Stage I.

Each image becomes one entry keyed by its path relative to --root (slashes replaced by
"__"), holding the 13 raw Sentinel-2 bands (B1-B12 incl. B8A and B10) as a blosc-compressed
array: msgpack {"shape": (13, H, W), "dtype": "uint16", "bands": <bytes>}. B1, B9 and B10
are dropped at load time.

Usage:
    python data_prep/fmow_to_lmdb.py --root /data/fmow-sentinel --csv /data/fmow-sentinel/train.csv \
        --out_dir /data/fmow-sentinel/lmdb_train
"""

import argparse
from pathlib import Path

import blosc
import lmdb
import msgpack
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="fMoW-Sentinel root directory")
    ap.add_argument("--csv", required=True, help="Split CSV with an 'image_path' column (e.g. train.csv)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--samples_per_shard", type=int, default=50000)
    args = ap.parse_args()

    root, out_dir = Path(args.root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    paths = [root / p if not Path(p).is_absolute() else Path(p) for p in df["image_path"]]

    for shard_id, start in enumerate(range(0, len(paths), args.samples_per_shard)):
        out_path = out_dir / f"fmow_{shard_id:03d}.lmdb"
        env = lmdb.open(str(out_path), map_size=1 << 40, subdir=False, lock=False)
        txn, written = env.begin(write=True), 0
        for path in tqdm(paths[start:start + args.samples_per_shard], desc=out_path.name, ncols=80):
            try:
                with rasterio.open(path) as src:
                    arr = np.ascontiguousarray(src.read().astype(np.uint16))
            except Exception as e:
                print(f"[ERROR] {path}: {e}")
                continue
            if arr.shape[0] != 13:
                print(f"[SKIP] {path}: expected 13 bands, got {arr.shape[0]}")
                continue
            key = str(path.relative_to(root)).replace("/", "__")
            payload = msgpack.packb(
                {"shape": arr.shape, "dtype": "uint16",
                 "bands": blosc.compress(memoryview(arr), typesize=2, cname="zstd", clevel=5)},
                use_bin_type=True,
            )
            txn.put(key.encode("ascii"), payload)
            written += 1
            if written % 1000 == 0:
                txn.commit()
                txn = env.begin(write=True)
        txn.commit()
        env.close()
        print(f"Wrote {out_path.name}: {written} images")


if __name__ == "__main__":
    main()
