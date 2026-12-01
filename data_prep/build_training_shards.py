"""Joins band shards and text-embedding shards into the Stage II training shards.

For every key present in both inputs, writes one record
    {"bands": int16 (12, H, W), "captions": (K, 1024), "address": (1024,), "combined_emb": (1024,)}
to single-file LMDB shards ``shard_XXXX.lmdb`` and a ``shard_index.pkl`` for O(1) lookup.

Usage:
    python data_prep/build_training_shards.py \
        --bands_dir /data/ssl4eo-s12/train/bands_lmdb \
        --text_dir  /data/ssl4eo-s12/train/text_lmdb \
        --out_dir   /data/ssl4eo-s12/train/shards
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import lmdb
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spext.data import decode_record  # noqa: E402


def open_env(path: Path):
    return lmdb.open(str(path), readonly=True, lock=False, readahead=False, subdir=os.path.isdir(path))


def index_keys(directory: Path) -> tuple[list[Path], dict[str, int]]:
    paths = sorted(directory.glob("*.lmdb"))
    if not paths:
        raise FileNotFoundError(f"No *.lmdb found in {directory}")
    key_to_env = {}
    for i, path in enumerate(paths):
        env = open_env(path)
        with env.begin() as txn:
            for key in txn.cursor().iternext(keys=True, values=False):
                key_to_env[key.decode("ascii")] = i
        env.close()
    return paths, key_to_env


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bands_dir", required=True, help="Output of ssl4eo_bands_to_lmdb.py")
    ap.add_argument("--text_dir", required=True, help="Output of embed_ssl4eo_text.py")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--samples_per_shard", type=int, default=10000)
    args = ap.parse_args()

    band_paths, band_keys = index_keys(Path(args.bands_dir))
    text_paths, text_keys = index_keys(Path(args.text_dir))
    keys = sorted(set(band_keys) & set(text_keys))
    print(f"{len(band_keys)} band entries, {len(text_keys)} text entries, {len(keys)} joined samples")

    band_envs = [open_env(p) for p in band_paths]
    text_envs = [open_env(p) for p in text_paths]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_paths, key_to_shard = [], {}
    for shard_id, start in enumerate(range(0, len(keys), args.samples_per_shard)):
        shard_path = out_dir / f"shard_{shard_id:04d}.lmdb"
        shard_paths.append(str(shard_path))
        env = lmdb.open(str(shard_path), map_size=1 << 40, subdir=False, lock=False)
        txn = env.begin(write=True)
        for n, key in enumerate(tqdm(keys[start:start + args.samples_per_shard], desc=shard_path.name, ncols=80), 1):
            with band_envs[band_keys[key]].begin() as t:
                bands = decode_record(t.get(key.encode("ascii")))["bands"]
            with text_envs[text_keys[key]].begin() as t:
                text = pickle.loads(t.get(key.encode("ascii")))
            record = {"bands": bands, **text}
            txn.put(key.encode("ascii"), pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))
            key_to_shard[key] = shard_id
            if n % 1000 == 0:
                txn.commit()
                txn = env.begin(write=True)
        txn.commit()
        env.close()

    with open(out_dir / "shard_index.pkl", "wb") as f:
        pickle.dump({"key_to_shard": key_to_shard, "shard_paths": shard_paths}, f, protocol=4)
    print(f"Wrote {len(shard_paths)} shards and shard_index.pkl to {out_dir}")


if __name__ == "__main__":
    main()
