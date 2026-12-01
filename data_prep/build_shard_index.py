"""Builds ``shard_index.pkl`` (key -> shard id) for a directory of ``*.lmdb`` shards.

The dataset loader uses it for O(1) key lookup instead of probing every shard.
``build_training_shards.py`` already writes this file; use this script for other shard
directories (e.g. fMoW-Sentinel) or after moving shards.

Usage:
    python data_prep/build_shard_index.py --data_path /data/fmow-sentinel/lmdb_train --verify
"""

import argparse
import concurrent.futures
import os
import pickle
import random
from pathlib import Path

import lmdb


def open_env(path: Path):
    return lmdb.open(str(path), readonly=True, lock=False, readahead=False, meminit=False,
                     max_readers=8, subdir=os.path.isdir(path))


def scan(args):
    shard_id, path = args
    env = open_env(path)
    with env.begin() as txn:
        keys = [k.decode("ascii") for k in txn.cursor().iternext(keys=True, values=False)]
    env.close()
    return shard_id, keys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_path", required=True, help="Directory of *.lmdb shards")
    ap.add_argument("--num_workers", type=int, default=32)
    ap.add_argument("--force", action="store_true", help="Rebuild an existing index")
    ap.add_argument("--verify", action="store_true", help="Spot-check a few keys afterwards")
    args = ap.parse_args()

    data_path = Path(args.data_path)
    paths = sorted(data_path.glob("*.lmdb"))
    if not paths:
        raise FileNotFoundError(f"No *.lmdb found in {data_path}")
    out_path = data_path / "shard_index.pkl"
    if out_path.exists() and not args.force:
        print(f"{out_path} exists (use --force to rebuild)")
        return

    key_to_shard, duplicates = {}, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        for shard_id, keys in pool.map(scan, enumerate(paths)):
            for k in keys:
                duplicates += k in key_to_shard
                key_to_shard[k] = shard_id
    with open(out_path, "wb") as f:
        pickle.dump({"key_to_shard": key_to_shard, "shard_paths": [str(p) for p in paths]}, f, protocol=4)
    print(f"Indexed {len(key_to_shard):,} keys in {len(paths)} shards ({duplicates} duplicates) -> {out_path}")

    if args.verify:
        for key in random.sample(list(key_to_shard), min(5, len(key_to_shard))):
            env = open_env(paths[key_to_shard[key]])
            with env.begin() as txn:
                ok = txn.get(key.encode("ascii")) is not None
            env.close()
            print(f"  {key}: {'OK' if ok else 'MISSING'}")


if __name__ == "__main__":
    main()
