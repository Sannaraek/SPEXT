"""Converts SSL4EO-S12 v1.1 S2L2A ``*.zarr.zip`` archives into LMDB shards of raw bands.

SPEXT was trained on the Zarr release (embed2scale/SSL4EO-S12-v1.1-Zarr: 64 locations x 4 seasons
per archive, L2A values including the +1000 offset). Archives of embed2scale/SSL4EO-S12-v1.1 (one
location per archive, packed in ``.tar`` files, offset removed) are also accepted; extract them
first (``tar -xf ssl4eos12_shard_000001.tar -C <in_dir>``).

Each (sample, season) pair becomes one entry:
    key   = "<7-digit sample id>_<time index 0..3>"
    value = {"bands": int16 array (12, H, W)}     (pickle; --compress uses msgpack + blosc)

Every --merge_factor archives are written to one LMDB shard.

Usage:
    python data_prep/ssl4eo_bands_to_lmdb.py --in_dir /data/SSL4EO-S12-v1.1-Zarr/train/S2L2A \
        --out_dir /data/ssl4eo-s12/train/bands_lmdb
"""

import argparse
import glob
import pickle
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import lmdb
import numpy as np
import zarr
from tqdm import tqdm

LMDB_MAP_SIZE = 1 << 41  # 2 TB (sparse; only the used size is allocated)
COMMIT_EVERY = 1000


def list_archives(in_dir: Path) -> list[Path]:
    patterns = ["*.zarr.zip", "*.zarr2.zip"]
    paths = [Path(p) for pat in patterns for p in glob.glob(str(in_dir / pat))]

    def chunk_number(p: Path) -> int:
        m = re.search(r"_(\d+)\.zarr", p.name)
        return int(m.group(1)) if m else 10**9

    return sorted(paths, key=chunk_number)


def extract_archive(zip_path: Path, tmp_root: Path) -> Path:
    """Unzips one archive and returns the zarr group containing ``bands``/``sample_id``/``time_``."""
    tmp_dir = tmp_root / zip_path.stem
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp_dir)
    for arr in tmp_dir.rglob("bands"):
        if (arr / ".zarray").exists():
            return arr.parent
    raise FileNotFoundError(f"No 'bands' array found in {zip_path}")


def read_entries(group_path: Path, compress: bool):
    bands = np.asarray(zarr.open(str(group_path / "bands"), mode="r"), dtype=np.int16)
    sample_ids = np.asarray(zarr.open(str(group_path / "sample_id"), mode="r"))
    if bands.ndim == 4:  # one location per archive (current HF release): (T, C, H, W)
        bands, sample_ids = bands[None], sample_ids.reshape(1, -1)
    entries = []  # bands: (N, T, C, H, W), C = B01..B12 without B10
    for i in range(bands.shape[0]):
        for t in range(bands.shape[1]):
            raw = str(sample_ids[i, t])
            m = re.search(r"(\d{5,7})", raw)
            sid = m.group(1).zfill(7) if m else raw[:7].zfill(7)
            arr = np.ascontiguousarray(bands[i, t])
            if compress:
                import blosc
                import msgpack

                payload = msgpack.packb(
                    {"shape": arr.shape, "dtype": "int16",
                     "bands": blosc.compress(memoryview(arr), typesize=2, cname="zstd", clevel=5)},
                    use_bin_type=True,
                )
            else:
                payload = pickle.dumps({"bands": arr}, protocol=pickle.HIGHEST_PROTOCOL)
            entries.append((f"{sid}_{t}", payload))
    return entries


def write_lmdb(path: Path, entries):
    env = lmdb.open(str(path), map_size=LMDB_MAP_SIZE)
    txn = env.begin(write=True)
    try:
        for i, (key, payload) in enumerate(entries, 1):
            txn.put(key.encode("ascii"), payload)
            if i % COMMIT_EVERY == 0:
                txn.commit()
                txn = env.begin(write=True)
        txn.commit()
    finally:
        env.sync()
        env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in_dir", required=True, help="Directory with SSL4EO-S12 S2L2A *.zarr.zip archives")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--merge_factor", type=int, default=8, help="Archives per LMDB shard")
    ap.add_argument("--compress", action="store_true", help="Blosc-compress bands (smaller, slower to read)")
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    in_dir, out_dir = Path(args.in_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archives = list_archives(in_dir)
    print(f"Found {len(archives)} archives in {in_dir}")

    tmp_root = Path(tempfile.mkdtemp(prefix="ssl4eo_zarr_"))
    try:
        for start in range(0, len(archives), args.merge_factor):
            shard_id = start // args.merge_factor
            out_path = out_dir / f"ssl4eo_bands_{shard_id:03d}.lmdb"
            if args.skip_existing and out_path.exists():
                continue
            entries = []
            for zip_path in tqdm(archives[start:start + args.merge_factor], desc=f"shard {shard_id:03d}", ncols=80):
                try:
                    entries.extend(read_entries(extract_archive(zip_path, tmp_root), args.compress))
                except Exception as e:
                    print(f"[ERROR] {zip_path.name}: {e}")
                finally:
                    for sub in tmp_root.iterdir():
                        shutil.rmtree(sub, ignore_errors=True)
            if entries:
                write_lmdb(out_path, entries)
                print(f"Wrote {out_path.name}: {len(entries)} entries")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
