#!/usr/bin/env python
"""Step 2: read the 10 SPEXT bands of every indexed reBEN patch into a uint16 memmap.

B02/B03/B04/B08 are 120x120 (10 m); B05/B06/B07/B8A/B11/B12 are 60x60 (20 m) and are bilinearly
upsampled. Values are stored as read (no offset, no scaling).
Rows are split across array tasks; each task writes only its own rows.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BANDS, BEN_ROOT, OUT, SIZE, TILE_RE, need  # noqa: E402


def read_patch(pid):
    import rasterio
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    out = np.zeros((10, SIZE, SIZE), np.uint16)
    try:
        folder = need(BEN_ROOT, "BEN_ROOT") / TILE_RE.match(pid).group(1) / pid
        for i, b in enumerate(BANDS):
            with rasterio.open(folder / f"{pid}_{b}.tif") as src:
                a = src.read(1).astype(np.float32)
            if a.shape[-1] != SIZE:
                a = F.interpolate(torch.from_numpy(a)[None, None], size=(SIZE, SIZE),
                                  mode="bilinear", align_corners=False)[0, 0].numpy()
            out[i] = np.clip(np.rint(a), 0, 65535).astype(np.uint16)
        return out, 1
    except Exception:
        return out, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "test"])
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--procs", type=int, default=64)
    args = ap.parse_args()

    pids = pd.read_parquet(OUT / "index" / f"{args.split}_images.parquet").patch_id.tolist()
    n = len(pids)
    shape = tuple(json.load(open(OUT / "bands" / f"{args.split}.json"))["shape"])
    assert shape[0] == n, (shape, n)
    mm = np.memmap(OUT / "bands" / f"{args.split}.u16", dtype=np.uint16, mode="r+", shape=shape)
    ok = np.memmap(OUT / "bands" / f"{args.split}.ok", dtype=np.uint8, mode="r+", shape=(n,))
    lo, hi = n * args.task // args.ntasks, n * (args.task + 1) // args.ntasks
    print(f"{args.split}: rows {lo}..{hi} of {n}", flush=True)

    t0, done, bad = time.time(), 0, 0
    sums = np.zeros(10)
    with Pool(args.procs) as pool:
        for k, (arr, good) in enumerate(pool.imap(read_patch, pids[lo:hi], chunksize=8)):
            mm[lo + k] = arr
            ok[lo + k] = good
            done += 1
            bad += 1 - good
            if good and k % 97 == 0:
                sums += arr.reshape(10, -1).mean(1)
            if done % 20000 == 0:
                print(f"  {done}/{hi - lo}  missing {bad}  {done / (time.time() - t0):.0f} patches/s", flush=True)
    mm.flush()
    ok.flush()
    nsamp = max(1, sum(1 for k in range(hi - lo) if k % 97 == 0))
    print(f"done {done} rows, missing {bad}, {time.time() - t0:.0f}s", flush=True)
    print("sampled band means (raw DN, B02..B12):", np.round(sums / nsamp).astype(int).tolist(), flush=True)
    print("BANDS_DONE", flush=True)


if __name__ == "__main__":
    main()
