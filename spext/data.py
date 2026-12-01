"""LMDB datasets for SPEXT pre-training.

Each LMDB value is a record keyed by ``"<sample_id>_<time_id>"`` and decoded by
:func:`decode_record`. Supported encodings: pickle, msgpack (+ blosc-compressed
int16 ``bands``), and npz. Fields:

* ``bands``        (C, H, W) int16/float raw Sentinel-2 digital numbers (required)
* ``captions``     (K, 1024) per-sentence caption embeddings        (Stage II only)
* ``address``      (1024,)   geographic-anchor sentence embedding    (Stage II only)
* ``combined_emb`` (1024,)   embedding of "caption + address" text   (Stage II only)

A directory of ``*.lmdb`` shards can be accompanied by ``shard_index.pkl``
(see ``data_prep/build_shard_index.py``) for O(1) key-to-shard lookup.
"""

from __future__ import annotations

import io
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from torchvision import transforms

from .constants import (
    FMOW_DROP_BANDS,
    FMOW_S2_MEAN,
    FMOW_S2_STD,
    SSL4EO_DROP_BANDS,
    SSL4EO_S2L2A_MEAN,
    SSL4EO_S2L2A_STD,
    TEXT_DIM,
)


def decode_record(data: bytes):
    """Decodes one LMDB value (pickle, msgpack[+blosc] or npz) into a dict."""
    if data[:2] == b"\x80\x04":
        return pickle.loads(data)
    try:
        import msgpack

        unpacked = msgpack.unpackb(data, raw=False)
        if isinstance(unpacked, dict) and "bands" in unpacked and "shape" in unpacked:
            if isinstance(unpacked["bands"], bytes):
                try:
                    import blosc

                    dtype = np.dtype(unpacked.get("dtype", "int16"))
                    arr = np.frombuffer(blosc.decompress(unpacked["bands"]), dtype=dtype)
                    return {**unpacked, "bands": arr.reshape(unpacked["shape"])}
                except Exception:
                    pass
            return unpacked
    except Exception:
        pass
    try:
        return dict(np.load(io.BytesIO(data)))
    except Exception:
        return pickle.loads(data)


def parse_time_id(key: str) -> int:
    """``"0001234_2"`` -> 2. Keys without a time suffix return -1."""
    return int(key.rsplit("_", 1)[1]) if "_" in key else -1


def _is_rank0():
    return not dist.is_initialized() or dist.get_rank() == 0


class LMDBReader:
    """Lazily opened, read-only LMDB environment (one per worker process)."""

    def __init__(self, path):
        self.path = str(path)
        self.env = None
        self._txn = None

    def _ensure_txn(self):
        if self.env is None:
            import lmdb

            self.env = lmdb.open(
                self.path,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                max_readers=1024,
                subdir=os.path.isdir(self.path),
            )
            self._txn = None
        if self._txn is None:
            # A long-lived read transaction avoids per-sample transaction overhead.
            self._txn = self.env.begin(write=False)

    def get(self, key: str):
        self._ensure_txn()
        try:
            value = self._txn.get(key.encode("ascii"))
        except Exception:
            self._txn = None  # stale transaction after an I/O error: retry once
            self._ensure_txn()
            value = self._txn.get(key.encode("ascii"))
        if value is None:
            raise KeyError(key)
        return decode_record(value)

    def keys(self):
        self._ensure_txn()
        return [k.decode("ascii") for k in self._txn.cursor().iternext(keys=True, values=False)]

    def close(self):
        if self._txn is not None:
            try:
                self._txn.abort()
            except Exception:
                pass
            self._txn = None
        if self.env is not None:
            self.env.close()
            self.env = None

    def __getstate__(self):
        # Environments cannot be pickled into DataLoader workers; reopen lazily.
        return {"path": self.path, "env": None, "_txn": None}


class SentinelLMDBDataset(Dataset):
    """Sentinel-2 samples from one LMDB file or a directory of ``*.lmdb`` shards.

    Band processing order matches pre-training: optional ``masked_bands`` are set to
    their dataset mean (RGB-only ablation), then ``transform`` (crop + normalise) is
    applied to all stored bands, then ``dropped_bands`` are removed.
    """

    def __init__(
        self,
        data_path,
        transform=None,
        time_ids=None,
        dropped_bands=None,
        masked_bands=None,
        band_mean=None,
        with_text: bool = False,
    ):
        self.transform = transform
        self.dropped_bands = dropped_bands
        self.masked_bands = masked_bands
        self.band_mean = band_mean
        self.with_text = with_text

        path = Path(data_path)
        if path.is_dir() and any(path.glob("*.lmdb")):
            lmdb_paths = sorted(path.glob("*.lmdb"))
            index_path, cache_path = path / "shard_index.pkl", path / "keys_cache.npy"
        elif path.exists():
            lmdb_paths = [path]
            index_path = path.parent / f"{path.stem}_shard_index.pkl"
            cache_path = path.parent / f"{path.stem}_keys_cache.npy"
        else:
            raise FileNotFoundError(f"No LMDB data found at {data_path}")
        self.readers = [LMDBReader(p) for p in lmdb_paths]

        self.key_to_shard = None
        if index_path.exists():
            with open(index_path, "rb") as f:
                self.key_to_shard = pickle.load(f)["key_to_shard"]
            all_keys = list(self.key_to_shard.keys())
        elif cache_path.exists():
            all_keys = np.load(cache_path, allow_pickle=True).tolist()
        else:
            if _is_rank0():
                print(f"[Dataset] Indexing keys of {len(self.readers)} shard(s) (run build_shard_index.py to cache)")
                all_keys = []
                for reader in self.readers:
                    all_keys.extend(reader.keys())
                    reader.close()
                np.save(cache_path, np.array(all_keys))
            if dist.is_initialized():
                dist.barrier()
                if not _is_rank0():
                    all_keys = np.load(cache_path, allow_pickle=True).tolist()

        if time_ids is not None:
            valid = set(map(int, time_ids))
            all_keys = [k for k in all_keys if parse_time_id(k) in valid]
        self.keys = all_keys
        if _is_rank0():
            print(f"[Dataset] {len(self.keys)} samples from {data_path}")

    def __len__(self):
        return len(self.keys)

    def _read(self, key):
        if self.key_to_shard is not None:
            shard = self.key_to_shard.get(key)
            candidates = [self.readers[shard]] if shard is not None else []
        else:
            candidates = self.readers
        for reader in candidates:
            try:
                return reader.get(key)
            except KeyError:
                continue
            except Exception as e:
                print(f"[Dataset] LMDB read error for key={key}: {e}", flush=True)
        return None

    def __getitem__(self, idx, retries=0):
        if retries > 10:
            raise RuntimeError(f"Too many unreadable samples (last key={self.keys[idx]}). Check LMDB integrity.")
        key = self.keys[idx]
        record = self._read(key)
        if record is None or "bands" not in record:
            return self.__getitem__(random.randint(0, len(self) - 1), retries + 1)

        bands = torch.from_numpy(np.array(record["bands"], dtype=np.float32))
        if bands.ndim == 4 and bands.size(0) == 1:
            bands = bands.squeeze(0)
        if self.masked_bands and self.band_mean and bands.shape[0] == len(self.band_mean):
            for b in self.masked_bands:
                bands[b] = self.band_mean[b]
        if self.transform is not None:
            bands = self.transform(bands)
        if self.dropped_bands:
            keep = [i for i in range(bands.shape[0]) if i not in self.dropped_bands]
            bands = bands[keep]

        if not self.with_text:
            return bands
        return {
            "bands": bands,
            "captions": torch.as_tensor(np.asarray(record.get("captions", [])), dtype=torch.float32),
            "address": torch.as_tensor(np.asarray(record.get("address", [])), dtype=torch.float32),
            "combined_emb": torch.as_tensor(np.asarray(record.get("combined_emb", [])), dtype=torch.float32),
            "key": key,
        }


def collate_with_captions(batch):
    """Stacks bands and zero-pads the variable number of caption sentences."""
    caps = [b["captions"] for b in batch]
    cap_lengths = torch.tensor([c.size(0) if c.dim() > 0 and c.numel() > 0 else 0 for c in caps], dtype=torch.long)
    max_cap = int(cap_lengths.max()) if cap_lengths.numel() > 0 else 0
    padded = torch.zeros(len(batch), max_cap, caps[0].size(-1) if max_cap > 0 else TEXT_DIM)
    for i, c in enumerate(caps):
        if cap_lengths[i] > 0:
            padded[i, : cap_lengths[i]] = c
    return {
        "bands": torch.stack([b["bands"] for b in batch]),
        "captions": padded,
        "cap_lengths": cap_lengths,
        "address": torch.stack([b["address"] for b in batch]),
        "combined_emb": torch.stack([b["combined_emb"] for b in batch]),
        "key": [b["key"] for b in batch],
    }


def build_pretrain_dataset(name: str, data_path, img_size: int, is_train: bool = True, rgb_only: bool = False):
    """Builds the fMoW-S2 (Stage I) or SSL4EO-S12 (Stage II) dataset with the paper's augmentation."""
    if name == "fmow":
        mean, std, dropped = FMOW_S2_MEAN, FMOW_S2_STD, FMOW_DROP_BANDS
        # 13-band storage order; B02/B03/B04 are indices 1-3. Masking runs before dropping.
        masked = [4, 5, 6, 7, 8, 11, 12] if rgb_only else None
        time_ids, with_text = None, False
    elif name == "ssl4eo":
        mean, std, dropped = SSL4EO_S2L2A_MEAN, SSL4EO_S2L2A_STD, SSL4EO_DROP_BANDS
        # 12-band storage order; B02/B03/B04 are indices 1-3. Masking runs before dropping.
        masked = [4, 5, 6, 7, 8, 10, 11] if rgb_only else None
        time_ids, with_text = [0, 1, 2, 3], True  # the four seasonal acquisitions
    else:
        raise ValueError(f"Unknown dataset: {name}")

    bicubic = transforms.InterpolationMode.BICUBIC
    if is_train:
        ops = [transforms.RandomResizedCrop(img_size, scale=(0.2, 1.0), interpolation=bicubic),
               transforms.RandomHorizontalFlip()]
    else:
        ops = [transforms.CenterCrop(img_size)]
    ops.append(transforms.Normalize(mean=mean, std=std))

    return SentinelLMDBDataset(
        data_path,
        transform=transforms.Compose(ops),
        time_ids=time_ids,
        dropped_bands=dropped,
        masked_bands=masked,
        band_mean=mean,
        with_text=with_text,
    )
