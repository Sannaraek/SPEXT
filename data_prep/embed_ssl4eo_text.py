"""Pre-computes the frozen sentence embeddings used for Stage II supervision.

For every (sample id, season) key in the SSL4EO-S12 caption CSVs, writes one LMDB entry
    {"captions":     float32 (K, 1024)  one L2-normalised embedding per caption sentence (MTP targets),
     "address":      float32 (1024,)    L2-normalised embedding of the geographic anchor sentence,
     "combined_emb": float32 (1024,)    un-normalised embedding of "<caption> <anchor>" (ITC target)}

Inputs (matched by the chunk number in the file name):
  * captions/ssl4eos12_*_seasonal_data_<chunk>.csv   columns: sample_id, time_id, caption
  * metadata/ssl4eos12_*_metadata_<chunk>.csv        columns: sample_id ("<sid>_<tid>"), and the
    geographic anchor sentence in one of: prompt_address, address, prompt
    (e.g. "Patch of land during dry season near Chiclayo, Lambayeque, Peru.")

Usage:
    python data_prep/embed_ssl4eo_text.py --caps_dir /data/ssl4eo-s12/train/captions \
        --meta_dir /data/ssl4eo-s12/train/metadata --out_dir /data/ssl4eo-s12/train/text_lmdb
"""

import argparse
import glob
import pickle
import re
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd

CAPTION_COL = "caption"
ADDRESS_COLS = ("prompt_address", "address", "prompt")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“‘(])")


def normalize_text(s) -> str:
    return " ".join(str(s or "").strip().split())


def ensure_punct(s) -> str:
    t = normalize_text(s)
    return t + "." if t and t[-1] not in ".!?" else t


def split_sentences(text) -> list[str]:
    t = normalize_text(text)
    if not t:
        return []
    if len(t) < 120 and not re.search(r"[.!?]", t):
        return [ensure_punct(t)]
    parts = [ensure_punct(p.strip()) for p in SENTENCE_SPLIT.split(t) if p.strip()]
    return parts or [t]


def parse_key(sample_id) -> tuple[str, int]:
    s = str(sample_id)
    if "_" in s:
        sid, tid = s.rsplit("_", 1)
        return sid.zfill(7), int(tid)
    return s.zfill(7), -1


def chunk_id(path: Path):
    m = re.search(r"_(\d+)\.", path.name)
    return m.group(1) if m else None


def list_sorted(directory: Path, pattern: str) -> list[Path]:
    paths = [Path(p) for p in glob.glob(str(directory / pattern))]
    return sorted(paths, key=lambda p: int(chunk_id(p) or 10**9))


def encode(model, sentences, batch_size, normalize):
    if not sentences:
        return np.zeros((0, model.get_sentence_embedding_dimension()), dtype=np.float32)
    return model.encode(sentences, batch_size=batch_size, convert_to_numpy=True,
                        normalize_embeddings=normalize, show_progress_bar=False).astype(np.float32)


def embed_chunk(cap_csv: Path, meta_csv: Path, model, batch_size: int):
    """Returns {key: record} for keys present in both CSVs."""
    cdf = pd.read_csv(cap_csv)
    missing = {"sample_id", "time_id", CAPTION_COL} - set(cdf.columns)
    if missing:
        raise ValueError(f"{cap_csv.name}: missing columns {missing}")
    sentences, last_caption = {}, {}
    for sid, tid, caption in zip(cdf["sample_id"].astype(str).str.zfill(7), cdf["time_id"].astype(int), cdf[CAPTION_COL]):
        key = (sid, tid)
        sents = split_sentences(caption)
        if sents:
            sentences.setdefault(key, []).extend(sents)
        last_caption[key] = ensure_punct(caption)

    mdf = pd.read_csv(meta_csv)
    addr_col = next((c for c in ADDRESS_COLS if c in mdf.columns), None)
    if addr_col is None:
        raise ValueError(f"{meta_csv.name}: none of {ADDRESS_COLS} present")
    address = {parse_key(s): ensure_punct(a) for s, a in zip(mdf["sample_id"], mdf[addr_col].astype(str))}

    keys = sorted(set(sentences) & set(address))
    combined = {k: " ".join(filter(None, [last_caption.get(k, ""), address[k]])) for k in keys}
    keys = [k for k in keys if combined[k].strip()]

    # Caption sentences and anchors are unit-normalised; the combined ITC target is not.
    flat = [s for k in keys for s in sentences[k]]
    sent_emb = encode(model, flat, batch_size, normalize=True)
    addr_emb = encode(model, [address[k] for k in keys], batch_size, normalize=True)
    comb_emb = encode(model, [combined[k] for k in keys], batch_size, normalize=False)

    records, offset = {}, 0
    for i, k in enumerate(keys):
        n = len(sentences[k])
        records[f"{k[0]}_{k[1]}"] = {
            "captions": sent_emb[offset:offset + n],
            "address": addr_emb[i],
            "combined_emb": comb_emb[i],
        }
        offset += n
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caps_dir", required=True)
    ap.add_argument("--meta_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--caps_pattern", default="ssl4eos12_*_seasonal_data_*.csv")
    ap.add_argument("--meta_pattern", default="ssl4eos12_*_metadata_*.csv")
    ap.add_argument("--model_id", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--device", default=None, help="e.g. cuda, cpu (default: auto)")
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--merge_factor", type=int, default=8, help="CSV chunks per LMDB shard")
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap_csvs = list_sorted(Path(args.caps_dir), args.caps_pattern)
    meta_by_chunk = {chunk_id(p): p for p in list_sorted(Path(args.meta_dir), args.meta_pattern)}
    model = SentenceTransformer(args.model_id, device=args.device)

    for start in range(0, len(cap_csvs), args.merge_factor):
        out_path = out_dir / f"ssl4eo_text_{start // args.merge_factor:03d}.lmdb"
        if args.skip_existing and out_path.exists():
            continue
        records = {}
        for cap_csv in cap_csvs[start:start + args.merge_factor]:
            meta_csv = meta_by_chunk.get(chunk_id(cap_csv))
            if meta_csv is None:
                print(f"[SKIP] no metadata CSV for {cap_csv.name}")
                continue
            try:
                records.update(embed_chunk(cap_csv, meta_csv, model, args.batch_size))
            except Exception as e:
                print(f"[ERROR] {cap_csv.name}: {e}")
        if not records:
            continue
        env = lmdb.open(str(out_path), map_size=1 << 40)
        with env.begin(write=True) as txn:
            for key, record in records.items():
                txn.put(key.encode("ascii"), pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))
        env.close()
        print(f"Wrote {out_path.name}: {len(records)} entries")


if __name__ == "__main__":
    main()
