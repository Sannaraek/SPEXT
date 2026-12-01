#!/usr/bin/env python
"""Step 1: RSVQAxBEN official splits -> compact question index on reBEN (v2) patches.

For each split (train, test): keep active questions, map each image's v1 name to its reBEN patch
through metadata.parquet's ``s2v1_name``, drop questions whose patch is not in reBEN (cloud/snow
patches removed by reBEN), and write
    <OUT>/index/<split>_images.parquet      img_row -> patch_id, v1_name (sorted by patch_id)
    <OUT>/index/<split>_questions.parquet   qid, img_row, type, group, question, answer
plus a summary with coverage, type counts and the presence yes-rate. Also pre-allocates the band
memmaps that cache_bands.py fills.
"""
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BEN_META, OUT, SIZE, need, normalise_answer, qa_files, question_group  # noqa: E402


def load(path, key):
    t = time.time()
    with open(path) as f:
        d = json.load(f)[key]
    print(f"  {path.name}: {len(d):,} entries in {time.time() - t:.0f}s", flush=True)
    return d


def build(split, v1_to_v2, out):
    fi, fq, fa = qa_files(split)
    imgs = load(fi, "images")
    name = {im["id"]: im["original_name"].rsplit(".", 1)[0] for im in imgs if im.get("active")}
    del imgs
    answers = load(fa, "answers")
    ans = {a["id"]: a["answer"] for a in answers if a.get("active", True)}
    del answers
    questions = load(fq, "questions")

    rows, patches, n_active, n_unmapped = [], set(), 0, 0
    for q in questions:
        if not q.get("active", True):
            continue
        n_active += 1
        v2 = v1_to_v2.get(name.get(q["img_id"]))
        if v2 is None:
            n_unmapped += 1
            continue
        patches.add(v2)
        rows.append((q["id"], v2, q["type"], q["question"], ans[q["answers_ids"][0]]))
    del questions, ans

    order = sorted(patches)
    row_of = {p: i for i, p in enumerate(order)}
    v2_to_v1 = {v2: v1 for v1, v2 in v1_to_v2.items()}
    pd.DataFrame({"patch_id": order, "v1_name": [v2_to_v1[p] for p in order]}).to_parquet(
        out / f"{split}_images.parquet")
    df = pd.DataFrame(rows, columns=["qid", "patch_id", "type", "question", "answer"])
    df["img_row"] = df.patch_id.map(row_of).astype(np.int32)
    df["group"] = [question_group(q, t) for q, t in zip(df.question, df.type)]
    df["answer"] = df.answer.map(normalise_answer)
    df = df[["qid", "img_row", "type", "group", "question", "answer"]]
    df.to_parquet(out / f"{split}_questions.parquet")

    pres = df[df.type == "presence"]
    summary = {
        "split": split, "active_questions": n_active, "unmapped_questions": n_unmapped,
        "kept_questions": len(df), "coverage": len(df) / max(n_active, 1),
        "images": len(order), "types": df.type.value_counts().to_dict(),
        "presence_yes_rate": float((pres.answer == "yes").mean()),
        "presence_groups": pres.group.value_counts().to_dict(),
        "lc_distinct_answers": int(df[df.type != "presence"].answer.nunique()),
    }
    print(json.dumps(summary, indent=1), flush=True)
    return summary, set(order)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "test"])
    split = ap.parse_args().split
    out = OUT / "index"
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(need(BEN_META, "BEN_META"), columns=["patch_id", "s2v1_name"]).dropna()
    v1_to_v2 = dict(zip(meta.s2v1_name, meta.patch_id))
    print(f"reBEN patches with a v1 name: {len(v1_to_v2):,}", flush=True)

    summary, patches = build(split, v1_to_v2, out)
    other = out / f"{'test' if split == 'train' else 'train'}_images.parquet"
    if other.exists():
        overlap = len(patches & set(pd.read_parquet(other).patch_id))
        summary["train_test_patch_overlap"] = overlap
        print(f"train/test patch overlap: {overlap}", flush=True)
    json.dump(summary, open(out / f"summary_{split}.json", "w"), indent=1)

    bands = OUT / "bands"
    bands.mkdir(parents=True, exist_ok=True)
    n = summary["images"]
    np.memmap(bands / f"{split}.u16", dtype=np.uint16, mode="w+", shape=(n, 10, SIZE, SIZE)).flush()
    np.memmap(bands / f"{split}.ok", dtype=np.uint8, mode="w+", shape=(n,)).flush()
    json.dump({"shape": [n, 10, SIZE, SIZE], "dtype": "uint16"}, open(bands / f"{split}.json", "w"))
    print("INDEX_DONE", split, flush=True)


if __name__ == "__main__":
    main()
