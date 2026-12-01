#!/usr/bin/env python
"""Step 3: encoder tokens for every indexed patch -> float16 memmaps.

    <OUT>/tokens/<name>_<split>.f16  (+ .json with the shape)

Each encoder gets its own native input convention:
  spext       bicubic 120 -> 128, +1000 L2A offset, SSL4EO statistics (the release's BigEarthNet
              protocol) -> patch_tokens (256 x 768)
  msclip      bicubic 120 -> 224, Llama3-MS-CLIP's own statistics (offset-free L2A) -> ViT-B/16 patch
              tokens (196 x 768)
  rgb         bicubic 120 -> 128, B04/B03/B02 percentile-stretched (arms.render_rgb)
              -> Qwen3-VL processor and vision tower; writes both
              rgb_fresh (pre-merger, 1152-d) and rgb_native (after the pretrained merger, 4096-d)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import MS_MEANS, MS_STDS, MSCLIP_WEIGHTS, OUT, SPEXT_CKPT, VLM, need  # noqa: E402
import arms as A                                                               # noqa: E402
from spext.constants import S2_L2A_OFFSET, S2_MEAN, S2_STD                     # noqa: E402


def resize(x, size):
    return F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=True)


class Writer:
    def __init__(self, name, split, n):
        self.path, self.meta, self.n, self.mm = (OUT / "tokens" / f"{name}_{split}.f16",
                                                  OUT / "tokens" / f"{name}_{split}.json", n, None)

    def write(self, start, t):
        t = t.detach().to(torch.float16).cpu().numpy()
        if self.mm is None:
            shape = (self.n,) + t.shape[1:]
            self.mm = np.memmap(self.path, dtype=np.float16, mode="w+", shape=shape)
            json.dump({"shape": list(shape), "dtype": "float16"}, open(self.meta, "w"))
            print(f"  {self.path.name}: {shape}", flush=True)
        self.mm[start:start + len(t)] = t

    def close(self):
        self.mm.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=["spext", "msclip", "rgb"])
    ap.add_argument("--split", required=True, choices=["train", "test"])
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    dev = "cuda"
    (OUT / "tokens").mkdir(parents=True, exist_ok=True)
    shape = tuple(json.load(open(OUT / "bands" / f"{args.split}.json"))["shape"])
    bands = np.memmap(OUT / "bands" / f"{args.split}.u16", dtype=np.uint16, mode="r", shape=shape)
    ok = np.memmap(OUT / "bands" / f"{args.split}.ok", dtype=np.uint8, mode="r", shape=(shape[0],))
    n = shape[0]
    print(f"{args.encoder}/{args.split}: {n} patches, {int(ok.sum())} with bands", flush=True)

    if args.encoder == "spext":
        from spext import load_spext
        model = load_spext(SPEXT_CKPT, device=dev).eval()
        mean = torch.tensor(S2_MEAN, device=dev).view(1, -1, 1, 1)
        std = torch.tensor(S2_STD, device=dev).view(1, -1, 1, 1)
        writers = {"spext": Writer("spext", args.split, n)}
    elif args.encoder == "msclip":
        arm = A.MsclipArm(need(MSCLIP_WEIGHTS, "MSCLIP_WEIGHTS"), dev)
        mean = torch.tensor(MS_MEANS, device=dev).view(1, -1, 1, 1)
        std = torch.tensor(MS_STDS, device=dev).view(1, -1, 1, 1)
        writers = {"msclip": Writer("msclip", args.split, n)}
    else:
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor
        processor = AutoProcessor.from_pretrained(VLM)
        vlm = AutoModelForImageTextToText.from_pretrained(VLM, dtype=torch.bfloat16, device_map=dev)
        visual = (vlm.model if hasattr(vlm, "model") else vlm).visual.eval()
        writers = {"rgb_fresh": Writer("rgb_fresh", args.split, n),
                   "rgb_native": Writer("rgb_native", args.split, n)}

    t0 = time.time()
    with torch.no_grad():
        for start in range(0, n, args.batch):
            x = torch.from_numpy(np.array(bands[start:start + args.batch])).to(dev).float()
            B = x.shape[0]
            if args.encoder == "spext":
                writers["spext"].write(start, model((resize(x, 128) + S2_L2A_OFFSET - mean) / std)["patch_tokens"])
            elif args.encoder == "msclip":
                writers["msclip"].write(start, arm.tokens((resize(x, 224) - mean) / std))
            else:
                dn = resize(x, 128).clamp_min(0).cpu()
                imgs = [Image.fromarray(A.render_rgb(dn[i])) for i in range(B)]
                enc = processor.image_processor(images=imgs, return_tensors="pt")
                out = visual(enc["pixel_values"].to(dev, dtype=visual.dtype),
                             grid_thw=enc["image_grid_thw"].to(dev))
                pre, post = out.last_hidden_state, out.pooler_output
                writers["rgb_fresh"].write(start, pre.reshape(B, pre.shape[-2] // B, pre.shape[-1]))
                writers["rgb_native"].write(start, post.reshape(B, post.shape[-2] // B, post.shape[-1]))
            if (start // args.batch) % 100 == 0:
                done = start + B
                print(f"  {done}/{n}  {done / (time.time() - t0):.0f} patches/s", flush=True)
    for w in writers.values():
        w.close()
    print(f"TOKENS_DONE {args.encoder} {args.split} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
