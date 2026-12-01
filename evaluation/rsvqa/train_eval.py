#!/usr/bin/env python
"""Step 4: train one arm on the full RSVQAxBEN train split and score the full test split.

    torchrun --standalone --nproc_per_node 4 train_eval.py --arm spext_frozen

Identical treatment for every arm (see README.md):
  * cached encoder tokens -> freshly initialised projection MLP (arms.Projection) -> prefix-injected
    into Qwen3-VL-8B via inputs_embeds, followed by "<question>\\n"; loss on "<answer><eos>" only.
    rgb_native has no projection: Qwen's own pretrained merger already emits LLM-width tokens.
  * *_frozen: LLM frozen, only the projection trains. *_lora: + LoRA (r=32, alpha=64, dropout .05)
    on the language model's q/v/o/gate projections.
  * AdamW (projection 1e-3, LoRA 1e-4, weight decay 0.01), 1,000-step linear warm-up then cosine
    to 10%, 16 questions per GPU x 4 GPUs, one epoch over every training question, seed 0.
  * Every test question. Presence: compare the next-token logits of "yes" and "no" after the
    prompt. LC: greedy generation (<= 96 new tokens); exact match of the normalised answer string
    (primary) and CORINE class-set F1 (secondary).
Sequences are contiguous ([visual][prompt][answer][pad]) in training, and generation uses LEFT padding, so
no prompt is answered from a padding position.
"""
import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import OUT, SPECTRAL_GROUPS, VLM, lc_classes, normalise_answer  # noqa: E402
import arms as A                                                             # noqa: E402

ARMS = {"spext_frozen": ("spext", False), "spext_lora": ("spext", True),
        "msclip_frozen": ("msclip", False),
        "rgb_fresh_frozen": ("rgb_fresh", False), "rgb_fresh_lora": ("rgb_fresh", True),
        "rgb_native_lora": ("rgb_native", True)}


def tokens_mm(name, split):
    meta = json.load(open(OUT / "tokens" / f"{name}_{split}.json"))
    return np.memmap(OUT / "tokens" / f"{name}_{split}.f16", dtype=np.float16, mode="r",
                     shape=tuple(meta["shape"]))


class QA(Dataset):
    def __init__(self, df, name, split):
        self.rows = df.img_row.to_numpy(np.int64)
        self.q = df.question.to_numpy(object)
        self.a = df.answer.to_numpy(object)
        self.name, self.split, self.mm = name, split, None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.mm is None:                      # opened lazily, once per worker
            self.mm = tokens_mm(self.name, self.split)
        return torch.from_numpy(np.array(self.mm[self.rows[i]])), self.q[i], self.a[i], i


class TrainCollate:
    def __init__(self, tok):
        self.tok, self.eos, self.pad = tok, tok.eos_token_id, tok.pad_token_id

    def __call__(self, batch):
        vt, qs, ans, _ = zip(*batch)
        seqs, labs = [], []
        for q, a in zip(qs, ans):
            p = self.tok(q + "\n", add_special_tokens=False).input_ids
            t = self.tok(a, add_special_tokens=False).input_ids + [self.eos]
            seqs.append(p + t)
            labs.append([-100] * len(p) + t)
        L, B = max(map(len, seqs)), len(seqs)
        ids = torch.full((B, L), self.pad, dtype=torch.long)
        lab = torch.full((B, L), -100, dtype=torch.long)
        am = torch.zeros((B, L), dtype=torch.long)
        for i, (s, l) in enumerate(zip(seqs, labs)):
            ids[i, :len(s)] = torch.tensor(s)
            lab[i, :len(l)] = torch.tensor(l)
            am[i, :len(s)] = 1
        return torch.stack(vt), ids, lab, am


class EvalCollate:
    def __init__(self, tok):
        self.tok, self.pad = tok, tok.pad_token_id

    def __call__(self, batch):
        vt, qs, _, idx = zip(*batch)
        ps = [self.tok(q + "\n", add_special_tokens=False).input_ids for q in qs]
        L, B = max(map(len, ps)), len(ps)
        ids = torch.full((B, L), self.pad, dtype=torch.long)
        am = torch.zeros((B, L), dtype=torch.long)
        for i, p in enumerate(ps):               # LEFT padding
            ids[i, L - len(p):] = torch.tensor(p)
            am[i, L - len(p):] = 1
        return torch.stack(vt), ids, am, list(idx)


def project(proj, vt, dev):
    v = vt.to(dev, non_blocking=True).float()
    return (proj(v) if proj is not None else v).to(torch.bfloat16)


def train_loss(llm, proj, vt, ids, lab, am, dev):
    v = project(proj, vt, dev)
    B, NV, _ = v.shape
    emb = llm.get_input_embeddings()(ids.to(dev, non_blocking=True))
    inp = torch.cat([v, emb], 1)
    mask = torch.cat([torch.ones(B, NV, dtype=am.dtype), am], 1).to(dev, non_blocking=True)
    labels = torch.cat([torch.full((B, NV), -100, dtype=torch.long), lab], 1).to(dev, non_blocking=True)
    logits = llm(inputs_embeds=inp, attention_mask=mask).logits
    lg, lb = logits[:, :-1], labels[:, 1:]
    sel = lb != -100
    return F.cross_entropy(lg[sel].float(), lb[sel])


def eval_inputs(llm, proj, vt, ids, am, dev):
    """[left pad][visual][prompt] -- visual prefix placed immediately before each prompt."""
    v = project(proj, vt, dev)
    B, NV, D = v.shape
    L = ids.shape[1]
    emb = llm.get_input_embeddings()(ids.to(dev))
    lens = am.sum(1).tolist()
    full = torch.empty(B, NV + L, D, dtype=emb.dtype, device=dev)
    mask = torch.zeros(B, NV + L, dtype=torch.long, device=dev)
    for i in range(B):
        k = L - lens[i]
        full[i, :k] = emb[i, :k]
        full[i, k:k + NV] = v[i]
        full[i, k + NV:] = emb[i, k:]
        mask[i, k:] = 1
    return full, mask


def allreduce_grads(params, world):
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([g.reshape(-1).float() for g in grads])
    dist.all_reduce(flat)
    flat /= world
    off = 0
    for p, g in zip(params, grads):
        k = g.numel()
        p.grad = flat[off:off + k].view_as(p).to(p.dtype)
        off += k


def rank_batches(n, epoch, rank, world, B, start):
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(1000 + epoch))
    per = n // world
    mine = perm[rank * per:(rank + 1) * per]
    nb = per // B
    return [mine[i * B:(i + 1) * B].tolist() for i in range(start, nb)], nb


def save_ckpt(path, step, proj, llm, opt, sched):
    state = {"step": step, "proj": proj.state_dict() if proj is not None else None,
             "lora": {n: p.detach().cpu() for n, p in llm.named_parameters() if p.requires_grad},
             "opt": opt.state_dict() if opt is not None else None,
             "sched": sched.state_dict() if sched is not None else None}
    tmp = str(path) + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_weights(path, proj, llm):
    st = torch.load(path, map_location="cpu")
    if proj is not None and st["proj"] is not None:
        proj.load_state_dict(st["proj"])
    params = dict(llm.named_parameters())
    for n, t in st["lora"].items():
        params[n].data.copy_(t)
    return st


@torch.no_grad()
def evaluate(llm, proj, tok, test, name, rank, world, dev, out_dir, args):
    llm.eval()
    ds = QA(test, name, "test")
    types = test.type.to_numpy()
    qlen = test.question.str.len().to_numpy()
    mine = np.arange(len(test))[rank::world]
    yes = tok("yes", add_special_tokens=False).input_ids
    no = tok("no", add_special_tokens=False).input_ids
    assert len(yes) == 1 and len(no) == 1, (yes, no)
    yes, no = yes[0], no[0]
    path = out_dir / f"preds_rank{rank}.jsonl"
    # Resume: keep every complete line already written (a killed job can leave a cut-off last line),
    # then score only the questions not yet in the file.
    done_q, keep = set(), []
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    done_q.add(json.loads(line)["qid"])
                    keep.append(line if line.endswith("\n") else line + "\n")
                except Exception:
                    pass
        with open(path, "w") as f:
            f.writelines(keep)
        mine = mine[~np.isin(test.qid.to_numpy()[mine], np.fromiter(done_q, dtype=np.int64))]
        print(f"  rank {rank}: resuming, {len(done_q)} already scored, {len(mine)} to go", flush=True)
    fout = open(path, "a")
    t0, done = time.time(), 0
    for kind, bsz in (("presence", args.eval_bs_presence), ("lc", args.eval_bs_lc)):
        sel = mine[(types[mine] == "presence") == (kind == "presence")]
        sel = sel[np.argsort(qlen[sel], kind="stable")]           # similar lengths -> little padding
        batches = [sel[i:i + bsz].tolist() for i in range(0, len(sel), bsz)]
        dl = DataLoader(ds, batch_sampler=batches, collate_fn=EvalCollate(tok), num_workers=8,
                        pin_memory=True, prefetch_factor=4)
        for vt, ids, am, idx in dl:
            full, mask = eval_inputs(llm, proj, vt, ids, am, dev)
            if kind == "presence":
                lg = llm(inputs_embeds=full, attention_mask=mask).logits[:, -1].float()
                pred = np.where((lg[:, yes] > lg[:, no]).cpu().numpy(), "yes", "no")
                top_ok = ((lg.argmax(-1) == yes) | (lg.argmax(-1) == no)).cpu().numpy()
                for j, i in enumerate(idx):
                    gold = test.answer.iat[i]
                    fout.write(json.dumps({"qid": int(test.qid.iat[i]), "type": "presence",
                                           "group": test.group.iat[i], "gold": gold, "pred": str(pred[j]),
                                           "correct": bool(pred[j] == gold), "fmt": bool(top_ok[j])}) + "\n")
            else:
                gen = llm.generate(inputs_embeds=full, attention_mask=mask, max_new_tokens=96,
                                   do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id,
                                   eos_token_id=tok.eos_token_id)
                for j, i in enumerate(idx):
                    raw = tok.decode(gen[j], skip_special_tokens=True)
                    pred, gold = normalise_answer(raw), test.answer.iat[i]
                    fout.write(json.dumps({"qid": int(test.qid.iat[i]), "type": test.type.iat[i],
                                           "group": "lc", "gold": gold, "pred": pred,
                                           "correct": bool(pred == gold)}) + "\n")
            done += len(idx)
            if rank == 0 and (done // len(idx)) % 200 == 0:
                print(f"  eval {kind}: {done}/{len(mine)}  {done / (time.time() - t0):.0f} q/s", flush=True)
    fout.close()


def aggregate(out_dir, world, arm, train_info):
    recs = []
    for r in range(world):
        with open(out_dir / f"preds_rank{r}.jsonl") as f:
            for l in f:
                try:
                    recs.append(json.loads(l))
                except Exception:
                    pass
    df = pd.DataFrame(recs).drop_duplicates("qid", keep="last")
    pres, lc = df[df.type == "presence"], df[df.type != "presence"]

    def bal(d):
        return 0.5 * (d[d.gold == "yes"].correct.mean() + d[d.gold == "no"].correct.mean())

    f1s = []
    for p, g in zip(lc.pred, lc.gold):
        P, G = lc_classes(p), lc_classes(g)
        tp = len(P & G)
        f1s.append(1.0 if not P and not G else 2 * tp / max(1, len(P) + len(G)))   # 'none' == 'none'
    m = {"arm": arm, "n_test": len(df),
         "presence": {"n": len(pres), "acc": 100 * pres.correct.mean(), "balanced_acc": 100 * bal(pres),
                      "gold_yes_rate": 100 * (pres.gold == "yes").mean(),
                      "majority_baseline": 100 * max((pres.gold == "yes").mean(), (pres.gold == "no").mean()),
                      "format_adherence": 100 * pres.fmt.mean()},
         "lc": {"n": len(lc), "exact_acc": 100 * lc.correct.mean(), "f1": 100 * float(np.mean(f1s)) if f1s else None},
         "groups": {}, "train": train_info}
    m["AA"] = 0.5 * (m["presence"]["acc"] + m["lc"]["exact_acc"])
    m["OA"] = 100 * df.correct.mean()
    for g, d in pres.groupby("group"):
        m["groups"][g] = {"n": len(d), "acc": 100 * d.correct.mean(), "balanced_acc": 100 * bal(d)}
    sp = pres[pres.group.isin(SPECTRAL_GROUPS)]
    m["groups"]["spectral_all"] = {"n": len(sp), "acc": 100 * sp.correct.mean(), "balanced_acc": 100 * bal(sp)}
    json.dump(m, open(out_dir / "metrics.json", "w"), indent=1)
    print(json.dumps(m, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--proj_lr", type=float, default=1e-3)
    ap.add_argument("--lora_lr", type=float, default=1e-4)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--max_train", type=int, default=0, help="smoke tests only; 0 = every question")
    ap.add_argument("--max_test", type=int, default=0, help="smoke tests only; 0 = every question")
    ap.add_argument("--eval_bs_presence", type=int, default=128)
    ap.add_argument("--eval_bs_lc", type=int, default=64)
    ap.add_argument("--eval_only", action="store_true")
    args = ap.parse_args()

    # Ranks finish scoring at different times (generated LC answers differ in length); the default
    # 10-minute NCCL timeout can expire at the final barrier.
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=8))
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = f"cuda:{int(os.environ['LOCAL_RANK'])}"
    torch.cuda.set_device(dev)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    name, use_lora = ARMS[args.arm]
    out_dir = Path(args.out_dir or OUT / "runs" / args.arm)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(OUT / "index" / "train_questions.parquet")
    test = pd.read_parquet(OUT / "index" / "test_questions.parquet")
    ok_tr = np.memmap(OUT / "bands" / "train.ok", dtype=np.uint8, mode="r")
    ok_te = np.memmap(OUT / "bands" / "test.ok", dtype=np.uint8, mode="r")
    train = train[ok_tr[train.img_row.to_numpy()] == 1].reset_index(drop=True)
    test = test[ok_te[test.img_row.to_numpy()] == 1].reset_index(drop=True)
    if args.max_train:
        train = train.sample(n=min(args.max_train, len(train)), random_state=0).reset_index(drop=True)
    if args.max_test:
        test = test.sample(n=min(args.max_test, len(test)), random_state=0).reset_index(drop=True)
    if rank == 0:
        print(f"arm={args.arm} tokens={name} lora={use_lora} world={world} train={len(train):,} "
              f"test={len(test):,}", flush=True)

    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(VLM)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    vlm = AutoModelForImageTextToText.from_pretrained(VLM, dtype=torch.bfloat16, device_map=dev)
    vlm.config.use_cache = False
    for p in vlm.parameters():
        p.requires_grad_(False)
    token_dim = tokens_mm(name, "test").shape[-1]
    proj = A.Projection(token_dim, 4096).to(dev, torch.float32) if name != "rgb_native" else None
    llm = vlm
    if use_lora:
        from peft import LoraConfig, get_peft_model
        llm = get_peft_model(vlm, LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=r".*language_model.*\.(q_proj|v_proj|o_proj|gate_proj)"))
    lora_params = [p for p in llm.parameters() if p.requires_grad]
    trainable = (list(proj.parameters()) if proj is not None else []) + lora_params
    if rank == 0:
        print(f"  token_dim={token_dim} projection={proj is not None} lora tensors={len(lora_params)} "
              f"trainable={sum(p.numel() for p in trainable) / 1e6:.1f}M", flush=True)

    ckpt, final = out_dir / "ckpt.pt", out_dir / "final.pt"
    B = args.batch_size
    steps_per_epoch = (len(train) // world) // B
    total = steps_per_epoch * args.epochs
    train_info = {"questions": len(train), "steps": total, "global_batch": B * world}
    if not args.eval_only and not final.exists():
        groups = []
        if proj is not None:
            groups.append({"params": list(proj.parameters()), "lr": args.proj_lr})
        if lora_params:
            groups.append({"params": lora_params, "lr": args.lora_lr})
        opt = torch.optim.AdamW(groups, weight_decay=0.01)

        def lr_lambda(s):
            if s < args.warmup:
                return (s + 1) / args.warmup
            prog = min(1.0, (s - args.warmup) / max(1, total - args.warmup))
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        step = 0
        if ckpt.exists():
            st = load_weights(ckpt, proj, llm)
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            step = st["step"]
            if rank == 0:
                print(f"  resumed at step {step}/{total}", flush=True)
        llm.train()
        ds = QA(train, name, "train")
        t0, s0, run = time.time(), step, 0.0
        while step < total:
            epoch, start = divmod(step, steps_per_epoch)
            batches, _ = rank_batches(len(train), epoch, rank, world, B, start)
            dl = DataLoader(ds, batch_sampler=batches, collate_fn=TrainCollate(tok), num_workers=8,
                            pin_memory=True, prefetch_factor=4)
            for vt, ids, lab, am in dl:
                loss = train_loss(llm, proj, vt, ids, lab, am, dev)
                loss.backward()
                allreduce_grads(trainable, world)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                run = 0.98 * run + 0.02 * loss.item() if step > s0 + 1 else loss.item()
                if rank == 0 and step % 200 == 0:
                    rate = (time.time() - t0) / (step - s0)
                    print(f"  step {step}/{total}  loss {run:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                          f"{rate:.3f}s/step  ETA {(total - step) * rate / 3600:.1f}h", flush=True)
                if step % args.ckpt_every == 0 and rank == 0:
                    save_ckpt(ckpt, step, proj, llm, opt, sched)
                if step >= total:
                    break
        train_info["train_hours"] = (time.time() - t0) / 3600
        train_info["final_loss"] = run
        if rank == 0:
            save_ckpt(final, step, proj, llm, None, None)
        dist.barrier()
    if final.exists() and (proj is not None or lora_params):
        load_weights(final, proj, llm)

    evaluate(llm, proj, tok, test, name, rank, world, dev, out_dir, args)
    dist.barrier()
    if rank == 0:
        aggregate(out_dir, world, args.arm, train_info)
        print("ARM_DONE", args.arm, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
