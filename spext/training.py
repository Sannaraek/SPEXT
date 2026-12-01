"""Shared utilities for the pre-training scripts."""

from __future__ import annotations

import csv
import datetime
import math
import os
import random
import resource
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def raise_open_file_limit():
    """Many LMDB shards x DataLoader workers can exceed the default file-descriptor limit."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(65535, hard), hard))
    except ValueError:
        pass


def init_distributed(timeout_minutes: int = 15):
    """Initialises the process group from torchrun environment variables (NCCL on GPU,
    gloo on CPU for debugging). Returns (rank, local_rank, device)."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    timeout = datetime.timedelta(minutes=timeout_minutes)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl", init_method="env://", device_id=device, timeout=timeout)
    else:
        device = torch.device("cpu")
        dist.init_process_group(backend="gloo", init_method="env://", timeout=timeout)
    return dist.get_rank(), local_rank, device


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


class CosineWithWarmup:
    """Per-step linear warm-up followed by cosine decay to zero."""

    def __init__(self, optimizer, total_steps: int, warmup_steps: int, base_lr: float, initial_step: int = 0):
        self.optimizer = optimizer
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.base_lr = base_lr
        self.step_num = 0
        self.step(initial_step)

    def lr_at(self, step: int) -> float:
        if step <= self.warmup_steps:
            return self.base_lr * step / max(1, self.warmup_steps)
        t = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        return 0.5 * self.base_lr * (1 + math.cos(math.pi * t))

    def step(self, n: int = 1):
        self.step_num += n
        lr = self.lr_at(self.step_num)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


def save_checkpoint(path: Path, epoch: int, model, optimizer, scaler, scheduler):
    """Atomically writes a resumable checkpoint (rank 0 only)."""
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "scheduler_step": scheduler.step_num,
        },
        tmp,
    )
    os.replace(tmp, path)


def resume_checkpoint(path: Path, model, optimizer, scaler, scheduler, device) -> int:
    """Loads ``path`` on every rank if it exists. Returns the epoch to start from."""
    exists = torch.tensor(int(path.exists()), device=device)
    if dist.is_initialized():
        dist.broadcast(exists, src=0)
    if not exists.item():
        return 1
    if dist.is_initialized():
        dist.barrier()
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    scheduler.step_num = ckpt["scheduler_step"]
    scheduler.step(0)
    if is_main_process():
        print(f"[Resume] {path}: continuing from epoch {ckpt['epoch'] + 1}")
    return ckpt["epoch"] + 1


def append_history(path: Path, row: dict):
    exists = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def plot_history(csv_path: Path, out_path: Path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    epochs = [int(r["epoch"]) for r in rows]
    plt.figure(figsize=(8, 5))
    for key in rows[0]:
        if key != "epoch":
            plt.plot(epochs, [float(r[key]) for r in rows], label=key, linestyle="-" if key == "total" else "--")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
