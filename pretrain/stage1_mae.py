"""Stage I: spectral warm-up with pure masked-image modelling on fMoW-Sentinel.

Defaults reproduce the run behind the released weights (4 GPUs, 512 images/GPU):

    torchrun --nproc_per_node=4 pretrain/stage1_mae.py \
        --data_path /data/fmow-sentinel/lmdb_train --output_dir runs/stage1

Outputs (in --output_dir): latest.pth (resumable), loss_history.csv, loss_curve.png,
and encoder.pth (encoder weights used to initialise Stage II).
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.amp as amp
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spext.data import build_pretrain_dataset  # noqa: E402
from spext.model import VIT_CONFIGS, SPEXTEncoder, SPEXTMaskedAutoencoder  # noqa: E402
from spext.training import (  # noqa: E402
    CosineWithWarmup,
    append_history,
    init_distributed,
    plot_history,
    raise_open_file_limit,
    resume_checkpoint,
    save_checkpoint,
    seed_everything,
)


def get_args():
    p = argparse.ArgumentParser(description="SPEXT Stage I: MAE pre-training on fMoW-Sentinel")
    p.add_argument("--data_path", required=True, help="fMoW-Sentinel LMDB file or directory of *.lmdb shards")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_size", default="vit_base", choices=list(VIT_CONFIGS))
    p.add_argument("--img_size", type=int, default=96)
    p.add_argument("--patch_size", type=int, default=8)
    p.add_argument("--mask_ratio", type=float, default=0.75,
                   help="The released weights used 0.75 (the original launcher passed 0.9, but the "
                        "research script never forwarded it to the model).")
    p.add_argument("--band_drop", type=float, default=0.3, help="Spectral-group dropout probability")
    p.add_argument("--decoder_depth", type=int, default=8)
    p.add_argument("--legacy_token_order", action=argparse.BooleanOptionalAction, default=True,
                   help="Reproduce the decoder token placement of the original Stage I run "
                        "(see SPEXTMaskedAutoencoder). Use --no-legacy_token_order for standard MAE.")
    p.add_argument("--batch_size", type=int, default=512, help="Per GPU")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=100, help="Length of the LR schedule")
    p.add_argument("--stop_epoch", type=int, default=None, help="Stop early (for chunked jobs); default: --epochs")
    p.add_argument("--warmup_epochs", type=int, default=10)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = get_args()
    seed_everything(args.seed)
    raise_open_file_limit()
    torch.set_float32_matmul_precision("medium")
    torch.backends.cudnn.benchmark = True

    rank, local_rank, device = init_distributed()
    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_pretrain_dataset("fmow", args.data_path, args.img_size, is_train=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=DistributedSampler(dataset, shuffle=True),
        num_workers=args.num_workers,
        persistent_workers=True,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    encoder = SPEXTEncoder(img_size=args.img_size, patch_size=args.patch_size, with_alignment_head=False,
                           **VIT_CONFIGS[args.model_size])
    model = SPEXTMaskedAutoencoder(encoder, decoder_depth=args.decoder_depth, band_drop=args.band_drop,
                                   legacy_token_order=args.legacy_token_order).to(device)
    ddp = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    optimizer = AdamW(ddp.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=device.type == "cuda")
    use_amp = device.type == "cuda"
    scaler = amp.GradScaler(device.type, enabled=use_amp)
    steps_per_epoch = len(loader)
    scheduler = CosineWithWarmup(optimizer, args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch, args.lr)

    ckpt_path = out_dir / "latest.pth"
    start_epoch = resume_checkpoint(ckpt_path, model, optimizer, scaler, scheduler, device)
    stop_epoch = args.stop_epoch or args.epochs

    for epoch in range(start_epoch, stop_epoch + 1):
        loader.sampler.set_epoch(epoch)
        ddp.train()
        t0, running = time.time(), 0.0
        for step, imgs in enumerate(loader, start=1):
            imgs = imgs.to(device, non_blocking=True)
            with amp.autocast(device.type, enabled=use_amp):
                loss = ddp(imgs, mask_ratio=args.mask_ratio)[0]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(ddp.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            running += loss.item()
            if rank == 0 and step % 20 == 0:
                print(f"[epoch {epoch}] step {step}/{steps_per_epoch} loss {running / step:.4f} "
                      f"lr {scheduler.get_lr():.2e}", flush=True)

        if rank == 0:
            append_history(out_dir / "loss_history.csv", {"epoch": epoch, "total": running / steps_per_epoch})
            save_checkpoint(ckpt_path, epoch, model, optimizer, scaler, scheduler)
            print(f"[epoch {epoch}] done in {(time.time() - t0) / 60:.1f} min, loss {running / steps_per_epoch:.4f}")
        dist.barrier()

    if rank == 0:
        plot_history(out_dir / "loss_history.csv", out_dir / "loss_curve.png")
        torch.save(model.encoder.state_dict(), out_dir / "encoder.pth")
        print(f"Saved Stage I encoder to {out_dir / 'encoder.pth'}")
    dist.destroy_process_group()


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn", force=True)
    main()
