"""Stage II: multi-modal pre-training on SSL4EO-S12 with MAE + Latent MTP + alignment-token ITC.

Defaults reproduce the released model (4 GPUs x 512 images, 50 epochs, encoder frozen
while the decoders warm up):

    torchrun --nproc_per_node=4 pretrain/stage2_multimodal.py \
        --data_path /data/ssl4eo-s12/train/shards \
        --stage1_weights runs/stage1/encoder.pth \
        --output_dir runs/stage2

The training shards must contain Sentinel-2 bands plus pre-computed Qwen3-Embedding-0.6B
sentence embeddings (see data_prep/). Outputs (in --output_dir): latest.pth (resumable),
loss_history.csv, loss_curve.png, spext_vitb8_s2.safetensors (encoder + alignment head) and
spext_vitb8_s2_pretrain.safetensors (all pre-training weights).

Ablations used in the paper:
  --no_rbf / --no_spectral_modulation     architectural components
  --rbf_sigma 40|80|120                   RBF bandwidth sensitivity
  --alpha_mae/--beta_mtp/--gamma_itc      objective ablation and loss weighting
  --itc_on pooled_patches                 coupled ITC (applied to the dense patch stream)
  --caption_noise swap|dropout            robustness to caption noise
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
from spext.data import build_pretrain_dataset, collate_with_captions  # noqa: E402
from spext.model import VIT_CONFIGS, SPEXTPretrainModel  # noqa: E402
from spext.pretrained import export_release_weights  # noqa: E402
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
    p = argparse.ArgumentParser(description="SPEXT Stage II: multi-modal pre-training on SSL4EO-S12")
    p.add_argument("--data_path", required=True, help="Directory of SSL4EO-S12 training shards (*.lmdb)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--stage1_weights", default=None, help="Stage I encoder weights; omit to train from scratch")
    p.add_argument("--model_size", default="vit_base", choices=list(VIT_CONFIGS))
    p.add_argument("--img_size", type=int, default=128)
    p.add_argument("--patch_size", type=int, default=8)

    p.add_argument("--batch_size", type=int, default=512, help="Per GPU")
    p.add_argument("--accum_steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=50, help="Length of the LR schedule")
    p.add_argument("--stop_epoch", type=int, default=None, help="Stop early (for chunked jobs); default: --epochs")
    p.add_argument("--warmup_epochs", type=int, default=5,
                   help="LR warm-up length; the encoder is also frozen for epochs < warmup_epochs")
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--mask_ratio", type=float, default=0.9, help="Visual masking ratio")
    p.add_argument("--mask_ratio_mtp", type=float, default=0.5, help="Sentence masking ratio")
    p.add_argument("--alpha_mae", type=float, default=0.4)
    p.add_argument("--beta_mtp", type=float, default=0.3)
    p.add_argument("--gamma_itc", type=float, default=0.3)
    p.add_argument("--norm_pix_loss", action="store_true")

    p.add_argument("--rbf_sigma", type=float, default=80.0, help="RBF bandwidth in nm")
    p.add_argument("--no_rbf", action="store_true")
    p.add_argument("--no_spectral_modulation", action="store_true")
    p.add_argument("--itc_on", default="alignment_token", choices=["alignment_token", "pooled_patches"])
    p.add_argument("--mtp_global", action="store_true",
                   help="MTP decoder attends to one mean-pooled visual token instead of the patch sequence")
    p.add_argument("--rgb_only", action="store_true",
                   help="Hold all non-RGB bands at their dataset mean (tests the value of the extra bands)")
    p.add_argument("--text_mode", default="caption_metadata", choices=["caption_metadata", "caption_only", "metadata_only"])
    p.add_argument("--caption_noise", default=None, choices=["swap", "dropout"])
    p.add_argument("--noise_ratio", type=float, default=0.0, help="Fraction of each batch to corrupt")
    return p.parse_args()


def apply_text_mode(caps, cap_lengths, addr, combined_emb, mode):
    """Text-supervision ablation: drop the geographic anchor or the captions."""
    if mode == "caption_only":
        addr = torch.zeros_like(addr)
        if caps.size(1) > 0 and cap_lengths.sum() > 0:
            valid = torch.arange(caps.size(1), device=caps.device).unsqueeze(0) < cap_lengths.unsqueeze(1)
            combined_emb = (caps * valid.unsqueeze(-1)).sum(1) / cap_lengths.clamp(min=1).unsqueeze(1).float()
    elif mode == "metadata_only":
        caps = torch.zeros_like(caps)
        cap_lengths = torch.zeros_like(cap_lengths)
        combined_emb = addr.clone()
    return caps, cap_lengths, addr, combined_emb


def apply_caption_noise(caps, cap_lengths, addr, combined_emb, kind, ratio):
    """Corrupts ``ratio`` of the batch: ``swap`` copies another sample's text, ``dropout`` removes it."""
    B = caps.size(0)
    n = int(B * ratio)
    if kind is None or n == 0:
        return caps, cap_lengths, addr, combined_emb
    idx = torch.randperm(B, device=caps.device)[:n]
    if kind == "swap":
        donor = torch.randperm(B, device=caps.device)[:n]
        same = idx == donor
        donor[same] = (donor[same] + 1) % B
        caps[idx] = caps[donor].clone()
        cap_lengths[idx] = cap_lengths[donor].clone()
        addr[idx] = addr[donor].clone()
        combined_emb[idx] = combined_emb[donor].clone()
    else:
        caps[idx] = 0.0
        cap_lengths[idx] = 0
        addr[idx] = 0.0
        combined_emb[idx] = 0.0
    return caps, cap_lengths, addr, combined_emb


def main():
    args = get_args()
    seed_everything(args.seed)
    raise_open_file_limit()
    torch.backends.cudnn.benchmark = True

    rank, local_rank, device = init_distributed()
    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Config] {vars(args)}")

    dataset = build_pretrain_dataset("ssl4eo", args.data_path, args.img_size, is_train=True, rgb_only=args.rgb_only)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=DistributedSampler(dataset, shuffle=True),
        collate_fn=collate_with_captions,
        num_workers=args.num_workers,
        prefetch_factor=2,
        persistent_workers=True,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    model = SPEXTPretrainModel(
        img_size=args.img_size,
        patch_size=args.patch_size,
        model_size=args.model_size,
        alpha_mae=args.alpha_mae,
        beta_mtp=args.beta_mtp,
        gamma_itc=args.gamma_itc,
        mask_ratio=args.mask_ratio,
        mask_ratio_mtp=args.mask_ratio_mtp,
        norm_pix_loss=args.norm_pix_loss,
        rbf_sigma=args.rbf_sigma,
        no_rbf=args.no_rbf,
        no_spectral_modulation=args.no_spectral_modulation,
        itc_on=args.itc_on,
        mtp_global=args.mtp_global,
    )
    if args.stage1_weights:
        model.encoder.load_stage1_weights(args.stage1_weights, verbose=rank == 0)
    model.to(device)
    # Some batches skip graph branches (e.g. samples without captions), so unused-parameter
    # detection must stay on to avoid reducer deadlocks.
    ddp = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None,
              find_unused_parameters=True, broadcast_buffers=False)

    optimizer = AdamW(ddp.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=device.type == "cuda")
    use_amp = device.type == "cuda"
    scaler = amp.GradScaler(device.type, enabled=use_amp)
    steps_per_epoch = len(loader)
    scheduler = CosineWithWarmup(optimizer, args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch,
                                 args.lr, initial_step=1)

    ckpt_path = out_dir / "latest.pth"
    start_epoch = resume_checkpoint(ckpt_path, model, optimizer, scaler, scheduler, device)
    stop_epoch = args.stop_epoch or args.epochs

    for epoch in range(start_epoch, stop_epoch + 1):
        loader.sampler.set_epoch(epoch)
        ddp.train()
        model.set_encoder_frozen(epoch < args.warmup_epochs)
        if rank == 0 and epoch == args.warmup_epochs:
            print(f"[epoch {epoch}] encoder unfrozen")

        t0 = time.time()
        sums = {"total": 0.0, "mae": 0.0, "mtp": 0.0, "itc": 0.0}
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, start=1):
            imgs = batch["bands"].to(device, non_blocking=True)
            caps = batch["captions"].to(device, non_blocking=True)
            cap_lengths = batch["cap_lengths"].to(device, non_blocking=True)
            addr = batch["address"].to(device, non_blocking=True)
            combined = batch["combined_emb"].to(device, non_blocking=True)
            caps, cap_lengths, addr, combined = apply_text_mode(caps, cap_lengths, addr, combined, args.text_mode)
            caps, cap_lengths, addr, combined = apply_caption_noise(
                caps, cap_lengths, addr, combined, args.caption_noise, args.noise_ratio)

            with amp.autocast(device.type, enabled=use_amp):
                out = ddp(imgs, caps, cap_lengths, addr, combined)
                loss = out["total"] / args.accum_steps
            scaler.scale(loss).backward()

            if step % args.accum_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(ddp.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            for k in sums:
                sums[k] += out[k].item()
            if rank == 0 and (step % 20 == 0 or step == steps_per_epoch):
                avg = " | ".join(f"{k} {v / step:.4f}" for k, v in sums.items())
                print(f"[epoch {epoch}] step {step}/{steps_per_epoch} | {avg} | lr {scheduler.get_lr():.2e}", flush=True)

        if rank == 0:
            avg = {k: v / steps_per_epoch for k, v in sums.items()}
            append_history(out_dir / "loss_history.csv", {"epoch": epoch, **avg})
            save_checkpoint(ckpt_path, epoch, model, optimizer, scaler, scheduler)
            print(f"[epoch {epoch}] done in {(time.time() - t0) / 60:.1f} min | "
                  + " | ".join(f"{k} {v:.4f}" for k, v in avg.items()))

    if rank == 0:
        plot_history(out_dir / "loss_history.csv", out_dir / "loss_curve.png")
        if args.itc_on == "alignment_token":
            for path in export_release_weights(model.state_dict(), out_dir, metadata={"epochs": stop_epoch}):
                print(f"Exported {path}")
        else:
            torch.save(model.encoder.state_dict(), out_dir / "encoder.pth")
    dist.destroy_process_group()


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn", force=True)
    main()
