"""
Sparrow 154M pre-training: PyTorch DDP, bf16 autocast.

    torchrun --nproc_per_node=2 training/train.py             # 2-GPU setup used for the release
    torchrun --nproc_per_node=2 training/train.py --resume    # resume from <ckpt_dir>/latest.pt
    python training/train.py --smoke                          # 30-step CPU/MPS smoke test (tiny model, synthetic data)

Provenance: the model code in sparrow/ is the exact version that produced the released
checkpoint (2x H200). The H200 copy of this training script was not preserved; this file
is the surviving 2x A100 version of the same script, with gradient accumulation (DDP
no_sync, loss divided by the number of micro-batches) restored as documented in the A100
run log, and a single-process mode added for smoke tests. Hyperparameters live in
sparrow/config.py and match the H200 run: 2 GPUs x 16 sequences x 2 micro-batches x 1,024
tokens = 65,536 tokens per optimizer step.

Stability machinery (each item was added after a failure; see docs/TRAINING_JOURNEY.md):
  - EMA spike gate: skip the update if loss > 1.15 x EMA
  - Adam state reset after 3 consecutive spikes; checkpoint rollback after 50
  - NaN/Inf hard guard, synchronised across ranks
  - eta (TTT inner learning rate) gradient scaled by 0.1. This was meant as a 10x slower
    learning rate, but Adam normalises gradient scale away, so it mostly acts as a 10x
    larger epsilon for eta. Use a separate parameter group with its own lr to really slow it.
  - atomic checkpoint writes (tmp file + os.replace)
"""
import argparse
import contextlib
import json
import math
import os
import sys
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sparrow.config import TTTRetNetConfig  # noqa: E402
from sparrow.model import TTTRetNet  # noqa: E402
from data import get_batch  # noqa: E402


# ── checkpoint helpers ────────────────────────────────────────────────────────

def save_checkpoint(ckpt_dir, model, optimizer, step, val_loss, tag):
    """Atomic save: write to .tmp then os.replace, so a crash never leaves a partial file."""
    os.makedirs(ckpt_dir, exist_ok=True)
    path, tmp_path = os.path.join(ckpt_dir, f"{tag}.pt"), os.path.join(ckpt_dir, f"{tag}.tmp.pt")
    torch.save({"step": step, "val_loss": val_loss,
                "model": model.state_dict(), "optimizer": optimizer.state_dict()}, tmp_path)
    os.replace(tmp_path, path)
    json_path = os.path.join(ckpt_dir, f"{tag}.json")
    with open(json_path + ".tmp", "w") as f:
        json.dump({"step": step, "val_loss": val_loss}, f)
    os.replace(json_path + ".tmp", json_path)


def load_checkpoint(ckpt_dir, model, optimizer, tag="latest", device="cpu"):
    """Returns (step, val_loss) or (None, None) if not found."""
    path = os.path.join(ckpt_dir, f"{tag}.pt")
    if not os.path.exists(path):
        return None, None
    ckpt = torch.load(path, map_location=device, weights_only=False)
    # _cached_D is a recomputed cache; older checkpoints stored it, so filter it out
    state = {k: v for k, v in ckpt["model"].items() if "_cached_D" not in k}
    model.load_state_dict(state, strict=True)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt.get("step", 0), ckpt.get("val_loss", float("inf"))


# ── schedule / gradients ──────────────────────────────────────────────────────

def get_lr(step, config):
    if step < config.warmup_steps:
        return config.max_lr * (step + 1) / config.warmup_steps
    if step >= config.max_steps:
        return config.min_lr
    t = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
    return config.min_lr + 0.5 * (1.0 + math.cos(math.pi * t)) * (config.max_lr - config.min_lr)


def scale_eta_grads_(model, scale=0.1):
    """Scale eta's gradient (called after backward). Kept as in the original run; see the
    module docstring for why this is not a true 10x slower learning rate under Adam."""
    for name, p in model.named_parameters():
        if name.endswith(".eta") and p.grad is not None:
            p.grad.mul_(scale)


def make_optimizer(model, config, lr):
    # eps=1e-6 (not 1e-8): prevents cold second-moment amplification after skipped steps
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                             weight_decay=config.weight_decay, eps=1e-6)


def all_reduce_mean(x, distributed):
    if distributed:
        dist.all_reduce(x, op=dist.ReduceOp.AVG)
    return x


# ── evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, config, device, rank, world_size, autocast, distributed, n_batches=20):
    model.eval()
    total = torch.tensor(0.0, device=device)
    for _ in range(n_batches):
        x, y = get_batch("val", config, device, rank, world_size)
        with autocast():
            _, loss = model(x, targets=y, mode="parallel")
        total += loss.detach()
    all_reduce_mean(total, distributed)
    model.train()
    return (total / n_batches).item()


# ── smoke-test setup ──────────────────────────────────────────────────────────

def smoke_config(tmp):
    """Tiny model + synthetic token files with learnable structure."""
    cfg = TTTRetNetConfig(vocab_size=1024, d_model=64, n_layers=2, n_heads=2, d_head=32,
                          d_ffn=128, max_seq_len=128, batch_size=4, grad_accum_steps=2,
                          max_lr=1e-3, min_lr=1e-4, warmup_steps=5, max_steps=30,
                          dtype=torch.float32)
    rng = np.random.default_rng(0)
    mix = []
    for name, w in [("a", 0.5), ("b", 0.5)]:
        base = rng.integers(0, 1024, size=4096, dtype=np.uint16)
        tokens = np.tile(base, 30)  # repeated text: loss must go down quickly
        tokens[:len(base) * 25].tofile(os.path.join(tmp, f"{name}_train.bin"))
        tokens[len(base) * 25:].tofile(os.path.join(tmp, f"{name}_val.bin"))
        mix.append((os.path.join(tmp, f"{name}.bin"), w))
    cfg.data_mix = mix
    return cfg


# ── training loop ─────────────────────────────────────────────────────────────

def train(args):
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        dist.init_process_group(backend="nccl")
        rank, world_size = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_master = rank == 0

    torch.manual_seed(42 + rank)
    np.random.seed(42 + rank)

    tmp = tempfile.mkdtemp(prefix="sparrow_smoke_") if args.smoke else None
    config = smoke_config(tmp) if args.smoke else TTTRetNetConfig()
    if args.max_steps:
        config.max_steps = args.max_steps
    ckpt_dir = os.path.join(tmp, "ckpt") if args.smoke else args.ckpt_dir
    eval_every = 10 if args.smoke else 250
    milestone_every = 20 if args.smoke else 2000

    def autocast():
        if device.type == "cuda" and config.dtype != torch.float32:
            return torch.amp.autocast("cuda", dtype=config.dtype)
        return contextlib.nullcontext()

    raw_model = TTTRetNet(config, verbose=is_master).to(device)
    # Only the TTT inner update is torch.compile'd (inside sparrow/ttt.py, CUDA only).
    # Compiling the whole model on top of it crashed the tracer on PyTorch 2.4.
    model = DDP(raw_model, device_ids=[local_rank]) if distributed else raw_model
    optimizer = make_optimizer(model, config, config.max_lr)

    start_step, best_val_loss, resume_val = 0, float("inf"), None
    if args.resume:
        step, val_loss = load_checkpoint(ckpt_dir, raw_model, optimizer, "latest", device)
        if step is not None:
            start_step, resume_val = step + 1, val_loss
            best_meta = os.path.join(ckpt_dir, "best.json")
            best_val_loss = (json.load(open(best_meta)).get("val_loss", val_loss)
                             if os.path.exists(best_meta) else val_loss)
            if is_master:
                print(f"  Resuming from step {start_step} (best_val_loss={best_val_loss:.4f})")

    loss_ema = resume_val          # None on a fresh start: the first batch seeds it
    skipped_steps = consecutive_spikes = reset_cooldown = 0
    accum = config.grad_accum_steps
    tokens_per_step = config.batch_size * world_size * accum * config.max_seq_len

    if is_master:
        print(f"\nTraining: {config.max_steps} steps | {tokens_per_step:,} tokens/step "
              f"({config.batch_size} seq x {accum} micro-batches x {world_size} GPU(s)) | "
              f"dtype {config.dtype} | device {device}")
        print(f"{'Step':>7} | {'Train Loss':>10} | {'Val Loss':>10} | {'LR':>10} | "
              f"{'Tok/s':>8} | {'GradNorm':>9}")
        print("-" * 72)

    model.train()
    for step in range(start_step, config.max_steps):
        t0 = time.time()
        lr = get_lr(step, config)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # ── forward + backward over micro-batches (gradient sync on the last only)
        loss_sum = torch.tensor(0.0, device=device)
        for micro in range(accum):
            sync = (micro == accum - 1) or not distributed
            ctx = contextlib.nullcontext() if sync else model.no_sync()
            with ctx:
                x, y = get_batch("train", config, device, rank, world_size)
                with autocast():
                    _, loss = model(x, targets=y, mode="parallel")
                (loss / accum).backward()
            loss_sum += loss.detach()
        avg_loss = all_reduce_mean(loss_sum / accum, distributed).item()

        # ── gate 0: NaN/Inf hard guard
        if not math.isfinite(avg_loss):
            skipped_steps += 1
            if is_master:
                print(f"{step:>7} | {'NaN/Inf':>10} | {'-':>10} | {lr:>10.2e} |  SKIPPED")
            optimizer.zero_grad(set_to_none=True)
            continue

        # ── gate 1: EMA spike detection
        if loss_ema is None:
            loss_ema = avg_loss
        is_spike = (avg_loss > loss_ema * config.ema_spike_ratio) and (step > 100)

        if is_spike:
            skipped_steps += 1
            consecutive_spikes += 1
            if reset_cooldown > 0:
                reset_cooldown -= 1
            optimizer.zero_grad(set_to_none=True)

            if consecutive_spikes >= config.death_loop_threshold:
                # death loop: roll back to the last checkpoint with a fresh optimizer
                _step, _val = load_checkpoint(ckpt_dir, raw_model, None, "latest", device)
                loss_ema = _val if _val is not None else loss_ema
                consecutive_spikes, reset_cooldown = 0, 500
                optimizer = make_optimizer(model, config, lr)
                if is_master:
                    print(f"  DEATH LOOP at step {step}: restored step {_step}, "
                          f"EMA reset to {loss_ema:.4f}")
                continue

            if consecutive_spikes >= config.consec_spike_reset and reset_cooldown == 0:
                optimizer = make_optimizer(model, config, lr)  # wipe Adam m1/m2
                consecutive_spikes, reset_cooldown = 0, config.spike_reset_cooldown
                if is_master:
                    print(f"       Adam reset after {config.consec_spike_reset} spikes at step {step}")

            if is_master and step % 10 == 0:
                print(f"{step:>7} | {avg_loss:>10.4f} | {'-':>10} | {lr:>10.2e} |  "
                      f"SPIKE (>{loss_ema * config.ema_spike_ratio:.3f}) skipped={skipped_steps}")
            continue

        # ── clean step: update
        consecutive_spikes = 0
        if reset_cooldown > 0:
            reset_cooldown -= 1
        scale_eta_grads_(model, scale=0.1)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip).item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss_ema = 0.98 * loss_ema + 0.02 * avg_loss
        tok_per_s = tokens_per_step / (time.time() - t0)

        val_loss_str = f"{'-':>10}"
        if step % eval_every == 0:
            val_loss = evaluate(model, config, device, rank, world_size, autocast, distributed)
            val_loss_str = f"{val_loss:>10.4f}"
            if is_master:
                save_checkpoint(ckpt_dir, raw_model, optimizer, step, val_loss, "latest")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(ckpt_dir, raw_model, optimizer, step, val_loss, "best")

        if is_master and step % 10 == 0:
            print(f"{step:>7} | {avg_loss:>10.4f} | {val_loss_str} | {lr:>10.2e} | "
                  f"{tok_per_s:>8.0f} | {grad_norm:>9.2f}")

        if step % milestone_every == 0 and step > 0 and is_master:
            save_checkpoint(ckpt_dir, raw_model, optimizer, step, best_val_loss, f"step_{step:06d}")

    if args.smoke and is_master:
        # resume path must load cleanly
        fresh = TTTRetNet(config).to(device)
        s, v = load_checkpoint(ckpt_dir, fresh, None, "latest", device)
        print(f"\nsmoke test OK: final EMA loss {loss_ema:.3f}, best val {best_val_loss:.3f}, "
              f"reloaded step {s}, skipped {skipped_steps}")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="resume from <ckpt_dir>/latest.pt")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny model on synthetic data, single process, ~30 steps")
    train(ap.parse_args())
