import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import math
import time
import os
import sys
import json
import numpy as np

# Force unbuffered output for live monitoring
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)
sys.stderr = os.fdopen(sys.stderr.fileno(), 'w', buffering=1)

from config import TTTRetNetConfig
from model import TTTRetNet


CKPT_DIR = "checkpoints"


def loss_fn(model, x, y):
    _, loss = model(x, targets=y, mode='parallel')
    return loss


def get_lr(step, config):
    if step < config.warmup_steps:
        return config.max_lr * (step + 1) / config.warmup_steps
    if step >= config.max_steps:
        return config.min_lr
    decay_ratio = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.min_lr + coeff * (config.max_lr - config.min_lr)


def scale_eta_grads(grads, scale=0.1):
    """TTT eta learns 10x slower."""
    if isinstance(grads, dict):
        return {
            k: (v * scale if k == 'eta' and isinstance(v, mx.array)
                 else scale_eta_grads(v, scale))
            for k, v in grads.items()
        }
    elif isinstance(grads, list):
        return [scale_eta_grads(item, scale) for item in grads]
    return grads


def save_checkpoint(model, step, val_loss, tag):
    """Save model weights to checkpoints/<tag>.npz and write meta.json.
    Uses write-to-tmp + os.replace() to avoid macOS com.apple.macl lock on
    the existing file, which causes PermissionError on direct overwrite."""
    os.makedirs(CKPT_DIR, exist_ok=True)
    path     = os.path.join(CKPT_DIR, f"{tag}.npz")
    tmp_path = os.path.join(CKPT_DIR, f"{tag}.tmp.npz")
    weights  = dict(tree_flatten(model.parameters()))
    mx.savez(tmp_path, **weights)          # write to fresh unlocked file
    os.replace(tmp_path, path)             # atomic rename — bypasses macl lock
    # FIX (Bug 28): write JSON atomically via temp+rename, same as the .npz above.
    # Without this, a crash between .npz save and .json save leaves the checkpoint
    # inconsistent — weights exist but step/val_loss metadata is stale or missing.
    meta      = {"step": step, "val_loss": val_loss}
    json_path = os.path.join(CKPT_DIR, f"{tag}.json")
    tmp_json  = os.path.join(CKPT_DIR, f"{tag}.tmp.json")
    with open(tmp_json, "w") as f:
        json.dump(meta, f)
    os.replace(tmp_json, json_path)
    return path


def load_checkpoint(model, tag="latest"):
    """Load model weights from checkpoints/<tag>.npz. Returns (step, val_loss)."""
    path = os.path.join(CKPT_DIR, f"{tag}.npz")
    meta_path = os.path.join(CKPT_DIR, f"{tag}.json")
    if not os.path.exists(path):
        return None, None
    weights = mx.load(path)
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())
    step, val_loss = 0, float('inf')
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        step, val_loss = meta.get("step", 0), meta.get("val_loss", float('inf'))
    print(f"  Loaded {tag} checkpoint: step={step}, val_loss={val_loss:.4f}")
    return step, val_loss


def train(resume=False):
    config = TTTRetNetConfig()
    mx.random.seed(config.seed)

    model = TTTRetNet(config)
    mx.eval(model.parameters())

    start_step = 0
    best_val_loss = float('inf')
    resume_val_loss = None   # used to seed EMA on resume (avoids cold-EMA hot-start)

    if resume:
        step, val_loss = load_checkpoint(model, "latest")
        if step is not None:
            start_step = step + 1
            resume_val_loss = val_loss   # seed loss_ema with checkpoint val_loss
            # Initialise best_val_loss from best.json (overall best), not from
            # latest.json (which may be a worse-than-best checkpoint saved for
            # resume continuity).  Fall back to latest val_loss if best.json
            # doesn't exist yet.
            best_meta = os.path.join(CKPT_DIR, "best.json")
            if os.path.exists(best_meta):
                import json as _json
                with open(best_meta) as _f:
                    best_val_loss = _json.load(_f).get("val_loss", val_loss)
            else:
                best_val_loss = val_loss
            print(f"  Resuming from step {start_step}  (best_val_loss initialised to {best_val_loss:.4f})")

    optimizer = optim.AdamW(
        learning_rate=config.max_lr,
        weight_decay=config.weight_decay,
        betas=[0.9, 0.95],
        eps=1e-6    # Raised 1e-8→1e-6: prevents cold-m2 denominator amplification
                    # after spike-skipped steps.  Standard for float16 training.
    )

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    from data import get_batch

    os.makedirs(CKPT_DIR, exist_ok=True)
    print(f"Training: {config.max_steps} steps, "
          f"effective batch {config.batch_size * config.grad_accum_steps * config.max_seq_len} tokens")
    print(f"Dtype: {config.dtype}, Loss scale: {config.loss_scale}")
    print(f"Checkpoints → {CKPT_DIR}/")
    # Table header
    print()
    print(f"{'Step':>6} | {'Train Loss':>10} | {'Val Loss':>10} | {'LR':>12} | {'Tok/s':>7} | {'GradNorm':>9}")
    print("-" * 72)

    # Spike detection: EMA of training loss (τ=50 steps)
    # Seed EMA from checkpoint val_loss on resume — prevents "cold EMA" problem where
    # loss_ema initialises from the first batch (which may itself be a spike if weights
    # are in a degraded state, making the gate useless for the first ~50 steps).
    loss_ema = resume_val_loss   # None on fresh start → first batch seeds it
    skipped_steps = 0   # loss-spike skips (Gate 1) + NaN/Inf skips (Gate 0)
    consecutive_spikes = 0          # tracks consecutive loss-spike skips
    reset_cooldown = 0              # steps remaining before another reset is allowed
    CONSEC_SPIKE_RESET_THRESHOLD = 3  # reset Adam state after this many consecutive spikes
    RESET_COOLDOWN_STEPS = 50       # min steps between resets — prevents reset loop in full storm
    DEATH_LOOP_THRESHOLD = 50       # consecutive spikes before emergency weight rollback

    for step in range(start_step, config.max_steps):
        t0 = time.time()

        lr = get_lr(step, config)
        optimizer.learning_rate = mx.array(lr)

        # ---- Gradient accumulation: NO mx.eval inside! ----
        accumulated_grads = None
        accumulated_loss = mx.array(0.0)

        for micro in range(config.grad_accum_steps):
            x, y = get_batch('train', config)
            loss, grads = loss_and_grad_fn(model, x, y)

            if accumulated_grads is None:
                accumulated_grads = grads
            else:
                accumulated_grads = tree_map(lambda a, b: a + b, accumulated_grads, grads)
            accumulated_loss = accumulated_loss + loss

        # ---- Build full graph lazily: scale + norm + clip (NO eval yet) ----
        # Everything below stays lazy — added to the same GPU graph as the
        # forward+backward passes above.  One big mx.eval fires the whole thing.

        # 1. Average over accumulation steps
        accumulated_grads = tree_map(lambda g: g / config.grad_accum_steps, accumulated_grads)

        # 2. Scale TTT eta grads 10x slower (lazy tree walk — no GPU work yet)
        accumulated_grads = scale_eta_grads(accumulated_grads, scale=0.1)

        # 3. Squared L2 norm IN GRAPH — single fused reduction on GPU (no .item()!)
        #    Replaces the old loop: sum(mx.sum(mx.square(g)).item() for ...) × 267 tensors
        _norm_sq = mx.array(0.0)
        for _, g in tree_flatten(accumulated_grads):
            _norm_sq = _norm_sq + mx.sum(mx.square(g))

        # 4. Clip coefficient in graph — mx.minimum avoids if/else Python branch
        _clip_coeff = mx.minimum(config.grad_clip / (mx.sqrt(_norm_sq) + 1e-6), mx.array(1.0))

        # 5. Apply clip in graph
        accumulated_grads = tree_map(lambda g: g * _clip_coeff, accumulated_grads)

        # ---- SINGLE eval: GPU runs forward+backward+scale+norm+clip in one burst ----
        mx.eval(accumulated_loss, accumulated_grads, _norm_sq)

        # Read only 2 scalars (was 267+ .item() calls)
        avg_loss = (accumulated_loss / config.grad_accum_steps).item()
        grad_norm = math.sqrt(_norm_sq.item())   # pre-clip norm for spike detection
        dt = time.time() - t0
        tok_per_sec = (config.batch_size * config.max_seq_len * config.grad_accum_steps) / dt

        # ---- NaN/Inf hard guard (Gate 0) ----
        # IEEE 754: NaN > threshold == False, so NaN BYPASSES both EMA and GradNorm gates.
        # This gate catches any NaN/Inf BEFORE they poison model weights.
        # Root cause of prior collapse: float16 Adam m2→0 at LR≈8.6e-5 → g/√m2 = NaN
        if not math.isfinite(avg_loss) or not math.isfinite(grad_norm):
            skipped_steps += 1
            nan_src = "loss" if not math.isfinite(avg_loss) else "grad_norm"
            print(f"{step:>6} | {'    NaN   ':>10} | {'    -     '} | {lr:>12.8f} | {tok_per_sec:>7.0f} | {'      NaN':>9}"
                  f"  ✗ NaN/Inf in {nan_src} — step SKIPPED, weights preserved")
            # Do NOT update model or EMA — preserve last clean state
            continue

        # ---- Spike detection: ONE gate only ----
        # Gate 2 (GradNorm ceiling) REMOVED permanently.
        #
        # Rationale: grad_clip=1.0 already bounds every applied gradient to norm ≤ 1.0
        # regardless of the pre-clip norm.  The norm gate was therefore redundant for
        # magnitude protection.  Its only effect was skipping valid descent-direction
        # steps, causing two failure modes:
        #   (a) "Frozen training": 100% norm-spike rate → model never updates → stuck.
        #   (b) Progressive NaN: rescue mechanism (0.1× steps from high-curvature
        #       batches) accumulated directional bias → float16 overflow escalation
        #       from ~1% NaN/1k steps at step 58k to ~90% NaN/1k steps at step 63k.
        #
        # With the T=1024 reductions in retention and TTT now cast to float32, NaN from
        # float16 overflow is eliminated.  Gate 0 (NaN/Inf) handles any residual cases.
        # Gate 1 (loss ratio) handles genuinely bad data batches.
        # grad_clip=1.0 handles magnitude.  Nothing else is needed.
        #
        # Gate 1 — EMA-relative: skip genuinely anomalous loss batches only.
        # Ratio 1.15 (tightened from 1.25): the prior storm was triggered by a
        # loss/EMA ratio of 1.205 slipping through and corrupting weights.  1.15
        # blocks anything more than 15% above EMA — still wide enough for normal
        # variance (σ≈0.15 at this stage), strict enough to stop 1.2× outliers.
        EMA_SPIKE_RATIO = 1.15
        if loss_ema is None:
            loss_ema = avg_loss
        spike = (avg_loss > loss_ema * EMA_SPIKE_RATIO) and (step > 50)
        if spike:
            # Loss spike: bad data sample — skip, don't corrupt model.
            skipped_steps += 1
            consecutive_spikes += 1
            if reset_cooldown > 0:
                reset_cooldown -= 1

            # ---- Emergency death-loop escape ----
            # If we've skipped DEATH_LOOP_THRESHOLD consecutive steps the weights
            # are likely corrupted past what Adam reset can fix.  Roll back to the
            # last clean checkpoint, reinitialise EMA, and continue.
            if consecutive_spikes >= DEATH_LOOP_THRESHOLD:
                print(f"\n  ☠  DEATH LOOP: {consecutive_spikes} consecutive spikes at step {step}")
                print(f"  ↩  Emergency rollback → reloading checkpoints/latest.npz")
                _ckpt_step, _ckpt_val = load_checkpoint(model, "latest")
                loss_ema = _ckpt_val          # reset EMA to last known good val_loss
                optimizer = optim.AdamW(
                    learning_rate=mx.array(lr),
                    weight_decay=config.weight_decay,
                    betas=[0.9, 0.95],
                    eps=1e-6,
                )
                loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
                consecutive_spikes = 0
                reset_cooldown = 500          # long cooldown after rollback
                print(f"  ↩  Weights restored to step {_ckpt_step}, EMA reset to {loss_ema:.4f}")
                continue

            if consecutive_spikes >= CONSEC_SPIKE_RESET_THRESHOLD and reset_cooldown == 0:
                optimizer = optim.AdamW(
                    learning_rate=mx.array(lr),
                    weight_decay=config.weight_decay,
                    betas=[0.9, 0.95],
                    eps=1e-6
                )
                loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
                consecutive_spikes = 0
                reset_cooldown = RESET_COOLDOWN_STEPS
                print(f"       └─ ⚡ Adam m1/m2 RESET after {CONSEC_SPIKE_RESET_THRESHOLD} loss spikes at step {step}  (cooldown={RESET_COOLDOWN_STEPS} steps)")
            if step % 10 == 0:
                print(f"{step:>6} | {avg_loss:>10.4f} | {'    -     '} | {lr:>12.8f} | {tok_per_sec:>7.0f} | {grad_norm:>9.2f}"
                      f"  ⚠ SPIKE skipped (loss>{loss_ema*EMA_SPIKE_RATIO:.3f}, EMA={loss_ema:.3f})")
            continue

        else:
            consecutive_spikes = 0  # reset counter on clean step
            if reset_cooldown > 0:
                reset_cooldown -= 1
            optimizer.update(model, accumulated_grads)
            mx.eval(model.parameters(), optimizer.state)
            loss_ema = 0.98 * loss_ema + 0.02 * avg_loss  # update EMA only on clean steps

        # Val eval + checkpointing every 250 steps
        val_loss_str = "    -     "  # blank for non-val steps
        if step % 250 == 0:
            val_loss = evaluate(model, config)
            val_loss_str = f"{val_loss:>10.4f}"
            mx.clear_cache()  # reclaim memory after eval

            save_checkpoint(model, step, val_loss, "latest")
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                save_checkpoint(model, step, val_loss, "best")

        if step % 10 == 0 and not spike:
            print(f"{step:>6} | {avg_loss:>10.4f} | {val_loss_str} | {lr:>12.8f} | {tok_per_sec:>7.0f} | {grad_norm:>9.2f}")

        if step % 250 == 0:
            mem_active = mx.get_active_memory() / 1e9
            mem_peak   = mx.get_peak_memory()   / 1e9
            ckpt_note  = " → new best!" if improved else ""
            print(f"       └─ ckpt saved{ckpt_note}  mem {mem_active:.1f}/{mem_peak:.1f} GB  "
                  f"skipped {skipped_steps} spike(s) so far")

        # Milestone checkpoint every 2000 steps
        if step % 2000 == 0 and step > 0:
            save_checkpoint(model, step, best_val_loss, f"step_{step:06d}")
            print(f"  Saved milestone checkpoints/step_{step:06d}.npz")


def evaluate(model, config, n_batches=20):
    from data import get_batch
    total_loss = mx.array(0.0)
    for _ in range(n_batches):
        x, y = get_batch('val', config)
        _, loss = model(x, targets=y, mode='parallel')
        total_loss = total_loss + loss
    mx.eval(total_loss)
    return (total_loss / n_batches).item()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/latest.npz")
    args = parser.parse_args()
    train(resume=args.resume)
