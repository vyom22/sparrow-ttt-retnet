"""
utils.py — Logging, checkpointing, learning rate schedule.
"""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import math
import os
import time
import json


class TrainingLogger:
    """Simple CSV logger for training metrics."""
    def __init__(self, log_path="training_log.jsonl"):
        self.log_path = log_path
        self.start_time = time.time()

    def log(self, step, metrics: dict):
        metrics['step'] = step
        metrics['elapsed'] = time.time() - self.start_time
        with open(self.log_path, 'a') as f:
            f.write(json.dumps(metrics) + '\n')


def save_checkpoint(model, optimizer, step, config, save_dir="."):
    """Save model weights and optimizer state."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"checkpoint_{step:06d}.npz")
    weights = dict(tree_flatten(model.parameters()))
    mx.savez(path, **weights)
    print(f"  Saved: {path}")
    return path


def load_checkpoint(model, path):
    """Load model weights from checkpoint."""
    weights = mx.load(path)
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())
    print(f"  Loaded: {path}")


def cosine_lr_schedule(step, max_lr, min_lr, warmup_steps, max_steps):
    """Cosine annealing with linear warmup."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def count_parameters(model):
    """Count total trainable parameters."""
    return sum(x.size for _, x in tree_flatten(model.parameters()))


def get_memory_stats():
    """Return GPU memory stats (MLX Metal)."""
    return {
        'active_gb': mx.get_active_memory() / 1e9,
        'peak_gb': mx.get_peak_memory() / 1e9,
    }
