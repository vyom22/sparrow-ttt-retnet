"""
Data loader: multi-source mixing with degenerate-batch filtering.

Sources (configured in config.data_mix):
  - FineWeb sample-10BT     40%  — high-quality general English
  - DCLM baseline           20%  — filtered web text
  - Medical corpus          25%  — PubMed + MedQA + clinical text
  - Conversational corpus   15%  — OpenHermes + Alpaca dialogues

Each .bin file is a uint16 memmap of GPT-2 token IDs.

Degenerate-batch filter (carried from MLX run):
  Sequences with <10% unique tokens (ASCII art, repeated patterns, non-Latin
  walls) cause TTT inner-loop gradient spikes (collinear theta → correction
  amplification ~T/2). Reject and resample up to MAX_RETRIES times.
"""
import os
import numpy as np
import torch
from sparrow.config import TTTRetNetConfig


_data_cache: dict = {}


def _get_data(path: str) -> np.ndarray:
    if path not in _data_cache:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Data file not found: {path}\n"
                f"Run: python training/prepare_data.py"
            )
        _data_cache[path] = np.memmap(path, dtype=np.uint16, mode='r')
    return _data_cache[path]


def get_batch(split: str, config: TTTRetNetConfig,
              device: torch.device = torch.device('cpu'),
              rank: int = 0, world_size: int = 1) -> tuple:
    """
    Sample a random batch from the mixed dataset.

    Args:
        split     : 'train' or 'val'
        config    : TTTRetNetConfig
        device    : target CUDA device
        rank      : DDP rank (seeds RNG offset so ranks see different data)
        world_size: total DDP processes

    Returns:
        x, y : (batch_size, max_seq_len) LongTensor on device
    """
    seq_len        = config.max_seq_len
    batch_size     = config.batch_size
    MIN_UNIQUE     = 0.10
    MAX_RETRIES    = 3

    # Mixture weights; <source>_train.bin / <source>_val.bin come from prepare_data.py
    mix    = config.data_mix
    paths  = [m[0] for m in mix]
    weights= np.array([m[1] for m in mix], dtype=np.float32)
    weights /= weights.sum()

    x_list, y_list = [], []

    for b in range(batch_size):
        rng = np.random.RandomState(seed=None)  # fresh OS entropy: ranks never share samples

        for _ in range(MAX_RETRIES + 1):
            # Pick source according to mixture weights
            src_idx = rng.choice(len(paths), p=weights)
            path    = paths[src_idx]
            # Append split suffix: train.bin / val.bin
            base, ext = os.path.splitext(path)
            split_path = f"{base}_{split}{ext}"
            if not os.path.exists(split_path):
                split_path = path   # fallback to single file

            data    = _get_data(split_path)
            max_pos = len(data) - seq_len - 1
            if max_pos <= 0:
                continue

            i = rng.randint(0, max_pos)

            chunk = data[i : i + seq_len]
            if len(np.unique(chunk)) / seq_len >= MIN_UNIQUE:
                break
            # else: degenerate — retry

        x_list.append(chunk.astype(np.int64))
        y_list.append(data[i+1 : i+1+seq_len].astype(np.int64))

    x = torch.from_numpy(np.stack(x_list)).to(device)
    y = torch.from_numpy(np.stack(y_list)).to(device)
    return x, y
