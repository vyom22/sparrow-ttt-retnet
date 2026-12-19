"""
Sparrow 154M (TTT-RetNet) configuration.

These are the exact values used for the released checkpoint, which was trained
with PyTorch DDP on 2x NVIDIA H200 to step 248,750
(65,536 tokens/step: 2 GPUs x batch 16 x grad-accum 2 x 1,024 tokens).
"""
import torch
from dataclasses import dataclass, field
from typing import List


@dataclass
class TTTRetNetConfig:
    # ── Model ─────────────────────────────────────────────────────────────────
    vocab_size: int   = 50257          # GPT-2 tiktoken
    d_model: int      = 768
    n_layers: int     = 12
    n_heads: int      = 6              # retention heads — each gets its own gamma
    d_head: int       = 128            # d_model // n_heads
    d_ffn: int        = 3072           # SwiGLU hidden = round_up(2/3 * d_ffn, 64) = 2048

    # ── xPos ──────────────────────────────────────────────────────────────────
    xpos_base: float  = 10000.0

    # ── TTT ───────────────────────────────────────────────────────────────────
    ttt_lr: float         = 0.001      # initial inner learning rate (eta, trainable)
    ttt_grad_clip: float  = 0.3        # per-residual clip in the TTT inner update

    # ── Training ──────────────────────────────────────────────────────────────
    max_seq_len: int      = 1024
    batch_size: int       = 16         # per GPU
    grad_accum_steps: int = 2          # 2 GPUs x 16 x 2 x 1024 = 65,536 tokens/step
    max_lr: float         = 3e-4
    min_lr: float         = 3e-5
    warmup_steps: int     = 2000
    max_steps: int        = 400_000    # schedule length; the released checkpoint is step 248,750
    weight_decay: float   = 0.1
    grad_clip: float      = 1.0

    # ── Dataset mix (uint16 GPT-2 token files written by training/prepare_data.py)
    # On the H200 server these lived in /dev/shm/data/ (RAM disk).
    data_mix: List = field(default_factory=lambda: [
        ("data/fineweb.bin",         0.40),   # FineWeb sample-10BT
        ("data/dclm.bin",            0.20),   # DCLM baseline
        ("data/medical.bin",         0.25),   # PubMed + MedQA + medical text
        ("data/conversational.bin",  0.15),   # OpenHermes + Alpaca + Dolly
    ])

    # ── System ────────────────────────────────────────────────────────────────
    dtype: torch.dtype    = torch.bfloat16
    seed: int             = 42

    # ── Spike gate (tuned during the MLX run) ─────────────────────────────────
    ema_spike_ratio: float        = 1.15     # skip a step if loss > EMA x 1.15
    consec_spike_reset: int       = 3        # reset Adam after N consecutive spikes
    spike_reset_cooldown: int     = 50       # steps between resets
    death_loop_threshold: int     = 50       # roll back to last checkpoint after N spikes
