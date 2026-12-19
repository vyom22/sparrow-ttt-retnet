import mlx.core as mx
from dataclasses import dataclass


@dataclass
class TTTRetNetConfig:
    # Model dimensions (targeting ~124M params)
    vocab_size: int = 50257          # GPT-2 tokenizer (tiktoken)
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 6                 # RetNet heads (each gets different gamma)
    d_head: int = 128                # d_model / n_heads
    d_ffn: int = 3072                # 4 * d_model (SwiGLU uses 2/3 internally)

    # RetNet specific
    # Gammas computed at init: log-spaced between 0.9 and 0.999

    # xPos specific
    xpos_base: float = 10000.0      # Base frequency for rotary encoding

    # TTT specific
    ttt_lr: float = 0.001            # Inner learning rate eta (conservative)
    ttt_grad_clip: float = 0.3       # Per-param clip for TTT fast-weights (was 0.5; tightened after spike analysis)

    # Training
    max_seq_len: int = 1024
    # M4 Pro 24GB throughput experiments:
    # B=4,  accum=2 → ~1600 tok/s (8192 effective tokens, two kernel launches)
    # B=8,  accum=1 → ~2200 tok/s (8192 effective tokens, one kernel launch — current)
    # B=16, accum=1 → OOM (too much activation memory for TTT+RetNet O(T²) layers)
    batch_size: int = 8
    grad_accum_steps: int = 1        # Effective batch = 8 seqs × 1024 = 8192 tokens
    # max_lr reduced 6e-4→1.5e-4 for Phase 2 (resuming from partial training).
    # Root cause of step-18800 cascade: cosine reset to near max_lr=6e-4 at step 18750
    # made a borderline spike (loss=6.29, norm=3.49) catastrophic instead of recoverable.
    # 1.5e-4 ≈ 2.5× min_lr — gives meaningful learning without destabilising converged weights.
    max_lr: float = 1.5e-4
    min_lr: float = 6e-5
    warmup_steps: int = 715
    # 200k steps = ~1.64B tokens seen (Chinchilla optimal for 124M ≈ 2.5B tokens)
    # 10B token dataset supports up to ~1.22M steps (full epoch)
    max_steps: int = 200_000
    weight_decay: float = 0.1
    grad_clip: float = 1.0           # Empirically proven safe value. DO NOT raise.
                                     # Tried 1.5 at step ~50k: spike rate jumped 10× in 250 steps
                                     # (5 spikes incl. GradNorm=15.82 vs 0 spikes in prior 1600 steps).
                                     # clip=1.0 serves dual purpose: gradient normalisation AND
                                     # preventing parameter steps large enough to reach high-curvature
                                     # loss surface regions that regenerate spikes.

    # System
    # BF16 instead of float16: same 7-bit mantissa precision but 8-bit exponent
    # (range up to 3.4e38 vs float16's 65504).  This eliminates the root cause of
    # the persistent embedding.weight NaN at step 62k+:
    # — Backward through 12 float16 blocks amplifies d_x via residual paths.
    #   At step 62k, hidden-state gradients routinely exceed float16 max before
    #   they reach the embedding scatter → NaN in ~35% of batches.
    # — BF16's float32-equivalent exponent range makes this structurally impossible.
    # — The explicit float32 casts in retention (QK^T) and TTT (theta@theta^T)
    #   remain in place for precision; BF16 provides the overflow safety net.
    # — M4 Pro AMX supports BF16 natively; no performance regression.
    dtype: mx.Dtype = mx.bfloat16
    seed: int = 42
    loss_scale: float = 128.0        # Static loss scaling (unused; kept for reference)
