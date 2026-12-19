# Architecture

Sparrow 154M is a 12-layer decoder-only language model with **no softmax attention and no
KV cache**. Every block mixes tokens with two recurrent layers, Multi-Scale Retention
(Sun et al., 2023) and TTT-Linear (Sun et al., 2024), followed by a SwiGLU MLP. Both mixers
have an exact parallel form, used for training, and an exact recurrent form, used for
generation, where each token costs the same compute and memory no matter how long the
context is.

```
tokens ──► embedding (50,257 × 768, tied with the output head)
            │
            ▼            ┌──────────────────────── × 12 blocks ────────────────────────┐
            x ─────────► │ x = x + Retention( GroupNorm₆(x) )      token mixing, decays │
                         │ x = x + TTT-Linear( GroupNorm₆(x) )     token mixing, learns │
                         │ x = x + SwiGLU( GroupNorm₆(x) )         per-token MLP        │
                         └──────────────────────────────────────────────────────────────┘
            │
            ▼
       GroupNorm₆ ──► x · Eᵀ (float32) ──► logits
```

| | |
|---|---|
| Parameters | 151,937,292 (151.9M) |
| Layers / width | 12 / 768 |
| Retention heads | 6 × 128 dims, one decay rate per head |
| MLP | SwiGLU, hidden 2,048 |
| Vocabulary | 50,257 (GPT-2 BPE via `tiktoken`) |
| Training context | 1,024 tokens |
| Recurrent state | 31.5 MiB in fp32, the same at every position |

## Parameter budget

| Component | Parameters | Share |
|---|---:|---:|
| Token embedding (tied with output head) | 38,597,376 | 25.4% |
| Retention: Q, K, V, O projections (12 × 4 × 768²) | 28,311,552 | 18.6% |
| TTT-Linear: θ, ξ, output projections (12 × 3 × 768²) | 21,233,664 | 14.0% |
| TTT-Linear: initial fast weights W₀ (12 × 768²) | 7,077,888 | 4.7% |
| SwiGLU MLP (12 × 3 × 768 × 2,048) | 56,623,104 | 37.3% |
| GroupNorm affine + 12 TTT learning rates | 93,708 | 0.1% |

## Multi-Scale Retention

For head *h* with decay γₕ, queries Q, keys K and values V (each T × 128):

**Parallel form (training).**

    Retention(X) = (Q Kᵀ ⊙ D) V,     D[n, m] = γₕ^(n−m) if n ≥ m, else 0

**Recurrent form (generation).** A 128 × 128 state per head:

    Sₙ = γₕ · Sₙ₋₁ + Kₙᵀ Vₙ
    oₙ = Qₙ Sₙ

The two forms are algebraically identical. `tests/test_equivalence.py` checks this on random
models, and `evals/parallel_vs_recurrent.py` checks it on the released weights: 100% top-1
agreement over 4,096 tokens, with logit differences of 2e-5 on a short prompt and at most
3e-3 at 4k tokens (float rounding, plus a 1e-6 floor on D in the parallel form).

Positions are encoded on Q and K with a rotary (xPos) rotation. The head outputs pass through a
per-head GroupNorm and an output projection. The decays are set so that 1 − γ is log-spaced
from 0.001 to 0.1, giving the heads different time scales (effective memory 1/(1−γ) ≈ 1,000,
400, 160, 63, 25 and 10 tokens).

**What the trained checkpoint actually contains.** The decay buffer was converted to bfloat16
together with the weights, before training started. bfloat16 has a spacing of 1/256 just below
1.0, so the decays were trained as:

| Head | Intended γ | Trained γ (bf16) | Memory 1/(1−γ) |
|---|---:|---:|---:|
| 0 | 0.999 | **1.000** | unbounded |
| 1 | 0.99749 | 0.99609 | 256 |
| 2 | 0.99369 | 0.99219 | 128 |
| 3 | 0.98415 | 0.98438 | 64 |
| 4 | 0.96019 | 0.96094 | 26 |
| 5 | 0.9 | 0.89844 | 10 |

Head 0 therefore never forgets: inside the 1,024-token training window it behaves like
un-normalised linear attention. For the same reason the xPos magnitude scales
(γ^(1/256), between 0.99959 and 0.999996) all rounded to exactly 1.0, so positions are encoded
by the rotation alone (equivalent to RoPE). These are the values the model learned with, and loading the
checkpoint restores them exactly. The consequence for long inputs is covered in
[LONG_CONTEXT.md](LONG_CONTEXT.md), and the lesson in [LESSONS.md](LESSONS.md).

## TTT-Linear

A TTT layer's hidden state is the weight matrix of a small inner model. The layer trains that
weight matrix on the sequence as it reads it, one gradient step per token. With
θₜ = W_θ xₜ (input view) and ξₜ = W_ξ xₜ (target view), the inner loss is the reconstruction
error ½‖W θₜ − ξₜ‖². This implementation uses the linearised, whole-sequence variant: every
gradient is taken at the initial weights W₀ (learned), the residual is clipped and the step is
scaled by 1/√768:

    Wₜ = W₀ − η · Σ_{s ≤ t} clip(W₀θₛ − ξₛ, ±0.3) θₛᵀ / √D
    zₜ = Wₜ θₜ            (then GroupNorm and an output projection)

**Parallel form (training):** all T outputs at once with one T × T causal matrix of
θ·θ products (`_ttt_inner_update` in [`sparrow/ttt.py`](../sparrow/ttt.py)).

**Recurrent form (generation):** carry Wₜ (768 × 768 per layer) and add one rank-1 update per
token. The residual must be evaluated at **W₀, not at the previous Wₜ₋₁**, to match training
(Bug 9 in [TRAINING_JOURNEY.md](TRAINING_JOURNEY.md)).

Expanding the sum shows what this variant is:
zₜ = W₀θₜ − η Σₛ (θₛ·θₜ / √D) · clip(W₀θₛ − ξₛ). That is a linear map plus a linear-attention
read-out, with θ as both key and query, clipped residuals as values, and **no decay**. So, like
retention head 0, the TTT state grows with the length of the input. Each layer's inner learning
rate η is a trained parameter, initialised at 0.001 (its gradient was scaled by 0.1 during
training):

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trained η | **0.0640** | 0.0005 | 0.0006 | 0.0008 | 0.0006 | 0.0011 | 0.0018 | **0.0586** | 0.0011 | 0.0015 | 0.0015 | 0.0004 |

Only layers 0 and 7 moved far from the initial value, and the ablation in
[RESULTS.md](RESULTS.md#4-which-ttt-layers-matter) confirms these are the only two whose
test-time update matters.

## Mixed precision

The weights are stored and trained in bfloat16. The operations that overflowed or underflowed
in half precision during development run in float32:

| Operation | Why float32 |
|---|---|
| Q·Kᵀ in retention (all modes) | 128-term dot products overflowed once Q/K weights grew (~step 60k of the MLX run) |
| Decay matrix D, clamped at 1e-6 before masking | γ^1000 ≈ 1e-14 is subnormal in half precision → NaN on tensor cores |
| Whole TTT inner update | θ·θᵀ sums 768 products and is more overflow-prone than Q·Kᵀ |
| Output head x·Eᵀ (forward and backward) | the bf16 backward through the tied embedding overflowed (embedding NaN at step ~62k in the MLX run) |
| Recurrent states S and W | they grow beyond the bf16 range over long inputs |
| xPos angles | position × frequency loses precision at large offsets |

GroupNorm is applied **per token**: (B, T, C) is reshaped to (B·T, C, 1). PyTorch's
GroupNorm on (B, C, T) would normalise over time as well, which leaks information across
positions and made the first PyTorch port produce gibberish.

## Recurrent state size

| | Shape per layer | fp32 bytes per layer | 12 layers |
|---|---|---:|---:|
| Retention S | 6 × 128 × 128 | 393,216 | 4.5 MiB |
| TTT W | 768 × 768 | 2,359,296 | 27.0 MiB |
| **Total** | | | **31.5 MiB** |

A transformer of the same width (GPT-2-small, 12 layers × 12 heads × 64 dims, fp32) holds
72 MiB of KV cache at 1,024 tokens and 2.25 GiB at 32,768 tokens. Note that 86% of Sparrow's
state is TTT fast weights, and 10 of the 12 TTT layers barely use theirs (above).

## Known limitation: chunked prefill

`prefill` computes the output and the recurrent state of a single prompt chunk exactly.
Chaining several chunks through `prev_state` carries the states forward, but each chunk's
**outputs** only see that chunk, and the TTT state is re-based on the previous chunk's W.
[`sparrow/inference.py`](../sparrow/inference.py) therefore prefills at most one
1,024-token chunk and processes the rest of a long prompt token by token, which is exact.
