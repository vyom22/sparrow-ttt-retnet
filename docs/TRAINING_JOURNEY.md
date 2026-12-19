# Training journey: Feb to May 2026

One person, a MacBook, and a short rental of two cloud GPUs. This is the path from an
architecture sketch to the released checkpoint, including what broke. Logs referenced here
are in [`logs/`](../logs).

## Timeline

| When (2026) | Where | What happened |
|---|---|---|
| February | notebook | Architecture design: RetNet-style retention for parallel training and O(1) generation, plus TTT-Linear for an expressive state that keeps learning while it reads. |
| early March | Apple M4 Pro, **MLX** | First implementation ([`mlx/`](../mlx)). fp16 with loss scaling (128), 8,192 tokens per step, 1,000 to 2,000 tokens/s. Data: 10B-token FineWeb + DCLM build with a separate 10M-token validation set ([log](../logs/mlx_data_prep_10B.log)). |
| mid March | Apple M4 Pro, MLX | Reached step 62,500 (about 0.5B tokens, val loss 3.69), then hit a NaN cascade ([log](../logs/mlx_train_nan_cascade_step62500.log)). Generation tests were degenerate ([log](../logs/mlx_generation_test_step58000.log)). The bug hunt below starts here. |
| 17 to 21 March | Apple M4 Pro, MLX | With the fixes in, the MLX run continued to step 130,000 (about 1.07B tokens). Its loss on a held-out 10M-token FineWeb slice fell from 3.71 (step 60k) to 3.27 (step 118k). |
| ~20 March | MacBook, **PyTorch** | Port to PyTorch with every MLX fix re-derived; tested on Apple MPS. Switched from fp16 to bf16. |
| 21 March | 2× A100 80GB (Vast.ai) | First GPU run of the PyTorch code: ~100k tokens/s, val 3.47 at step 20,000, no loss spikes in the logged steps ([log](../logs/a100_run_log.md)). |
| March | 2× **H200** | The released run: same code and configuration, 65,536 tokens per step, best validation loss **2.9151 at step 248,750** (about 16.3B tokens). Training continued to step 259,360 without improving on it. |
| April | MacBook | **Sparrow-64k tokenizer** for Indic and medical text ([`tokenizer/`](../tokenizer)). Post-training experiments (instruction tuning, a 2,048-token context extension, domain fine-tunes) and a 500M-parameter run, none of which are part of this release. |
| May | | Out of compute budget. Work paused. |
| December | MacBook | This release: weights exported, standard benchmarks run, the long-context failure found, diagnosed and fixed at inference time. |

## What broke, and what fixed it

By the end of March the running bug log had 46 entries. These are the ones worth knowing
about if you build something similar.

### Numerical precision (most of the early pain)

| Symptom | Cause | Fix |
|---|---|---|
| NaN gradients mid-training | Decay matrix entries γ^(n−m) underflow to subnormals in half precision; subnormals produce NaN in tensor-core matmuls | Clamp D at 1e-6 **before** zeroing the upper triangle (clamping after it un-masks the future) |
| Loss spikes, then NaN | 128-term Q·Kᵀ dot products overflow once Q/K weights grow (~step 60k) | Q, K, V cast to fp32 for the retention matmuls |
| NaN in TTT layers | θ·θᵀ sums 768 products, 6× more than Q·Kᵀ | Entire TTT inner update in fp32 |
| Recurring loss spikes | TTT correction term missing the 1/√D scale, so it grew roughly as T·√D | Scale θ·θ products by 1/√768 |
| Embedding NaN at step ~62k (MLX) | bf16/fp16 backward of the tied output head accumulates B·T terms | Output head forward and backward in fp32 |
| Divergence after skipped steps | Adam ε = 1e-8 underflows in fp16 | ε = 1e-6 |
| Endless dtype whack-a-mole | fp16's 5-bit exponent | bf16 for the GPU run, explicit fp32 islands (table in [ARCHITECTURE.md](ARCHITECTURE.md#mixed-precision)) |

### Architecture and implementation

| Symptom | Cause | Fix |
|---|---|---|
| Gibberish output from a model with a fine loss curve | `GroupNorm(1, d)` (= LayerNorm) mixed variance across retention heads; later, PyTorch's GroupNorm on (B, C, T) normalised across time | `GroupNorm(6, 768)` per token via a (B·T, C, 1) reshape |
| Generation ignored the prompt | Prompt run in `parallel` mode, which returns no recurrent state, so decoding started from S = 0 | `prefill` mode returns the state for every block |
| Recurrent decoding drifted from training (**Bug 9**) | TTT residual computed at the previous W instead of W₀, which training never does | Residual at W₀; `mlx/test_bug9_fix.py`, now `tests/test_equivalence.py` |
| Position drift in generation | xPos offset wrong in recurrent mode | Track the absolute position |
| NaN at initialisation | Custom init applied to the embedding | Embedding init std 0.036 (matches MLX glorot-uniform) |

### Training stability

| Symptom | Cause | Fix |
|---|---|---|
| Sudden spikes on odd batches | Low-diversity sequences (ASCII art, repeated tokens) make θ·θᵀ nearly rank-1, amplifying the TTT correction about T/2 times | Reject and resample sequences with < 10% unique tokens |
| TTT oscillation | The inner learning rate η grew too fast | η's gradient scaled by 0.1 (but see [LESSONS.md](LESSONS.md#4-a-learnable-mechanism-is-not-a-used-mechanism)); residual clip ±0.5 → ±0.3 |
| Training stuck after bad spikes | Resetting Adam does not fix corrupted weights | EMA spike gate (skip if loss > 1.15 × EMA), Adam reset after 3 spikes, roll back to the last checkpoint after 50 |

### Infrastructure

| Symptom | Cause | Fix |
|---|---|---|
| PermissionError saving checkpoints on macOS | File locks (`com.apple.macl`) during overwrite | Write to a temp file, then `os.replace` (atomic) |
| Lost checkpoints at step 250 on the cloud box | 16 GB root overlay filled up | Checkpoints to the 173 GB `/dev/shm` |
| Tracer crash | `torch.compile` on the whole model plus the compiled TTT function (PyTorch 2.4) | Compile only the TTT inner update |
| Resume failed with a shape mismatch | The cached decay matrix was saved as a buffer | Filter it on load; now non-persistent |

### Found while preparing this release (December 2026)

| Finding | Consequence | What I did |
|---|---|---|
| `model.to(bfloat16)` rounded the decay buffer: head 0's γ = 0.999 became exactly **1.0**, and all xPos scales became 1.0 | Two states never decay; one-stream loss degrades from ~3k tokens and reaches ~9 nats by 11k | Inference-time stabiliser, on by default after 1,024 tokens ([LONG_CONTEXT.md](LONG_CONTEXT.md)) |
| Only 2 of 12 TTT layers use their test-time update | 71% of the recurrent state belongs to TTT layers that barely use it | Reported ([RESULTS.md](RESULTS.md#4-which-ttt-layers-matter)), not changed |
| Chunked `prefill` is not exact across chunks | Prompts > 1,024 tokens would be handled slightly wrong | Inference prefills one chunk and continues recurrently (exact) |
| One surviving copy of `prepare_data.py` sliced the validation split as `tokens[n_val:]` | Would make "validation" mostly training data if run as is | Fixed to `tokens[n_train:]`. The run log records ~3.6 GB of token files for the 1.82B-token build, which is consistent with a 0.5% validation split, not a 99.5% one |
| The surviving copies of `train.py` had no gradient accumulation, while the run log documents it (DDP `no_sync`, loss / accumulation steps) | Released script would not reproduce 65,536 tokens/step | Accumulation restored in [`training/train.py`](../training/train.py) |

## Compute

| | |
|---|---|
| MLX phase | Apple M4 Pro MacBook, 130,000 steps × 8,192 tokens ≈ 1.07B tokens at 1,000 to 2,000 tokens/s |
| Released run | 2× NVIDIA H200, 248,750 steps × 65,536 tokens ≈ 16.3B tokens |
| Training FLOPs | ≈ 1.5 × 10¹⁹ by the usual 6·N·D estimate (N = 151.9M, D = 16.3B); the quadratic retention and TTT terms at T = 1,024 add roughly a quarter on top |

For scale: Pythia-160M was trained on 300B tokens, about 18× more.
