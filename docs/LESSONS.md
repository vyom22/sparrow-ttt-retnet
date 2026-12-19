# Lessons

Things I would tell myself in February 2026, roughly in order of how much they cost.

## 1. `model.to(bfloat16)` also casts your constants

Mixed-precision checklists cover matmuls, softmax and the loss. They rarely mention buffers.
`nn.Module.to(dtype)` converts every floating-point **buffer** too. Here that meant:

- The retention decay γ = 0.999 for head 0 became **exactly 1.0** (bf16's spacing just below
  1.0 is 1/256), so that head never forgets anything.
- The xPos magnitude scales (0.99959 to 0.999996) all became 1.0, so the exponential part of
  xPos was off for the whole run.

Later I added `.float()` casts inside `forward`. Those don't help: the precision was gone at
construction time, before the first step. Inside the 1,024-token training window none of this
shows up in the loss curve. It shows up the first time you stream 3,000 tokens
([LONG_CONTEXT.md](LONG_CONTEXT.md)).

**Do instead:** compute such constants on the fly in fp32, or keep them out of the cast and
assert their values after `.to()`. For example:
`assert model.blocks[0].retention._gammas[0] != 1.0`.

## 2. Test parallel == recurrent from day one, beyond the training length

Retention and TTT both have two forms that must compute the same function. The cheapest
high-value test in the project is to run a sequence through both and compare the logits
([`tests/test_equivalence.py`](../tests/test_equivalence.py),
[`evals/parallel_vs_recurrent.py`](../evals/parallel_vs_recurrent.py)). It caught Bug 9 (TTT
residual at the wrong W), which otherwise looks like "the model generates badly".

Equivalence is necessary but not sufficient. Both forms agree perfectly at 4,096 tokens, and
both are equally wrong there, because the failure is in the trained state, not in the code.
Claims about unbounded context need a test that **streams 10× the training length**, not just
an O(1) memory measurement.

## 3. A recurrent state without decay is a time bomb

Retention head 0 (γ = 1.0 after rounding) and linearised TTT-Linear (gradients at W₀, no
decay) both keep a running sum. On WikiText their norms grow roughly linearly with position
(layer 0, measured by [`evals/parallel_vs_recurrent.py`](../evals/parallel_vs_recurrent.py)):

| Position | Retention state, head 0 | TTT ‖W − W₀‖ |
|---|---:|---:|
| 1,024 | 62,430 | 7,446 |
| 2,048 | 115,827 | 14,948 |
| 4,096 | 210,572 | 29,861 |

No training batch ever showed the model more than 1,024 tokens of accumulation. Past about
3k tokens the network sees states it never saw in training, and the loss starts to climb. A small decay (0.999) on both
states at inference fixes it ([LONG_CONTEXT.md](LONG_CONTEXT.md)). Training with that decay,
or a TTT variant with a forget gate, would be the principled fix.

## 4. A learnable mechanism is not a used mechanism

Each layer's TTT inner learning rate η starts at 0.001 and is learned. After 16B tokens on the
GPUs, only layers 0 and 7 had moved (η ≈ 0.06). Ablations confirm that the other ten TTT
layers contribute almost nothing ([RESULTS.md](RESULTS.md#4-which-ttt-layers-matter)), yet
they hold 71% of the recurrent state (22.5 of 31.5 MiB).

It is not inherent to the architecture. In the earlier MLX run, the best checkpoint (step
124,000, about 1B tokens) has η between 0.009 and 0.039 in **every** layer. That run differed
in several ways:

- fp16;
- 8,192 tokens per step instead of 65,536;
- residual clip ±0.5 instead of ±0.3;
- FineWeb and DCLM only, without the medical and dialogue data.

I don't know which of these made the difference.

A related mistake: both runs multiplied η's gradient by 0.1, "so it learns 10× slower". Adam
divides every update by the running RMS of that parameter's gradient, so scaling a gradient
does almost nothing. It only acts like a 10× larger ε. To slow down one parameter under Adam,
give it its own parameter group with a smaller learning rate.

Lesson: log per-layer statistics of your novel component during training, not only the loss.
Here a single plot of η per layer would have shown the problem months earlier.

## 5. Compare like with like, or don't compare

My early notes compared this model's validation loss (2.92 on its own data mix) with GPT-2's
loss on a different dataset and tokenisation, and concluded it "already beats transformers".
That comparison was meaningless. The numbers in [RESULTS.md](RESULTS.md) all come from one
public harness (lm-eval) on public tasks, with GPT-2 and Pythia run by the same script on the
same machine. Even those differ in training data and token count, so they are context, not a
verdict on the architecture. A fair architecture comparison needs a transformer trained on
the same data with the same budget, and this release does not have one.

## 6. Data mix shows up in the benchmarks

25% of the training mix was medical text and 15% instruction-style dialogue, drawn from a
pool of about 1.8B unique tokens. The model is competitive on ARC-Easy, HellaSwag and PIQA,
and clearly behind on LAMBADA and WikiText, which reward broad narrative and encyclopaedic
text. I can't separate data effects from architecture effects without a matched baseline
(see 5), but the mix is the first suspect.

## 7. Write things down while they happen

The surviving copies of two scripts did not match what actually ran (no gradient
accumulation in `train.py`, a wrong slice in one `prepare_data.py`), and the exact H200
training script was lost. The run log written at the time, with its configuration table and
"bugs fixed" list, is what made it possible to reconstruct and verify the release. Keep the
run log, the exact code, and the checkpoint together, and back them up somewhere that isn't
a sync folder.
