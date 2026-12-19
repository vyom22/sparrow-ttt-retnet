# Long context: the failure, the cause and the fix

Sparrow was trained on 1,024-token sequences. Its recurrent form can, in principle, keep
reading forever with constant memory. In practice the model **as trained** falls apart a few
thousand tokens into a stream. This page explains why, and how
[`sparrow/inference.py`](../sparrow/inference.py) handles it.

![long context](../assets/long_context.png)

## The measurement

[`evals/long_context.py`](../evals/long_context.py) feeds the first 16,384 tokens of the
WikiText-103 test split (several articles back to back) through the model one token at a
time, and records the loss of every prediction. The table gives the mean loss in nats over
each stretch of 4,096 tokens:

| Tokens | Reset state every 1,024 | Raw model, one stream | Head-0 decay only | TTT relaxation only | **Stabiliser (both)** |
|---|---:|---:|---:|---:|---:|
| 0 to 4k | 3.820 | 3.816 | 3.792 | 3.771 | **3.756** |
| 4k to 8k | 4.035 | 5.476 | 4.925 | 4.057 | **3.946** |
| 8k to 12k | 4.011 | 8.397 | 7.627 | 4.182 | **3.901** |
| 12k to 16k | 4.149 | 9.145 | 9.260 | 4.383 | **4.043** |
| Mean after token 1,024 | 4.024 | 6.909 | 6.581 | 4.125 | **3.926** |

Compared with the stabilised stream over the same text, the raw stream is:

- 0.15 nats worse at 3k to 3.5k tokens;
- 0.5 nats worse at 4.6k to 5.1k;
- more than 1 nat worse from 5.6k.

From 11k onwards its loss sits around 9 nats. For reference, a uniform guess over the
vocabulary scores 10.8.

## The cause: two states that never forget

Two parts of the recurrent state accumulate without any decay.

1. **Retention head 0.** Its decay γ was meant to be 0.999, a memory of about 1,000 tokens.
   The training code converted the whole model, buffers included, to bfloat16 before
   training. Just below 1.0, bfloat16 can only represent steps of 1/256, so 0.999 was stored
   as exactly **1.0**. That head's state S is a plain running sum.
2. **TTT-Linear.** In the linearised form used here, every inner gradient is taken at the
   initial weights W₀, and nothing decays the accumulated update W − W₀. That is a running sum
   too.

Both grow roughly linearly with position. For layer 0 (measured by
[`evals/parallel_vs_recurrent.py`](../evals/parallel_vs_recurrent.py)):

| Position | ‖S‖ of retention head 0 | ‖W − W₀‖ of TTT |
|---:|---:|---:|
| 1,024 | 62,430 | 7,446 |
| 2,048 | 115,827 | 14,948 |
| 4,096 | 210,572 | 29,861 |

During training, no state ever accumulated more than 1,024 tokens. Beyond about 3× that, the
layers downstream receive inputs far outside anything they were trained on.

This is not an implementation bug in the recurrent code. The parallel form, which is exactly
what training computed, gives the same losses to four decimal places at 4,096 tokens
([RESULTS.md](RESULTS.md#5-parallel-and-recurrent-forms-agree)). The trained function itself
does not extrapolate.

## The fix: an inference-time stabiliser

From position `stabilize_after` (default 1,024) onwards, `sparrow.inference.step` makes two
changes:

- It uses γ = 0.999 for retention head 0, the value the architecture intended.
- After every token, it relaxes each layer's TTT fast weights toward their initial value:
  W ← W₀ + 0.999 · (W − W₀). The accumulated update then has a memory of about 1,000 tokens.

Cost and scope:

- It costs one 768 × 768 multiply-add per layer per token.
- It changes nothing within the first 1,024 tokens, so the model is exactly the trained model
  there. `tests/test_equivalence.py` checks this.
- To turn it off, pass `stabilize_after=None` (`--no_stabilizer` on the command line).

What each part contributes (columns 3 and 4 of the table):

- Relaxing the TTT state does most of the work. On its own, though, it still drifts upward
  (4.06 → 4.38).
- Decaying head 0 alone barely helps.
- Together they keep the loss flat to 16k tokens.

**Why it waits until token 1,024.** Applying the stabiliser from token 0 gives the same loss
afterwards (3.925 vs 3.926), but costs 0.084 nats on the first 1,024 tokens (3.782 vs 3.698).
Within the training length the model expects un-decayed states.

**Why 0.999.** It is the decay the architecture specified for head 0, and the same rate was
used for TTT. It was not tuned, and other values may do better.

## What this does and doesn't show

- **Shown:** with the stabiliser, the per-token loss stays flat over 16,384 tokens of real text.
  Memory stays at 31.5 MB.
- **Not shown:** that the model *uses* information from more than about 1,000 tokens back. Both
  halves of the stabiliser give the state a memory of about 1,000 tokens. The stabilised
  stream does beat resetting every 1,024 tokens (3.926 vs 4.024). But a reset also throws
  away context at every boundary, so that gap is mostly the cost of resetting.
- **Not shown:** long-range recall (passkey or needle-in-a-haystack tests), other kinds of text,
  or streams longer than 16k tokens.
- **A patch, not a cure.** The model never saw decayed states in training. The principled fix
  is to retrain with the decays stored in float32 (or computed on the fly), and with a TTT
  variant that has a forget gate or a decay. Training on longer sequences, or carrying state
  across batches, would help too.

## Reproduce

```bash
python evals/long_context.py --tokens 16384 --out results/long_context_wikitext103.json
python evals/long_context.py --tokens 16384 --variants head0_decay_only,ttt_relax_only \
    --out results/long_context_components_wikitext103.json
python evals/parallel_vs_recurrent.py --tokens 4096
```

Each 16k-token recurrent stream takes 4 to 5 minutes on an M4 Pro CPU.
