# Results

Every number on this page was produced in December 2026 from the released weights
(`sparrow-154m-base.safetensors`, step 248,750) on an Apple M4 Pro MacBook (24 GB) in
float32. Each section names the script that produced it, and the raw output is in
[`results/`](../results). Re-running a script should reproduce its numbers to the printed
precision (timings vary with the machine).

## 1. Standard benchmarks

Zero-shot, [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
0.4.9.1, run by one script on one machine for all three models
([`evals/lm_eval_harness.py`](../evals/lm_eval_harness.py)). GPT-2 and Pythia were loaded
from the Hugging Face Hub in float32. Accuracy in %, ± one standard error.

| Task | Metric | Sparrow 154M | GPT-2 124M | Pythia 160M |
|---|---|---:|---:|---:|
| ARC-Easy | acc | 42.6 ± 1.0 | 43.8 ± 1.0 | 43.6 ± 1.0 |
| ARC-Easy | acc_norm | 38.7 ± 1.0 | 39.5 ± 1.0 | 39.6 ± 1.0 |
| HellaSwag | acc | 27.9 ± 0.4 | 28.9 ± 0.5 | 28.4 ± 0.4 |
| HellaSwag | acc_norm | 29.0 ± 0.5 | 31.1 ± 0.5 | 30.3 ± 0.5 |
| PIQA | acc | 61.8 ± 1.1 | 62.9 ± 1.1 | 62.3 ± 1.1 |
| PIQA | acc_norm | 60.8 ± 1.1 | 62.5 ± 1.1 | 62.0 ± 1.1 |
| LAMBADA (OpenAI) | acc | 21.5 ± 0.6 | 32.6 ± 0.7 | 35.4 ± 0.7 |
| LAMBADA (OpenAI) | perplexity | 129.0 | 40.1 | 37.3 |
| WikiText-2 | word perplexity | 66.18 | 37.37 | 33.12 |
| WikiText-2 | bits per byte | 1.131 | 0.977 | 0.944 |
| | **Training tokens** | **16.3B** | WebText (~40 GB of text) | **300B** (the Pile) |

**How to read this.**

- On ARC-Easy, HellaSwag and PIQA, Sparrow is 1 to 2 points behind both transformers,
  which is 1 to 4 standard errors depending on the task.
- On LAMBADA and WikiText it is clearly behind. These two reward predicting the next word of
  long-form narrative and encyclopaedic prose.
- The models differ in training data and amount: Pythia saw about 18× more tokens. GPT-2 and
  Pythia are therefore reference points, **not a controlled comparison of architectures**.
  That would need a transformer trained on the same data with the same budget.
- Sparrow's mix was 25% medical text and 15% instruction-style dialogue (see the
  [model card](../MODEL_CARD.md)). That probably costs it on LAMBADA and WikiText, but this
  release cannot separate the effect of the data from the effect of the architecture.
- WikiText is scored by lm-eval with rolling windows at each model's maximum length: 1,024
  tokens for Sparrow and GPT-2, 2,048 for Pythia.

Sparrow is scored the way lm-eval scores Hugging Face causal LMs (the same tokenisation
rules and left-truncation to 1,024 tokens). The adapter is in the script.

## 2. Constant memory and time per generated token

[`evals/memory_latency.py`](../evals/memory_latency.py): decode 32 tokens after a context of
N tokens and time each step. The comparison is the GPT-2-small transformer architecture
(124M parameters, 12 layers, plain multi-head attention with a KV cache) with random
weights, run in the same PyTorch on the same CPU in fp32. MB = 2²⁰ bytes.

![memory and latency](../assets/memory_latency.png)

| Context | Sparrow state | Sparrow ms/token | Transformer KV cache | Transformer ms/token |
|---:|---:|---:|---:|---:|
| 1,024 | 31.5 MB | 14.4 | 74.5 MB | 8.3 |
| 4,096 | 31.5 MB | 14.3 | 290.5 MB | 11.3 |
| 16,384 | 31.5 MB | 14.3 | 1,154.5 MB | 24.7 |
| 32,768 | 31.5 MB | 14.3 | 2,306.5 MB | 42.1 |

- Sparrow's per-conversation state is fixed at 31.5 MB. The GPT-2-small KV cache passes
  that at about 450 tokens and grows by 72 MB per 1,024 tokens.
- On this CPU the transformer is **faster** per token on short contexts. Sparrow does more
  arithmetic per token: it has 22% more parameters, plus a 768 × 768 fast-weight update in
  every layer, and its recurrent step uses no fused kernels. A straight-line fit to the
  transformer's timings crosses Sparrow's at about 7,000 tokens. Beyond that Sparrow is
  faster, and the gap keeps growing.
- Caveats:
  - Modern transformers shrink the KV cache with grouped-query attention, sliding windows
    or quantisation.
  - Timings on a GPU will differ, so take the crossover as specific to this machine. The
    constant memory is a property of the architecture.

## 3. Long context

One continuous stream of the first 16,384 tokens of the WikiText-103 test split (several
articles back to back), scored token by token
([`evals/long_context.py`](../evals/long_context.py)). Mean loss in nats:

| Mode | Tokens 1 to 1,024 | Tokens 1,025 to 16,384 | All |
|---|---:|---:|---:|
| Reset the state every 1,024 tokens | 3.698 | 4.024 | 4.004 |
| One stream, raw trained model | 3.698 | **6.909** | 6.709 |
| One stream, stabiliser after 1,024 (default) | 3.698 | **3.926** | 3.912 |
| One stream, stabiliser from token 0 | 3.782 | 3.925 | 3.916 |
| One stream, head-0 decay only (after 1,024) | 3.698 | 6.581 | 6.401 |
| One stream, TTT relaxation only (after 1,024) | 3.698 | 4.125 | 4.098 |

The raw model degrades from about 3,000 tokens. Two of its states never decay, so they grow
without bound; this is a training-time precision accident. The inference-time stabiliser
fixes it. [LONG_CONTEXT.md](LONG_CONTEXT.md) has the diagnosis, the fix, the chart and its
limits.

## 4. Which TTT layers matter

[`evals/ttt_ablation.py`](../evals/ttt_ablation.py): set the TTT inner learning rate η to 0
in some layers. That layer then outputs W₀θ, a fixed linear map with no test-time learning.
The loss is measured on 32 windows × 1,024 tokens of WikiText-103 test.

![TTT ablation](../assets/ttt_ablation.png)

| Configuration | Loss | Change |
|---|---:|---:|
| Released model (all TTT layers on) | 4.0378 | |
| Layer 0 off (trained η = 0.064) | 7.9336 | **+3.896** |
| Layer 7 off (trained η = 0.059) | 4.2025 | **+0.165** |
| Any one of layers 1 to 6 or 8 to 11 off (trained η ≤ 0.002) | 4.0361 to 4.0438 | −0.002 to +0.006 |
| Only layers 0 and 7 on | 4.0446 | +0.007 |
| All 12 off | 7.7386 | +3.701 |

The model depends heavily on the test-time update in layer 0, somewhat in layer 7, and
hardly at all in the other ten layers. Those ten hold 71% of the recurrent state
(22.5 of 31.5 MB). Turning them off would shrink the state to 9 MB for about 0.007 nats.
This measures how the trained model uses TTT. It does not say what a model trained without
TTT would reach.

## 5. Parallel and recurrent forms agree

[`evals/parallel_vs_recurrent.py`](../evals/parallel_vs_recurrent.py), with the released
weights, comparing one parallel pass over 4,096 tokens of WikiText-103 with token-by-token
recurrent decoding:

| Tokens | Max logit difference | Top-1 agreement | Loss, parallel | Loss, recurrent |
|---|---:|---:|---:|---:|
| 0 to 1,024 | 1.6e-4 | 100% | 3.6980 | 3.6980 |
| 1,024 to 2,048 | 1.3e-3 | 100% | 3.8651 | 3.8651 |
| 2,048 to 3,072 | 2.9e-3 | 100% | 3.7104 | 3.7104 |
| 3,072 to 4,096 | 1.7e-3 | 100% | 3.9915 | 3.9915 |

The remaining differences come from float rounding and the 1e-6 floor on the parallel decay
matrix. [`tests/test_equivalence.py`](../tests/test_equivalence.py) runs the same checks on a
small random model, plus prefill-then-decode against parallel, as unit tests.

## 6. Tokenizer: Sparrow-64k

[`evals/tokenizer_fertility.py`](../evals/tokenizer_fertility.py): tokens per
whitespace-separated word on the FLORES-200 `devtest` split (1,012 parallel sentences per
language). Lower is better.

![tokenizer fertility](../assets/tokenizer_fertility.png)

| Tokenizer | Vocabulary | English | Hindi | Marathi | Bengali | Tamil | Telugu |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Sparrow-64k** | 64,175 | 1.41 | 1.41 | 1.76 | 1.78 | 2.19 | 2.08 |
| Sarvam-1 | 68,096 | 1.44 | 1.40 | 1.78 | 2.06 | 2.17 | 2.14 |
| OpenAI o200k_base | 200,019 | 1.23 | 1.65 | 2.57 | 2.34 | 3.17 | 3.06 |
| OpenAI cl100k_base | 100,277 | 1.24 | 5.05 | 7.22 | 8.08 | 12.39 | 13.30 |
| GPT-2 | 50,257 | 1.24 | 7.82 | 11.17 | 13.25 | 25.05 | 20.71 |

- Sparrow-64k is on par with Sarvam-1, a tokenizer built for Indian languages, and better on
  Bengali.
- It needs 15 to 32% fewer tokens than o200k_base on the five Indic languages, with a third
  of the vocabulary.
- On English it needs 13 to 15% more tokens than the OpenAI tokenizers.
- **Caveats:**
  - Its NFKC normalisation is not lossless. Only 40% of Bengali and 90% of Hindi sentences
    decode back to the identical string; other languages are at 99% or more. NFKC
    canonicalises some sequences, so decoded text can differ in its Unicode code points even
    when it looks identical.
  - Code is not round-tripped exactly, because of the Metaspace whitespace handling.
  - The released 154M model uses the GPT-2 tokenizer. Sparrow-64k was built afterwards for
    Indic and medical models and has not been used to train a released model.

## 7. Validation loss: 2.9151

The training script evaluated every 250 steps on about 655k tokens sampled from a held-out
0.5% split of each source in the training mix. The best value, **2.9151 at step 248,750**,
is the checkpoint released here. Two caveats:

- It is the minimum of many noisy evaluations, so it is slightly optimistic.
- It is measured on this model's own data mix, so it cannot be compared with other models.
  Use sections 1 to 4 for that.

## Reproduce

```bash
pip install -r requirements.txt lm-eval==0.4.9.1 matplotlib
python evals/lm_eval_harness.py sparrow weights/sparrow-154m-base.safetensors results/lm_eval_sparrow_154m.json
python evals/lm_eval_harness.py hf gpt2 results/lm_eval_gpt2.json
LM_EVAL_BS=4 python evals/lm_eval_harness.py hf EleutherAI/pythia-160m results/lm_eval_pythia_160m.json
python evals/memory_latency.py --out results/memory_latency_cpu.json
python evals/long_context.py --tokens 16384 --out results/long_context_wikitext103.json
python evals/long_context.py --tokens 16384 --variants head0_decay_only,ttt_relax_only --out results/long_context_components_wikitext103.json
python evals/ttt_ablation.py --windows 32 --out results/ttt_ablation_wikitext103.json
python evals/parallel_vs_recurrent.py --tokens 4096 --out results/parallel_vs_recurrent_4096.json
python evals/tokenizer_fertility.py --flores <path to flores200 devtest> --out results/tokenizer_fertility_flores200.json
python scripts/make_charts.py
```

Run times on the M4 Pro: lm-eval about 22 minutes for Sparrow (MPS), long-context about
13 minutes (CPU), the rest a few minutes each.
