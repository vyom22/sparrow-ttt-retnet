# Sparrow: a 154M-parameter language model without attention

Sparrow is a **TTT-RetNet**: a decoder-only language model whose layers mix tokens with
[Retention](https://arxiv.org/abs/2307.08621) and [TTT-Linear](https://arxiv.org/abs/2407.04620)
instead of softmax attention. It trains in parallel like a transformer, and generates like an
RNN: **31.5 MB of state per conversation, at any context length, with no KV cache.**

I designed and built it on my own between February and May 2026. It started in Apple MLX on a
MacBook, moved to PyTorch, and was trained on 16.3B tokens on two rented NVIDIA H200 GPUs.
This repository has everything:

- the weights;
- the model, training and evaluation code;
- the tokenizer I built for Indian languages;
- the training logs;
- an honest account of what worked, what broke, and what I found while preparing this release.

![memory and latency](assets/memory_latency.png)

## At a glance

| | |
|---|---|
| Parameters | 151.9M, 12 blocks of Retention → TTT-Linear → SwiGLU |
| Training | 16.3B tokens, 248,750 steps, 2× H200, best held-out loss 2.9151 |
| Generation memory | 31.5 MB of state whether the context is 1k or 32k tokens. A GPT-2-small KV cache is 2.3 GB at 32k |
| Benchmarks | Within 1 to 2 points of GPT-2 and Pythia-160M on ARC-Easy, HellaSwag and PIQA; clearly behind on LAMBADA and WikiText ([details](docs/RESULTS.md)) |
| Long context | Found a precision bug that breaks streams past ~3k tokens; an inference-time fix keeps the loss flat to 16k ([details](docs/LONG_CONTEXT.md)) |
| Tokenizer | Sparrow-64k: on par with Sarvam-1 on Hindi, Marathi, Bengali, Tamil and Telugu, and 15 to 32% fewer tokens than GPT-4o's tokenizer |
| License | Apache-2.0 |

## Quickstart

```bash
git clone https://github.com/vyom22/sparrow-ttt-retnet.git
cd sparrow-ttt-retnet
pip install -r requirements.txt
mkdir -p weights
curl -L -o weights/sparrow-154m-base.safetensors \
  https://github.com/vyom22/sparrow-ttt-retnet/releases/download/v1.0.0/sparrow-154m-base.safetensors
python -m sparrow.generate "The history of the printing press" --max_new_tokens 60 --seed 0
```

Or from Python:

```python
from sparrow.inference import load_model, generate

model = load_model("weights/sparrow-154m-base.safetensors")   # CPU, fp32; device="mps"/"cuda" also work
print(generate(model, "def fibonacci(n):", max_new_tokens=50, greedy=True))
```

```
def fibonacci(n):
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
```

It generates about 70 tokens per second on a laptop CPU (Apple M4 Pro, fp32). It is a
**base model**: it continues text rather than following instructions, and it is often
confidently wrong. Don't use it for anything that matters, and **never for medical advice**
(see the [model card](MODEL_CARD.md)).

## Why this architecture

A transformer keeps every past token's keys and values, so memory and per-token cost grow
with the conversation. Sparrow replaces attention with two layers that each have an exact
parallel form, used for training, and an exact recurrent form, used for generation:

- **Multi-Scale Retention** keeps a 128 × 128 matrix per head and decays it at a fixed rate
  per head. The six heads are designed to cover memories from about 10 to about 1,000 tokens.
- **TTT-Linear** makes the hidden state the weights of a small model. It takes one gradient
  step on every token it reads, so the state is trained on the context at inference time.

Each block applies retention, then TTT, then a SwiGLU MLP. The parallel and recurrent forms
agree to float precision on the trained weights (100% top-1 agreement over 4,096 tokens).
[ARCHITECTURE.md](docs/ARCHITECTURE.md) has the equations, the parameter budget and the
mixed-precision rules.

## Results

Zero-shot, lm-evaluation-harness 0.4.9.1. All three models were run by the same script on the
same machine:

| | ARC-Easy | HellaSwag | PIQA | LAMBADA | WikiText-2 ppl | Trained on |
|---|---:|---:|---:|---:|---:|---:|
| **Sparrow 154M** | 42.6 | 29.0 | 61.8 | 21.5 | 66.2 | 16.3B tokens |
| GPT-2 124M | 43.8 | 31.1 | 62.9 | 32.6 | 37.4 | WebText |
| Pythia 160M | 43.6 | 30.3 | 62.3 | 35.4 | 33.1 | 300B tokens |

This is context, not a controlled comparison: the three models had different data and very
different budgets. A quarter of Sparrow's data was medical text, which likely costs it on
LAMBADA and WikiText. [RESULTS.md](docs/RESULTS.md) has the standard errors, the method, and
the other experiments:

- memory and latency against a transformer;
- long-context streaming;
- per-layer TTT ablations;
- the tokenizer.

## What went wrong, and what I learned

Open-sourcing meant checking everything again. Three findings matter most:

1. **Long inputs broke, because of a rounding error.** The decay constant of one retention
   head was stored in bfloat16 and rounded from 0.999 to exactly 1.0, so that head never
   forgets. TTT-Linear in this form has no decay either. Past about 3,000 tokens both states
   are far larger than anything seen in training, and the loss climbs to about 9. An
   inference-time fix (restore the decay and relax the TTT state, but only after 1,024 tokens)
   keeps the loss flat to at least 16k tokens without touching the first 1,024.

   ![long context](assets/long_context.png)

2. **Only 2 of the 12 TTT layers use test-time learning.** Turning off TTT updates in layer 0
   costs +3.9 nats, and in layer 7 +0.16. In the other ten layers it costs almost nothing,
   although they hold 71% of the state.
3. **Behind small transformers on next-word prediction.** It is competitive on the
   multiple-choice tasks, but not on LAMBADA or WikiText.

[LESSONS.md](docs/LESSONS.md) covers what I'd do differently. Spoiler: check which buffers
`model.to(bfloat16)` touches.

## How it was built

| Phase | Hardware | What happened |
|---|---|---|
| Design | notebook | Retention + TTT-Linear hybrid at ~150M parameters |
| MLX prototype | MacBook (Apple M4 Pro) | About 1B tokens at ~1,500 tokens/s, through NaN cascades, gibberish output and a long bug hunt. Held-out loss 3.27 |
| PyTorch port | MacBook (MPS) | Every fix re-derived. Switch to bfloat16 with float32 islands |
| First GPU run | 2× A100 80GB | ~100k tokens/s, no loss spikes in the logged steps |
| Final run | 2× H200 | 16.3B tokens; best held-out loss 2.9151 at step 248,750 |
| Tokenizer | MacBook | Sparrow-64k: a 64k-vocabulary BPE trained on Hindi, Marathi, Bengali, Tamil, Telugu, Hinglish and medical text |

By the end of March the bug log had 46 entries: fp16 overflows, a GroupNorm that leaked
across time, a TTT residual computed against the wrong weights, and more.
[TRAINING_JOURNEY.md](docs/TRAINING_JOURNEY.md) tells the story. The raw logs are in
[`logs/`](logs) and the original MLX code is in [`mlx/`](mlx).

## Repository layout

```
sparrow/            the model: retention, TTT-Linear, xPos, inference, CLI (python -m sparrow.generate)
training/           data preparation, data loader, DDP training script (with --smoke test mode)
evals/              every experiment in docs/RESULTS.md
results/            raw JSON output of those experiments
tests/              parallel == recurrent equivalence, prefill, stabiliser, export round-trip
scripts/            checkpoint → safetensors export, chart rendering
tokenizer/          Sparrow-64k tokenizer, its build scripts and tests
mlx/                the original Apple MLX implementation (historical)
logs/               MLX training logs and the GPU run log
docs/               architecture, results, long context, training journey, lessons
```

## Tests and training

```bash
pip install pytest tokenizers
pytest tests                          # 9 model tests, a few seconds, no weights needed
pytest tokenizer/tests                # 18 tokenizer tests
python training/train.py --smoke      # tiny model on synthetic data, ~5 s on a laptop
```

To train from scratch, build the data with `python training/prepare_data.py` (see the notes
at its top about datasets that have since moved), then run:

```bash
torchrun --nproc_per_node 2 training/train.py
```

## Where this could go

Things I'd like to see, and would gladly review pull requests for:

- **Fix the root cause.** Train with a decaying head 0 and a TTT update with a forget gate,
  and keep decay constants in float32.
- **A matched transformer baseline.** The same data and budget, to separate architecture
  from data.
- **Why do only two TTT layers learn?** In the earlier MLX run every layer's inner learning
  rate η grew 9 to 39×. In the GPU run only two did. Something in the setup made the
  difference: batch size, residual clip, precision or data mix.
- **Long-range recall tests** (passkey, needle-in-a-haystack). The loss staying flat is not
  the same as using distant context.
- **A fused recurrent kernel** (Triton or Metal) for the per-token step.
- **Train on Indic text with Sparrow-64k.** The tokenizer is ready; the model isn't.

## Acknowledgements

This builds on:

- Retentive Networks: Sun et al., 2023, [arXiv:2307.08621](https://arxiv.org/abs/2307.08621)
- TTT layers: Sun et al., 2024, [arXiv:2407.04620](https://arxiv.org/abs/2407.04620)
- xPos: Sun et al., 2022, [arXiv:2212.10554](https://arxiv.org/abs/2212.10554)
- SwiGLU: Shazeer, 2020, [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)

It also relies on the open datasets listed in the [model card](MODEL_CARD.md), on EleutherAI's
lm-evaluation-harness and Pythia, on OpenAI's GPT-2 and `tiktoken`, and on Apple MLX and
PyTorch.

## Citation

```bibtex
@misc{sparrow2026,
  author  = {Vyom},
  title   = {Sparrow: a 154M-parameter TTT-RetNet language model},
  year    = {2026},
  howpublished = {\url{https://github.com/vyom22/sparrow-ttt-retnet}},
  note    = {Version 1.0.0}
}
```

## License

Apache-2.0 for the code and the weights. Parts of the training data carry their own terms;
see the [model card](MODEL_CARD.md#training-data).
