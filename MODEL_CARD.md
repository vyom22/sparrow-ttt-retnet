# Model card: Sparrow 154M base

| | |
|---|---|
| Model | Sparrow 154M base (`sparrow-154m-base.safetensors`) |
| Architecture | TTT-RetNet: 12 blocks of Multi-Scale Retention + TTT-Linear + SwiGLU. No attention, no KV cache ([ARCHITECTURE.md](docs/ARCHITECTURE.md)) |
| Parameters | 151,937,292 |
| Type | Base (pre-trained) language model. **Not** instruction-tuned, **not** safety-tuned |
| Language | English |
| Tokenizer | GPT-2 BPE (`tiktoken` `gpt2`, 50,257 tokens) |
| Context | Trained on 1,024-token sequences. Generation is recurrent, so memory stays constant at any length; see [LONG_CONTEXT.md](docs/LONG_CONTEXT.md) for quality beyond 1,024 |
| Weights | bfloat16 safetensors, 304 MB, SHA-256 `c0480b2d5b5111327d14ee53fd2549737745c670b05c43fc2b2bbda309ebfa7e` |
| Trained | March 2026 |
| Released | December 2026 |
| Author | Vyom, independent |
| License | Apache-2.0 (code and weights). See [Training data](#training-data) for terms attached to parts of the data |

## Intended use

- Research on alternatives to the transformer: recurrent and linear-attention language models,
  and test-time training layers.
- A working, fully open baseline for small TTT and retention models: training code,
  evaluation code and the failure cases are all included.
- Teaching: the code is small enough to read end to end, and the parallel and recurrent forms
  are tested against each other.

## Out-of-scope use

- **Not for medical use.** About a quarter of the training mix was medical text. That does not
  make the model's medical output accurate. It will state wrong facts fluently. Do not use it
  for diagnosis, treatment or any health decision.
- Anything where factual accuracy, safety or fairness matters. The model has had no
  instruction tuning, no preference tuning and no safety filtering of its outputs.
- Languages other than English. The GPT-2 tokenizer splits Indic scripts into 8 to 25 tokens
  per word, and the training data was English.

## How to use

```python
from sparrow.inference import load_model, generate

model = load_model("weights/sparrow-154m-base.safetensors")      # fp32 on CPU by default
print(generate(model, "The history of the printing press", max_new_tokens=60, seed=0))
```

The prompt is processed in one parallel pass, up to 1,024 tokens, and the rest token by
token. Memory use is about 31.5 MB of recurrent state plus the weights, whatever the
length. Past 1,024 tokens a small inference-time stabiliser is on by default; pass
`stabilize_after=None` for the raw trained model.

## Training data

The model was trained on a fixed mixture, sampled per sequence by weight:

| Share | Source | Hugging Face datasets used by `training/prepare_data.py` |
|---:|---|---|
| 40% | Web text | `HuggingFaceFW/fineweb` (sample-10BT) |
| 20% | Filtered web text | `mlfoundations/dclm-baseline-1.0` (fallback: RedPajama C4) |
| 25% | Medical text | `qiaojin/PubMedQA`, `GBaker/MedQA-USMLE-4-options`, `medalpaca/medical_meadow_mediqa`, `ccdv/pubmed-summarization` |
| 15% | Instruction-style dialogue | `teknium/OpenHermes-2.5`, `yahma/alpaca-cleaned` (fallback: `databricks/databricks-dolly-15k`) |

- **Pool size.** The data build recorded in the training log has 1.82B unique tokens
  (FineWeb 796M, DCLM 398M, medical 467M, dialogue 161M). The run trained on 16.3B tokens,
  so if it used that build it saw the average token about 9 times, and the dialogue data
  about 15 times. The size of the build used for the final run was not recorded.
- **Sampling and validation.** Sequences are drawn at random offsets. Sequences with fewer
  than 10% unique tokens are rejected and redrawn. The last 0.5% of each source is held out
  for validation.
- **Terms attached to parts of the data.** Alpaca is released under CC BY-NC 4.0 and was
  generated with an OpenAI model. OpenHermes-2.5 consists largely of GPT-4 outputs.
  Whether such terms carry over to model weights is not settled. If you plan commercial use,
  check whether they apply to you. Each dataset's own card has its license.
- **No filtering beyond the sources' own.** No personal-data scrubbing and no toxicity
  filtering were done beyond what the sources did themselves.

## Training procedure

| | |
|---|---|
| Hardware | 2× NVIDIA H200, PyTorch DDP |
| Tokens | 248,750 steps × 65,536 tokens (16 sequences × 2 micro-batches × 2 GPUs × 1,024) ≈ 16.3B |
| Compute | ≈ 1.5 × 10¹⁹ FLOPs (6·N·D estimate) |
| Optimiser | AdamW, β = (0.9, 0.95), ε = 1e-6, weight decay 0.1, gradient clip 1.0 |
| Learning rate | 2,000 warm-up steps to 3e-4, then cosine toward 3e-5 over a 400k-step schedule (1.15e-4 at the released step). Gradients of the TTT inner learning rates η scaled by 0.1 |
| Precision | bfloat16 weights and activations; retention scores, the decay matrix, the whole TTT update and the output head in float32 |
| Stability | Skip any step whose loss exceeds 1.15× its moving average, reset Adam after 3 such steps in a row, roll back to the last checkpoint after 50 |
| Checkpoint selection | Lowest validation loss among evaluations every 250 steps: **2.9151 at step 248,750**. Training continued to step 259,360 without improving |

The training script in [`training/`](training) reconstructs the one used: the exact copy from
the H200 machine was not preserved. [TRAINING_JOURNEY.md](docs/TRAINING_JOURNEY.md) explains
what was reconstructed and how it was checked.

## Evaluation

Zero-shot, lm-evaluation-harness 0.4.9.1, the same script and machine for every model. Full
tables, standard errors and methodology are in [RESULTS.md](docs/RESULTS.md).

| | ARC-Easy | HellaSwag (norm) | PIQA | LAMBADA | WikiText-2 word ppl | Training tokens |
|---|---:|---:|---:|---:|---:|---:|
| **Sparrow 154M** | 42.6 | 29.0 | 61.8 | 21.5 | 66.2 | 16.3B |
| GPT-2 124M | 43.8 | 31.1 | 62.9 | 32.6 | 37.4 | (WebText) |
| Pythia 160M | 43.6 | 30.3 | 62.3 | 35.4 | 33.1 | 300B |

The models were trained on different data and amounts of data, so this is context, not a
controlled architecture comparison.

## Limitations

- **Behind small transformers on next-word prediction.** It trails GPT-2 small and
  Pythia-160M on LAMBADA and WikiText by a wide margin, and by 1 to 2 points on the
  multiple-choice tasks.
- **Long inputs need the stabiliser.** Two internal states never decay, because of a
  bfloat16 rounding accident during training. Without the inference-time stabiliser, quality
  degrades from about 3,000 tokens, and by 8,000 tokens the loss is 3 nats above normal. With
  it, the loss stays flat to at least 16,384 tokens on WikiText-103. That is an inference-time patch, not long-context training, so long-range
  recall beyond 1,024 tokens is untested.
- **Only 2 of 12 TTT layers are used.** The test-time update matters in layers 0 and 7 and
  barely at all in the other ten ([RESULTS.md](docs/RESULTS.md#4-which-ttt-layers-matter)).
- **Usual base-model risks.** It generates fluent, confident text that is often wrong. It
  reproduces biases in web text. It can continue harmful or offensive prompts.

## Citation

See [`CITATION.cff`](CITATION.cff).
