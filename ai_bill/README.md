# The AI Bill

Napkin maths behind *The AI Bill*, a series of LinkedIn posts on what running AI
models takes: memory, compute and rupees. Every number in a post comes from a
script in this folder, so you can check it, change an assumption, or run it on
your own data. Spot a mistake? Open an issue and I'll correct it publicly.

## #1: 2,000 lines of AI-written code, itemised

| File | What it does |
|---|---|
| `kv_cache_math.py` | Every number in the post and its 11 slides, in slide order |
| `measure_sessions.py` | Counts your own Claude Code tokens and lines of code, then prices them the same way |

```bash
python3 kv_cache_math.py
python3 measure_sessions.py          # reads ~/.claude/projects and prints numbers only
```

Python 3.8 or later, standard library only. Change any assumption at the top of
`kv_cache_math.py` and rerun.

### Formulas

- **Notes (the KV cache) per token** = 2 (a key and a value) × layers × key/value heads × head size × bytes per number.
- **Work per token** = 2 × the parameters it uses, plus attention: 4 × query heads × head size × layers operations for every (token, earlier token) pair it compares. Reading *n* tokens makes about *n*²/2 pairs.
- **GPU time** = work ÷ (989 TFLOPS × 40%): one H100 at 40% of its dense bf16 peak.
- **Rent** = GPU time × $3.89 per H100-hour × ₹92 per $.

### The coding bill (slide 1)

Counted with `measure_sessions.py` from my own Claude Code logs on 30 Dec 2026:
36 sessions from 19 May to 20 Dec 2026, mostly thinking on high or max effort,
sub-agents included.

- 30,416 model calls; 171,717 lines written to code files; 7.36 billion tokens read, 97.2% of them from the prompt cache; 43.9 million tokens written.
- Per 2,000 lines: 85.7M tokens read and 511K written, 168 read for every one written. The median session (16 sessions wrote 1,000+ lines) used 59M.
- Half the calls carried more than 172,000 tokens of context; the largest carried 995,577.
- **Notes kept** prices only the new and written tokens through the weights, plus attention over everything cached. **Re-reading** reprocesses each call's whole context, as if there were no cache.
- **Lines of code** count every line the Write and Edit tools typed into a code or markup file (`.py`, `.js`, `.html`, `.css`, ...), unchanged context lines included, so the count flatters the agent.
- **The thinking share** (~75%) is rough: tokens written minus the visible text and tool input, at about 3.5 characters per token.
- These are token counts priced on open models' designs, not what any provider pays or charges.

### Sources (checked 30 Dec 2026)

| Figure | Source |
|---|---|
| Qwen2.5-14B-Instruct-1M: 48 layers, 40 query heads, 8 key/value heads, head size 128, 14.7B parameters, up to 1,010,000 tokens; the card asks for at least 320 GB of GPU memory for 1M-token sequences | [config.json](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-1M/raw/main/config.json), [model card](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-1M) |
| Llama 3.1 70B and Llama 3.2 1B shapes | config.json mirrors of Meta's files: [70B](https://huggingface.co/unsloth/Meta-Llama-3.1-70B-Instruct/raw/main/config.json), [1B](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/raw/main/config.json) |
| DeepSeek-V3: 671B parameters, 37B activated per token, 61 layers, latent attention of rank 512 plus 64 | [model card](https://huggingface.co/deepseek-ai/DeepSeek-V3), [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json) |
| Mixture-of-experts shares: Kimi K2 uses 32B of 1T; gpt-oss-120b 5.1B of 117B; Qwen3-235B-A22B 22B of 235B; Mixtral 8x7B 12.9B of 46.7B | [Kimi K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct), [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b), [Qwen3-235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B), [Mixtral](https://mistral.ai/news/mixtral-of-experts) |
| Grok-1, xAI's open model: 314B parameters, a mixture of 8 experts with 2 used per token, a quarter of its weights | [xai-org/grok-1](https://github.com/xai-org/grok-1); xAI's release post, 17 Mar 2024 (x.ai/news/grok-os) |
| Elon Musk's 3.6T looped model: it was to start training at the end of that week; "too big to serve efficiently"; meant as a teacher and RL evaluator | [Musk on X, 22 Dec 2026](https://x.com/elonmusk/status/2135246488980639990) |
| Two passes per token (k = 2) | Reported by outlets such as [Analytics India Magazine](https://analyticsindiamag.com/ai-news/thanks-to-c-musk-says-spacexai-can-train-36t-ai-model-in-20-days); I couldn't find it in Musk's own words |
| H100: 80 GB, 989 TFLOPS dense bf16 (1,979 with sparsity) | [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/) |
| $3.89 median on-demand H100-hour across 32 providers; $2.00 lowest | [flopper.io](https://flopper.io/pricing/nvidia-h100), 29 Dec 2026 |
| ₹92 per $ | FBIL reference rate, 92.35 on 21 Dec 2026 |
| Sparrow: 31.5 MB at every length; GPT-2 small's KV cache 2,306.5 MB at 32,768 tokens (CPU, fp32) | [results/memory_latency_cpu.json](../results/memory_latency_cpu.json), made by [evals/memory_latency.py](../evals/memory_latency.py) |

### Not included

- The 3.6T model's attention and notes: its layers and heads aren't published, so its figures count weights only and are floors. Whether it is dense or a mixture of experts isn't public either; the post shows both.
- The memory rent for holding notes between steps, working memory, batching, networking and power. GPU rent only.
- Any provider's real prices or costs.

### Corrections

None yet. Fixes will be logged here with the date.
