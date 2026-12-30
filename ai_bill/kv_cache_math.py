"""Napkin maths behind "The AI Bill #1", a LinkedIn post and carousel.

Every number in the post and the carousel comes from this file, in the same
order as the slides. Model shapes are copied from each model's public
config.json or model card (checked 30 Dec 2026). For Elon Musk's "3.6T looped"
model only his own public words are used. My token counts come from my own
Claude Code logs, measured with measure_sessions.py (run it on yours).
Nothing here is any company's real bill: Anthropic and xAI don't publish
their costs. Sources and assumptions: README.md.

Change an assumption, then rerun:
    python3 kv_cache_math.py
"""

import math

GB = 1e9

# Public model configurations (Hugging Face config.json)
QWEN = dict(name="Qwen2.5-14B-Instruct-1M", layers=48, q_heads=40, kv_heads=8, head_dim=128,
            params=14.7e9, max_ctx=1_010_000)
LLAMA70 = dict(name="Llama 3.1 70B", layers=80, q_heads=64, kv_heads=8, head_dim=128,
               params=70.6e9, max_ctx=131_072)
LLAMA1 = dict(name="Llama 3.2 1B", layers=16, q_heads=32, kv_heads=8, head_dim=64,
              params=1.24e9, max_ctx=131_072)
# DeepSeek-V3 caches one compressed vector per layer (multi-head latent attention)
DEEPSEEK = dict(name="DeepSeek-V3", layers=61, kv_lora_rank=512, rope_dim=64, params=671e9)

# Elon Musk's "3.6T looped" model. His words, on X, 22 Dec 2026
# (https://x.com/elonmusk/status/2135246488980639990):
#   "The 3.6T looped starts training end of week."
#   "Too big to serve efficiently, but it will be a great teacher / RL evaluator."
# Assumed: 3.6T counts parameters. "Looped" means the layers run more than once per
# token; outlets report two passes (k=2), Musk's posts don't say. Not disclosed:
# mixture of experts or dense, active parameters, layers, heads. So the work below
# counts weights only (attention can't be worked out), and its notes are unknown.
GIANT = dict(name='Musk\'s "3.6T looped"', params=3.6e12, passes=(1, 2))

# Mixture of experts: the share of its weights a model uses for each token,
# from each model's own card (verbatim quotes in README.md)
MOE_SHARE = {
    "Kimi K2": 32 / 1000,            # 32B activated of 1T
    "gpt-oss-120b": 5.1 / 117,       # 5.1B active of 117B
    "DeepSeek-V3": 37 / 671,         # 37B activated of 671B
    "Qwen3-235B-A22B": 22 / 235,     # 22B activated of 235B
    "Grok-1": 0.25,                  # xAI: "25% of the weights active on a given token"
    "Mixtral 8x7B": 12.9 / 46.7,     # 12.9B per token of 46.7B
}

# My own Claude Code logs (36 sessions, 19 May to 20 Dec 2026, thinking on high or
# max effort), measured on 30 Dec 2026 with: python3 measure_sessions.py
MY_SESSIONS = dict(calls=30_416, sessions=36, lines=171_717, new=206_939_727, cached=7_148_578_011,
                   written=43_898_815, pairs_kept=5.6345103e13, pairs_reread=1.4860980e15,
                   median_context=172_266, max_context=995_577, visible_share=0.2504,
                   median_session_per_2k=58.57e6, sessions_1k_lines=16)

# The model card of Qwen2.5-14B-Instruct-1M, verbatim, for 1M-token sequences
QWEN_CARD_VRAM_GB = 320       # "At least 320GB VRAM (total across GPUs)"

# Sparrow, measured (results/memory_latency_cpu.json in this repository, made by evals/memory_latency.py).
# CPU, fp32, MB = 2**20 bytes. The transformer is GPT-2 small (124M, plain multi-head attention).
SPARROW_STATE_MB = 31.5
GPT2_KV_MB_AT_32K = 2306.5

# Assumptions: change freely
BYTES = 2                     # 16-bit numbers (bf16), as the configs ship
GPU_GB = 80                   # NVIDIA H100 SXM
GPUS_PER_SERVER = 8
PEAK_FLOPS = 989e12           # H100 dense bf16
UTILISATION = 0.40            # share of peak actually achieved (costs scale with 1 / this)
USD_PER_GPU_HOUR = 3.89       # median on-demand H100 price, flopper.io, 29 Dec 2026 (32 providers)
USD_PER_GPU_HOUR_LOW = 2.00   # lowest on-demand H100 price on the same page
INR_PER_USD = 92              # FBIL reference rate was 92.35 on 21 Dec 2026
PHONE_RAM_GB = 8              # a mid-range phone, RAM shared with Android and every app

SHORT = 1_000                 # a short question and answer (500 tokens in, 500 out)
LONG = 1_000_000              # a 1M-token document, read once
LINES = 2_000                 # lines of code, for the coding bill


def notes_bytes_per_token(m, kv_heads=None):
    """The KV cache: a key and a value per token, per layer, per key/value head."""
    return 2 * m["layers"] * (kv_heads or m["kv_heads"]) * m["head_dim"] * BYTES


def notes_gb(m, tokens, bytes_per_number=BYTES, kv_heads=None):
    return notes_bytes_per_token(m, kv_heads) * tokens / GB * bytes_per_number / BYTES


def weights_gb(m, bytes_per_number=BYTES):
    return m["params"] * bytes_per_number / GB


def attention_ops(m, pairs):
    """Standard attention: 4 x q_heads x head_dim operations per layer for each
    (token, earlier token) pair it compares."""
    return 4 * m["q_heads"] * m["head_dim"] * m["layers"] * pairs


def read_flops(m, n):
    """Work to read n tokens: every weight once per token, plus causal attention
    (n tokens make about n * n / 2 pairs)."""
    return 2 * m["params"] * n, attention_ops(m, n * n / 2)


def gpu_seconds(flops):
    return flops / (PEAK_FLOPS * UTILISATION)


def inr(usd):
    return usd * INR_PER_USD


def rupees(flops, usd_per_hour=USD_PER_GPU_HOUR):
    return inr(gpu_seconds(flops) / 3600 * usd_per_hour)


def job_bill(t, scale=1.0):
    """Price an agent's measured workload t (see measure_sessions.py), times scale.
    Notes kept: the weights process only new and written tokens; cached tokens cost
    attention only. Re-reading: every call reprocesses its whole context."""
    kept = (t["new"] + t["written"]) * scale
    reread = (t["new"] + t["cached"] + t["written"]) * scale
    Q = QWEN
    w, a = 2 * Q["params"] * kept, attention_ops(Q, t["pairs_kept"] * scale)
    r = 2 * Q["params"] * reread + attention_ops(Q, t["pairs_reread"] * scale)
    out = [f"{Q['name']} (dense, open): Rs {rupees(w + a):,.0f} with notes kept (attention {a / (w + a):.0%}"
           f" of the work); Rs {rupees(r):,.0f} re-reading everything at every step ({r / (w + a):.0f}x)",
           f"   its notes for the median call: {notes_gb(Q, t['median_context']):.0f} GB;"
           f" for the largest: {notes_gb(Q, t['max_context']):.0f} GB"]
    G = GIANT
    p = max(G["passes"])
    dense = 2 * G["params"] * p * kept
    out.append(f"{G['name']}, {p} passes per token, weights only (its attention is unknown: floors):")
    out.append(f"   dense: at least Rs {rupees(dense):,.0f} with notes kept;"
               f" Rs {rupees(2 * G['params'] * p * reread):,.0f} re-reading")
    for name, share in sorted(MOE_SHARE.items(), key=lambda x: x[1]):
        out.append(f"   using {share:5.1%} of its weights per token, like {name}: at least Rs {rupees(dense * share):,.0f}")
    return out


def report():
    Q = QWEN
    w, n1m = weights_gb(Q), notes_gb(Q, LONG)
    total = w + n1m
    lw, la = read_flops(Q, LONG)
    sw, sa = read_flops(Q, SHORT)
    long_s, short_s = gpu_seconds(lw + la), gpu_seconds(sw + sa)

    t = MY_SESSIONS
    s = LINES / t["lines"]
    read = t["new"] + t["cached"]
    print(f"SLIDE 1 · THE RECEIPT: {LINES:,} LINES OF AI-WRITTEN CODE (my Claude Code logs)")
    print(f"   {t['sessions']} sessions, {t['calls']:,} model calls, {t['lines']:,} lines of code;"
          f" {read / 1e9:.2f}B tokens read, {t['written'] / 1e6:.1f}M written")
    print(f"   per {LINES:,} lines: read {read * s / 1e6:.1f}M ({t['cached'] / read:.0%} from cache),"
          f" written {t['written'] * s / 1e3:.0f}K (~{1 - t['visible_share']:.0%} thinking, rough)")
    print(f"   {read / t['written']:.0f} tokens read for every token written;"
          f" median session ({t['sessions_1k_lines']} with 1,000+ lines): {t['median_session_per_2k'] / 1e6:.0f}M tokens")
    print(f"   context per call: median {t['median_context']:,}, largest {t['max_context']:,}")
    for line in job_bill(t, s):
        print("   " + line)

    b = notes_bytes_per_token(Q)
    print("\nSLIDE 2 · NOTES PER TOKEN")
    print(f"   2 x {Q['layers']} layers x {Q['kv_heads']} heads x {Q['head_dim']} numbers x {BYTES} bytes"
          f" = {b:,} bytes = {b / 1e6:.2f} MB; x {LONG:,} = {n1m:.1f} GB")

    print("\nSLIDE 3 · NOTES GROW WITH EVERY TOKEN; THE MODEL DOESN'T")
    for n in (1_000, 32_000, 128_000, 1_000_000):
        print(f"   {n:>9,} tokens: {notes_gb(Q, n):7.2f} GB")
    print(f"   notes outweigh the model at {w * GB / b:,.0f} tokens")

    free = GPU_GB * GPUS_PER_SERVER - w
    print(f"\nSLIDE 4 · ONE {GPUS_PER_SERVER}-GPU SERVER ({GPU_GB * GPUS_PER_SERVER} GB, {free:.1f} GB free after the model)")
    for n in (1_000, 32_000, 128_000, 1_000_000):
        print(f"   {n:>9,} tokens each: {int(free // notes_gb(Q, n)):,} chats")

    d_attn = Q["q_heads"] * Q["head_dim"]
    print("\nSLIDE 5 · READING GETS HARDER FASTER (standard attention)")
    for n in (1_000, 32_000, 128_000, 250_000, 500_000, 750_000, 1_000_000):
        nw, na = read_flops(Q, n)
        print(f"   {n:>9,} tokens: model {gpu_seconds(nw) / 60:6.2f} min, attention {gpu_seconds(na) / 60:6.2f} min")
    print(f"   attention overtakes the model at {Q['params'] / (d_attn * Q['layers']):,.0f} tokens")
    print(f"   {LONG // SHORT:,}x the tokens -> {(lw + la) / (sw + sa):,.0f}x the work;"
          f" attention is {la / (lw + la):.0%} of reading 1M tokens")

    print(f"\nSLIDE 6 · THE RECEIPT: ONE {LONG:,}-TOKEN PROMPT ({Q['name']})")
    print(f"   the model itself             {w:6.1f} GB")
    print(f"   notes on the prompt          {n1m:6.1f} GB  ({n1m / w:.1f}x the model)")
    print(f"   memory needed                {total:6.1f} GB  -> {math.ceil(total / GPU_GB)} H100s of {GPU_GB} GB")
    print(f"   model card: at least {QWEN_CARD_VRAM_GB} GB    -> {math.ceil(QWEN_CARD_VRAM_GB / GPU_GB)} H100s")
    print(f"   GPU time to read it          {long_s / 60:6.1f} GPU-minutes")
    for label, price in (("median", USD_PER_GPU_HOUR), ("lowest", USD_PER_GPU_HOUR_LOW)):
        usd = long_s / 3600 * price
        print(f"   GPU rent at the {label} price (${price}/h): ${usd:.2f} = Rs {inr(usd):.0f}")
    hold = n1m / GPU_GB * USD_PER_GPU_HOUR / 60
    print(f"   keeping its notes on GPUs: {n1m / GPU_GB:.2f} GPUs = Rs {inr(hold):.1f} a minute")
    s_usd = short_s / 3600 * USD_PER_GPU_HOUR
    print(f"   a short question: {notes_gb(Q, SHORT):.2f} GB of notes, {short_s:.2f} GPU-seconds,"
          f" Rs {inr(s_usd):.4f} ({inr(s_usd) * 100:.2f} paise)")

    P = LLAMA1
    print(f"\nSLIDE 7 · ON A PHONE: {P['name']} (made for phones; officially up to {P['max_ctx']:,} tokens)")
    print(f"   model: {weights_gb(P):.2f} GB in 16-bit, {weights_gb(P, 0.5):.2f} GB in 4-bit")
    for n in (128_000, 1_000_000):
        print(f"   notes at {n:>9,} tokens: {notes_gb(P, n):5.2f} GB 16-bit, {notes_gb(P, n, 1):5.2f} GB 8-bit,"
              f" {notes_gb(P, n, 0.5):5.2f} GB 4-bit")
    print(f"   phone RAM {PHONE_RAM_GB} GB in total, shared with everything else")

    ds = (DEEPSEEK["kv_lora_rank"] + DEEPSEEK["rope_dim"]) * DEEPSEEK["layers"] * BYTES
    print("\nSLIDE 8 · DESIGN MATTERS MORE THAN SIZE (notes for 1M tokens, 16-bit)")
    for m in (LLAMA70, QWEN, LLAMA1):
        print(f"   {m['name']:24s} {m['params'] / 1e9:6.1f}B params: {notes_gb(m, LONG):6.1f} GB")
    print(f"   {'DeepSeek-V3 (MLA)':24s} {DEEPSEEK['params'] / 1e9:6.1f}B params: {ds * LONG / GB:6.1f} GB"
          f" = {ds * LONG / GB / n1m:.0%} of Qwen 14B's, with {DEEPSEEK['params'] / Q['params']:.0f}x the parameters")
    print(f"   without grouped-query attention ({Q['q_heads']} key/value heads, not {Q['kv_heads']}),"
          f" Qwen's notes at 1M would be {notes_gb(Q, LONG, kv_heads=Q['q_heads']):.0f} GB")

    G = GIANT
    print(f"\nSLIDE 9 · THE GIANTS: {G['name']} (public: its size, and that it loops)")
    for bits in (16, 8, 4):
        tb = G["params"] * bits / 8 / 1e12
        print(f"   weights in {bits:2d}-bit: {tb:.1f} TB = {math.ceil(tb * 1000 / GPU_GB)} H100s"
              " (mixture of experts or not: every weight must be stored)")
    for p in G["passes"]:
        ops = 2 * G["params"] * p                 # dense: every weight, every pass
        cost = rupees(ops * SHORT)                # attention left out: unknown, small at 1K tokens
        print(f"   {p} pass(es) per token, dense: {ops:.2e} operations per token"
              f" = {ops / (2 * Q['params']):.0f}x Qwen 14B's model work")
        print(f"      a short question ({SHORT:,} tokens): {gpu_seconds(ops * SHORT):.1f} GPU-seconds = Rs {cost:.2f}"
              f" (Qwen 14B: Rs {inr(s_usd):.4f})")
        print(f"      1M-token prompt, weights only: at least {gpu_seconds(ops * LONG) / 3600:.1f} GPU-hours"
              f" = Rs {rupees(ops * LONG):,.0f}")
    two = rupees(2 * G["params"] * max(G["passes"]) * SHORT)
    shares = sorted(MOE_SHARE.values())
    print(f"   a short question, {max(G['passes'])} passes, as a mixture of experts:"
          f" like Grok-1 ({MOE_SHARE['Grok-1']:.0%}) Rs {two * MOE_SHARE['Grok-1']:.2f};"
          f" across the open models above ({shares[0]:.1%} to {shares[-1]:.1%}) Rs {two * shares[0]:.2f}"
          f" to Rs {two * shares[-1]:.2f}")
    print(f"   {LINES:,} lines of code: see slide 1. Notes per token: can't be worked out (design not published)")

    print("\nSLIDE 10 · FIVE WAYS TO SHRINK THE BILL (no new numbers)")

    print("\nSLIDE 11 · SPARROW: FIXED MEMORY, NO KV CACHE (measured)")
    print(f"   {SPARROW_STATE_MB} MB at every length vs GPT-2 small's KV cache {GPT2_KV_MB_AT_32K:,} MB"
          f" at 32,768 tokens ({GPT2_KV_MB_AT_32K / SPARROW_STATE_MB:.0f}x)")


if __name__ == "__main__":
    report()
