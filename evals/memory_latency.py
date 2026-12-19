"""
Decode cost vs context length: Sparrow's recurrent state vs a transformer KV cache.

    python evals/memory_latency.py --weights weights/sparrow-154m-base.safetensors \
        --out results/memory_latency_cpu.json

Sparrow: the released weights, recurrent decoding at positions 1k ... 32k.
Transformer: the GPT-2-small architecture (124M, 12 layers, d=768, 12 heads, full
multi-head KV cache) holding a cache of N tokens. Its weights and cache are random:
per-token decode cost depends on the architecture and cache length, not on what the
weights have learned (and the real GPT-2 cannot attend past 1,024 positions anyway).

Reports the bytes held for one conversation (recurrent state or KV cache) and the
median wall-clock time per generated token, both models in fp32 on the same device.
MB here means 2^20 bytes.

Caveat: modern transformers shrink the KV cache with grouped-query attention, sliding
windows or quantisation; this compares against the plain GPT-2-style cache.
"""
import argparse
import json
import statistics
import time

import torch

from common import DEFAULT_WEIGHTS
from sparrow.inference import State, load_model, step

CONTEXTS = [1024, 4096, 16384, 32768]
STEPS = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = args.device
    torch.set_grad_enabled(False)

    def sync():
        if device == "mps":
            torch.mps.synchronize()
        elif device.startswith("cuda"):
            torch.cuda.synchronize()

    # ── Sparrow ──
    sp = load_model(args.weights, device=device)
    rows = []
    for N in CONTEXTS:
        state = State.empty(len(sp.blocks))
        state.pos = N - 8
        tok = torch.tensor([[464]], device=device)
        for _ in range(8):                       # warm up and create real states
            tok = step(sp, tok, state).argmax(-1, keepdim=True)
        times = []
        for _ in range(STEPS):
            sync(); t0 = time.perf_counter()
            tok = step(sp, tok, state).argmax(-1, keepdim=True)
            sync(); times.append(time.perf_counter() - t0)
        rows.append({"context": N, "sparrow_state_mb": state.nbytes() / 2**20,
                     "sparrow_ms_per_token": statistics.median(times) * 1e3})
    del sp

    # ── Transformer (GPT-2-small architecture with a KV cache) ──
    from transformers import DynamicCache, GPT2Config, GPT2LMHeadModel
    tcfg = GPT2Config(n_positions=max(CONTEXTS) + 64)
    tf = GPT2LMHeadModel(tcfg).float().eval().to(device)
    H, Dh = tcfg.n_head, tcfg.n_embd // tcfg.n_head
    for r in rows:
        N = r["context"]
        cache = DynamicCache()
        for layer in range(tcfg.n_layer):
            cache.update(torch.randn(1, H, N, Dh, device=device),
                         torch.randn(1, H, N, Dh, device=device), layer)
        tok = torch.tensor([[464]], device=device)
        times = []
        for p in range(STEPS + 4):
            sync(); t0 = time.perf_counter()
            out = tf(input_ids=tok, past_key_values=cache, use_cache=True,
                     position_ids=torch.tensor([[N + p]], device=device))
            tok = out.logits[:, -1:].argmax(-1)
            cache = out.past_key_values
            sync(); times.append(time.perf_counter() - t0)
        r["kv_cache_mb"] = 2 * tcfg.n_layer * H * (N + STEPS + 4) * Dh * 4 / 2**20
        r["transformer_ms_per_token"] = statistics.median(times[4:]) * 1e3
        del cache

    print(f"Decode cost per conversation, fp32, device={device} (MB = 2^20 bytes)")
    print(f"{'context':>8} | {'Sparrow state MB':>16} | {'Sparrow ms/tok':>14} | "
          f"{'Transformer KV MB':>17} | {'Transformer ms/tok':>18}")
    for r in rows:
        print(f"{r['context']:8,d} | {r['sparrow_state_mb']:16.1f} | {r['sparrow_ms_per_token']:14.1f} | "
              f"{r['kv_cache_mb']:17.1f} | {r['transformer_ms_per_token']:18.1f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"device": device, "dtype": "float32", "steps_timed": STEPS,
                       "rows": [{k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}
                                for r in rows]}, f, indent=2)


if __name__ == "__main__":
    main()
