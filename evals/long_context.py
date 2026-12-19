"""
Long-context streaming: does the model keep working past its 1,024-token training context?

    python evals/long_context.py --weights weights/sparrow-154m-base.safetensors \
        --tokens 16384 --out results/long_context_wikitext103.json

Reads the first N tokens of WikiText-103 test and records the next-token loss at every
position under four settings:

  windowed               parallel forward on non-overlapping 1,024-token windows; state is
                         discarded at every window boundary (the training regime)
  raw                    one recurrent stream, the model exactly as trained
  stabilized             one recurrent stream, stabiliser switched on from position 1,024
                         (the default in sparrow/inference.py)
  stabilized_from_start  one recurrent stream, stabiliser on from position 0

and, on request (--variants), each half of the stabiliser on its own from position 1,024:

  head0_decay_only       head-0 gamma 1.0 -> 0.999, TTT fast weights untouched
  ttt_relax_only         TTT fast weights relaxed toward W0, head-0 gamma left at 1.0

The recurrent runs take about 15 ms per token on an M-series CPU (fp32).
"""
import argparse
import json
import time

import torch
import torch.nn.functional as F

from common import DEFAULT_WEIGHTS, wikitext103_test_text
from sparrow.inference import get_tokenizer, load_model, stream_losses

# name -> (stabilize_after, extra arguments for sparrow.inference.step)
VARIANTS = {
    "raw": (None, {}),
    "stabilized": (1024, {}),
    "stabilized_from_start": (0, {}),
    "head0_decay_only": (1024, {"ttt_relax": 1.0}),
    "ttt_relax_only": (1024, {"head0_gamma": 1.0}),
}


@torch.no_grad()
def windowed_losses(model, ids, window=1024):
    out = []
    for s in range(0, len(ids) - 1, window):
        chunk = torch.tensor([ids[s:s + window + 1]])
        logits, _ = model(chunk[:, :-1])
        out.append(F.cross_entropy(logits[0].float(), chunk[0, 1:], reduction="none"))
    return torch.cat(out)


def summarize(losses, bucket):
    T = len(losses)
    return {
        "all": round(losses.mean().item(), 4),
        "first_1024": round(losses[:1024].mean().item(), 4),
        "beyond_1024": round(losses[1024:].mean().item(), 4) if T > 1024 else None,
        "bucket_size": bucket,
        "buckets": [round(losses[s:s + bucket].mean().item(), 4) for s in range(0, T, bucket)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--variants", default="windowed,raw,stabilized,stabilized_from_start",
                    help="comma-separated; also head0_decay_only, ttt_relax_only")
    ap.add_argument("--bucket", type=int, default=256)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    model = load_model(args.weights)
    ids = get_tokenizer().encode(wikitext103_test_text(), disallowed_special=())[:args.tokens + 1]
    results = {"dataset": "wikitext-103-raw-v1 test (first tokens)", "tokens": args.tokens,
               "dtype": "float32", "variants": {}}
    for name in args.variants.split(","):
        t0 = time.time()
        if name == "windowed":
            losses = windowed_losses(model, ids)
        else:
            after, kwargs = VARIANTS[name]
            losses = stream_losses(model, ids, stabilize_after=after, **kwargs)
        r = summarize(losses, args.bucket)
        r["seconds"] = round(time.time() - t0, 1)
        results["variants"][name] = r
        print(f"{name:>22}: all {r['all']:.4f} | first 1,024 {r['first_1024']:.4f} | "
              f"beyond 1,024 {r['beyond_1024']} | {r['seconds']}s", flush=True)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
