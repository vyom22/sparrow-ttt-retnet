"""
Check that the trained model gives the same predictions in parallel and recurrent mode,
and watch the recurrent state grow.

    python evals/parallel_vs_recurrent.py --weights weights/sparrow-154m-base.safetensors --tokens 4096

Runs the first N WikiText-103 test tokens through (a) one parallel forward pass over all N
tokens and (b) token-by-token recurrent decoding with O(1) state (raw model, no stabiliser).
Reports, per 1,024-token window: the largest logit difference, top-1 agreement and the mean
loss of each form, plus the size of the two un-decayed states (retention head 0 and the
layer-0 TTT fast weights). Run it after any change to sparrow/retention.py or sparrow/ttt.py.

The two forms differ only by float rounding and by the 1e-6 floor on the decay matrix in the
parallel form (needed for bf16 training), so differences of 1e-4 to 1e-3 are expected.
"""
import argparse
import json

import torch
import torch.nn.functional as F

from common import DEFAULT_WEIGHTS, wikitext103_test_text
from sparrow.inference import State, generate, get_tokenizer, load_model, step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    model = load_model(args.weights)
    ids = torch.tensor([get_tokenizer().encode(wikitext103_test_text(),
                                               disallowed_special=())[:args.tokens + 1]])
    x, y = ids[:, :-1], ids[0, 1:]
    T = x.shape[1]
    par, _ = model(x)
    state = State.empty(len(model.blocks))
    W0 = model.blocks[0].ttt.W0.float()
    rec, norms = [], []
    for t in range(T):
        rec.append(step(model, x[:, t:t + 1], state, stabilize_after=None))
        if (t + 1) % 1024 == 0 or t + 1 == T:
            norms.append({"position": t + 1,
                          "retention_head0_state_norm": round(state.ret[0][0, 0].norm().item(), 1),
                          "ttt_layer0_update_norm": round((state.ttt[0][0] - W0).norm().item(), 1)})
    rec = torch.stack(rec, 1)

    windows = []
    for s in range(0, T, 1024):
        p, r = par[0, s:s + 1024], rec[0, s:s + 1024]
        windows.append({
            "window": f"{s}-{min(s + 1024, T)}",
            "max_abs_logit_diff": float(f"{(p - r).abs().max().item():.3e}"),
            "top1_agreement": round((p.argmax(-1) == r.argmax(-1)).float().mean().item(), 4),
            "loss_parallel": round(F.cross_entropy(p, y[s:s + 1024]).item(), 4),
            "loss_recurrent": round(F.cross_entropy(r, y[s:s + 1024]).item(), 4),
        })
    for w in windows:
        print(f"tokens {w['window']:>11}: max|diff| {w['max_abs_logit_diff']:.2e}  top-1 agree "
              f"{w['top1_agreement'] * 100:6.2f}%  loss parallel {w['loss_parallel']:.4f} "
              f"recurrent {w['loss_recurrent']:.4f}")
    for n in norms:
        print(f"after {n['position']:>6,} tokens: |S| head 0 = {n['retention_head0_state_norm']:>10,.1f}   "
              f"|W - W0| layer 0 = {n['ttt_layer0_update_norm']:>9,.1f}")
    sample = generate(model, "The capital of France is", max_new_tokens=16, greedy=True)
    print("greedy sample:", repr("The capital of France is" + sample))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"dataset": "wikitext-103-raw-v1 test", "tokens": T, "dtype": "float32",
                       "windows": windows, "state_norms": norms}, f, indent=2)
    assert all(w["top1_agreement"] > 0.99 for w in windows), "parallel and recurrent forms disagree"


if __name__ == "__main__":
    main()
