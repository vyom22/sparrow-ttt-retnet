"""
How much does each layer's TTT fast-weight update contribute?

    python evals/ttt_ablation.py --weights weights/sparrow-154m-base.safetensors \
        --windows 32 --out results/ttt_ablation_wikitext103.json

For each configuration the TTT inner learning rate eta is set to 0 in the chosen layers
(the TTT layer then outputs W0 @ theta: a plain linear map with no test-time update) and
the loss is measured on N x 1,024 tokens of WikiText-103 test.

This measures how much the TRAINED model relies on TTT. It is not the same as asking
what a model trained without TTT would reach.
"""
import argparse
import json

import torch
import torch.nn.functional as F

from common import DEFAULT_WEIGHTS, wikitext103_test_text
from sparrow.inference import get_tokenizer, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    model = load_model(args.weights, device=args.device)
    ids = get_tokenizer().encode(wikitext103_test_text(), disallowed_special=())
    W, n = 1024, args.windows
    x = torch.tensor(ids[:n * (W + 1)]).view(n, W + 1)
    etas = [b.ttt.eta.detach().clone() for b in model.blocks]
    L = len(model.blocks)

    def loss_with(off):
        for i, b in enumerate(model.blocks):
            b.ttt.eta.copy_(torch.zeros_like(etas[i]) if i in off else etas[i])
        total = 0.0
        for s in range(0, n, 8):
            xb = x[s:s + 8].to(args.device)
            logits, _ = model(xb[:, :-1], mode="parallel")
            total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), xb[:, 1:].reshape(-1),
                                     reduction="sum").item()
        return total / (n * W)

    base = loss_with(set())
    rows = {"baseline (all TTT on)": base}
    for i in range(L):
        rows[f"layer {i} off (eta={etas[i].item():.5f})"] = loss_with({i})
    rows["all 12 layers off"] = loss_with(set(range(L)))
    rows["only layers 0 and 7 on"] = loss_with(set(range(L)) - {0, 7})
    rows["layers 0 and 7 off"] = loss_with({0, 7})
    for i, b in enumerate(model.blocks):
        b.ttt.eta.copy_(etas[i])

    print(f"TTT ablation on {n} x {W} = {n * W:,} WikiText-103 test tokens")
    for k, v in rows.items():
        print(f"  {k:32s} loss {v:.4f}   delta {v - base:+.4f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"tokens": n * W, "dataset": "wikitext-103-raw-v1 test",
                       "loss": {k: round(v, 4) for k, v in rows.items()}}, f, indent=2)


if __name__ == "__main__":
    main()
