"""
Command-line text generation with the released weights.

    python -m sparrow.generate "The history of the printing press"
    python -m sparrow.generate "def fibonacci(n):" --greedy --max_new_tokens 60
    python -m sparrow.generate --file long_prompt.txt --device mps

Sparrow 154M is a base model: it continues text, it does not follow instructions.
"""
import argparse
import sys
import time

import torch

from .inference import generate_stream, load_model


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser(description="Generate text with Sparrow 154M (TTT-RetNet).")
    ap.add_argument("prompt", nargs="?", default=None, help="prompt text")
    ap.add_argument("--file", default=None, help="read the prompt from a file instead")
    ap.add_argument("--weights", default="weights/sparrow-154m-base.safetensors")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--greedy", action="store_true", help="always pick the most likely token")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no_stabilizer", action="store_true",
                    help="run the raw trained model (degrades past ~3k tokens of context)")
    args = ap.parse_args()

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            prompt = f.read()
    elif args.prompt is not None:
        prompt = args.prompt
    else:
        ap.error("give a prompt or --file")

    device = args.device or default_device()
    model = load_model(args.weights, device=device)
    torch.set_grad_enabled(False)

    sys.stdout.write(prompt)
    sys.stdout.flush()
    t0, n = time.time(), 0
    for piece in generate_stream(model, prompt, max_new_tokens=args.max_new_tokens,
                                 temperature=args.temperature, top_k=args.top_k,
                                 top_p=args.top_p, repetition_penalty=args.repetition_penalty,
                                 greedy=args.greedy, seed=args.seed,
                                 stabilize_after=None if args.no_stabilizer else 1024):
        sys.stdout.write(piece)
        sys.stdout.flush()
        n += 1
    dt = time.time() - t0
    sys.stderr.write(f"\n\n[{n} pieces in {dt:.1f}s on {device}]\n")


if __name__ == "__main__":
    main()
