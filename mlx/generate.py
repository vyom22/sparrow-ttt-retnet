"""
generate.py — Inference using TTTRetNet in recurrent mode.

Usage:
    python generate.py --prompt "Once upon a time" --max_tokens 200
    python generate.py --checkpoint latest --prompt "The capital of France"
    python generate.py --prompt "..." --stream          # streaming mode

Streaming / long-context API
─────────────────────────────
For unlimited context (chromosomes, live feeds, long conversations),
use the stateful API directly:

    from generate import load_model, GenerationState
    import tiktoken

    model, config = load_model('latest')
    enc = tiktoken.get_encoding('gpt2')
    state = GenerationState(model, config)

    # Feed context in any chunk sizes — state accumulates forever
    state.feed("Patient presents with chest pain and shortness of breath. ")
    state.feed("ECG shows ST elevation in leads II, III, aVF. ")

    # Generate continuation
    text = state.generate(max_new=200, temperature=0.7)
    print(text)

    # Continue feeding and generating indefinitely
    state.feed(text)
    state.feed("Troponin returned at 18,400 ng/L. ")
    more = state.generate(max_new=100)
"""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import argparse
import tiktoken
import math

from config import TTTRetNetConfig
from model import TTTRetNet
from train import load_checkpoint

# ── Chunk size for recurrent prefill (feed() method) ─────────────────────────
# Must be >= training seq_len (1024) so that every token in a chunk can
# attend to all earlier tokens within the same chunk via the D-matrix.
# Using 512 truncates within-chunk attention and causes degenerate output.
# For prompts longer than seq_len, state is chained across chunks correctly.
FEED_CHUNK = 1024


def load_model(tag='latest'):
    """Load model from checkpoint tag ('latest', 'best') or .npz path."""
    config = TTTRetNetConfig()
    mx.random.seed(config.seed)
    model = TTTRetNet(config)
    mx.eval(model.parameters())

    step, val_loss = load_checkpoint(model, tag)
    if step is not None:
        print(f"Loaded checkpoint: step={step:,}  val_loss={val_loss:.4f}")
    else:
        print("No checkpoint found — using random weights.")
    return model, config


# ─────────────────────────────────────────────────────────────────────────────
#  GenerationState — stateful, unlimited-context inference
# ─────────────────────────────────────────────────────────────────────────────

class GenerationState:
    """
    Maintains retention + TTT state across arbitrarily long sessions.

    The retention state S_t (float32, fixed 0.39 MB) and TTT fast-weights W_t
    are carried forward across every feed() and generate() call.  There is no
    context-length limit — position indices just keep incrementing.

    Typical use:
        state = GenerationState(model, config)
        state.feed(long_prompt_text)          # encode + absorb into state
        reply = state.generate(max_new=200)   # generate continuation
        state.feed(reply)                     # absorb reply into state
        reply2 = state.generate(max_new=200)  # keep going...
    """

    def __init__(self, model, config):
        self.model   = model
        self.config  = config
        self.enc     = tiktoken.get_encoding("gpt2")
        self.dtype   = config.dtype

        # Recurrent state for each block — None until first feed()
        self.ret_states = [None] * len(model.blocks)
        self.ttt_states = [None] * len(model.blocks)

        # Running position counter — keeps xPos correct across calls
        self.position = 0

        # Last hidden vector — seed for the next generate() call
        self._x_last = None

    # ── Internal: absorb a list of token IDs into state ──────────────────────

    def _absorb_tokens(self, token_ids):
        """Feed token_ids into recurrent state, updating self.position."""
        if not token_ids:
            return

        n = len(token_ids)
        for chunk_start in range(0, n, FEED_CHUNK):
            chunk = token_ids[chunk_start : chunk_start + FEED_CHUNK]
            tensor = mx.array([chunk], dtype=mx.uint32)
            x = self.model.embedding(tensor).astype(self.dtype)

            for i, block in enumerate(self.model.blocks):
                x, self.ret_states[i], self.ttt_states[i] = block(
                    x,
                    mode='prefill',              # parallel over chunk (fast)
                    prev_ret_state=self.ret_states[i],   # chain state across chunks
                    prev_ttt_state=self.ttt_states[i],
                )
            mx.eval(*[s for s in self.ret_states + self.ttt_states if s is not None])

        self.position += n
        self._x_last = x[:, -1:, :]   # (1, 1, d_model) — last hidden

    # ── Public API ───────────────────────────────────────────────────────────

    def feed(self, text):
        """
        Encode text and absorb into recurrent state.
        Can be called any number of times with any length of text.
        """
        token_ids = self.enc.encode(text)
        self._absorb_tokens(token_ids)

    def feed_tokens(self, token_ids):
        """Feed raw token IDs (list of ints) directly."""
        self._absorb_tokens(list(token_ids))

    def generate(self, max_new=200, temperature=0.8, top_k=50,
                 min_p=None, rep_penalty=1.2, rep_window=64):
        """
        Generate up to max_new tokens from current state.
        Returns the generated text string.
        State is updated to include the generated tokens.
        """
        if self._x_last is None:
            raise RuntimeError("Call feed() before generate().")

        import numpy as np
        from collections import deque

        vocab_size = self.config.vocab_size
        rep_deque  = deque(maxlen=rep_window)

        generated_ids = []
        x_gen = self._x_last

        for step in range(max_new):
            x_normed = self.model.final_norm(x_gen)
            logits = (x_normed @ self.model.embedding.weight.astype(self.dtype).T
                      )[:, -1, :].astype(mx.float32) / max(temperature, 1e-7)

            # Repetition penalty
            if rep_penalty != 1.0 and rep_deque:
                pmask = np.ones(vocab_size, dtype=np.float32)
                for tok in rep_deque:
                    pmask[tok] = rep_penalty
                pm = mx.array(pmask)[None, :]
                logits = mx.where(logits > 0, logits / pm, logits * pm)

            # Top-k
            if top_k is not None and top_k > 0:
                threshold = mx.sort(logits, axis=-1)[:, -top_k:-top_k+1]
                logits = mx.where(logits < threshold, mx.array(float('-inf')), logits)

            # Min-p
            if min_p is not None and min_p > 0:
                probs = mx.softmax(logits, axis=-1)
                p_max = mx.max(probs, axis=-1, keepdims=True)
                logits = mx.where(probs < min_p * p_max, mx.array(float('-inf')), logits)

            next_token = mx.random.categorical(logits)[:, None]
            mx.eval(next_token)
            next_id = int(next_token[0, 0].item())

            generated_ids.append(next_id)
            rep_deque.append(next_id)

            if next_id == 50256:   # <|endoftext|>
                break

            if step < max_new - 1:
                token_tensor = mx.array([[next_id]], dtype=mx.uint32)
                x_gen = self.model.embedding(token_tensor).astype(self.dtype)
                for i, block in enumerate(self.model.blocks):
                    x_gen, self.ret_states[i], self.ttt_states[i] = block(
                        x_gen,
                        mode='recurrent',
                        prev_ret_state=self.ret_states[i],
                        prev_ttt_state=self.ttt_states[i],
                        position_offset=self.position + step,
                    )

        self.position += len(generated_ids)
        self._x_last = x_gen

        return self.enc.decode(generated_ids)

    def reset(self):
        """Clear all state — start a fresh session."""
        self.ret_states = [None] * len(self.model.blocks)
        self.ttt_states = [None] * len(self.model.blocks)
        self.position   = 0
        self._x_last    = None

    @property
    def context_tokens(self):
        """Number of tokens processed so far in this session."""
        return self.position


# ─────────────────────────────────────────────────────────────────────────────
#  Legacy single-call helpers (unchanged API for existing scripts)
# ─────────────────────────────────────────────────────────────────────────────

def generate_text(model, enc, prompt, max_new_tokens=200,
                  temperature=0.8, top_k=50):
    """Single-call generation (original interface, preserved for compatibility)."""
    tokens = enc.encode(prompt)
    idx    = mx.array([tokens], dtype=mx.int32)

    print(f"\nPrompt: {prompt!r}")
    print(f"Generating {max_new_tokens} tokens...\n")
    print("-" * 60)
    print(prompt, end='', flush=True)

    idx = model.generate(idx, max_new_tokens, temperature=temperature,
                         top_k=top_k)

    generated = idx[0, len(tokens):].tolist()
    text = enc.decode(generated)
    print(text)
    print("\n" + "-" * 60)

    return enc.decode(idx[0].tolist())


def verify_parallel_recurrent(model, config, seq_len=32):
    """Verify parallel and recurrent modes agree within bfloat16 tolerance."""
    print("\nVerifying parallel == recurrent...")

    mx.random.seed(0)
    idx = mx.random.randint(0, config.vocab_size, (1, seq_len))

    logits_par, _ = model(idx, mode='parallel')
    mx.eval(logits_par)

    ret_states = [None] * len(model.blocks)
    ttt_states = [None] * len(model.blocks)
    logits_rec_all = []

    for pos in range(seq_len):
        token = idx[:, pos:pos+1]
        x = model.embedding(token).astype(config.dtype)
        for i, block in enumerate(model.blocks):
            x, ret_states[i], ttt_states[i] = block(
                x, mode='recurrent',
                prev_ret_state=ret_states[i],
                prev_ttt_state=ttt_states[i],
                position_offset=pos
            )
        x = model.final_norm(x)
        logits_step = x @ model.embedding.weight.astype(config.dtype).T
        logits_rec_all.append(logits_step)
        mx.eval(x)

    logits_rec = mx.concatenate(logits_rec_all, axis=1)
    mx.eval(logits_rec)

    diff     = mx.abs(logits_par.astype(mx.float32) - logits_rec.astype(mx.float32))
    max_diff = mx.max(diff).item()
    mean_diff = mx.mean(diff).item()

    print(f"  Max diff:  {max_diff:.6f}")
    print(f"  Mean diff: {mean_diff:.6f}")
    print(f"  Status: {'PASS' if max_diff < 0.1 else 'FAIL (check xPos offset)'}")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='TTTRetNet text generation')
    parser.add_argument('--checkpoint', type=str, default='latest',
                        help="Checkpoint tag ('latest', 'best') or .npz path")
    parser.add_argument('--prompt', type=str, default="The quick brown fox",
                        help='Text prompt for generation')
    parser.add_argument('--max_tokens', type=int, default=200,
                        help='Number of tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.8,
                        help='Sampling temperature')
    parser.add_argument('--top_k', type=int, default=50,
                        help='Top-k sampling')
    parser.add_argument('--stream', action='store_true',
                        help='Use stateful GenerationState (demo of streaming API)')
    parser.add_argument('--verify', action='store_true',
                        help='Verify parallel == recurrent')
    args = parser.parse_args()

    model, config = load_model(args.checkpoint)
    enc = tiktoken.get_encoding("gpt2")

    if args.verify:
        verify_parallel_recurrent(model, config)

    if args.stream:
        print(f"\n[Streaming mode — GenerationState API]")
        print(f"Prompt: {args.prompt!r}")
        print(f"Position counter after feed: ", end='')
        state = GenerationState(model, config)
        state.feed(args.prompt)
        print(f"{state.context_tokens} tokens")
        print("-" * 60)
        text = state.generate(max_new=args.max_tokens,
                              temperature=args.temperature,
                              top_k=args.top_k)
        print(text)
        print("-" * 60)
        print(f"Total context position: {state.context_tokens} tokens")
    else:
        generate_text(model, enc, args.prompt,
                      max_new_tokens=args.max_tokens,
                      temperature=args.temperature,
                      top_k=args.top_k)


if __name__ == "__main__":
    main()
