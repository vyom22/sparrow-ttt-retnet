"""
Inference utilities for the released Sparrow 154M weights.

    from sparrow.inference import load_model, generate
    model = load_model("sparrow-154m-base.safetensors")
    print(generate(model, "The capital of France is", max_new_tokens=30, greedy=True))

How decoding works
------------------
The prompt (up to 1,024 tokens, the training context) is processed with one exact
parallel "prefill" pass that also returns every block's recurrent state. After that
the model runs recurrently: constant memory and constant time per token, at any
position. Everything here is exact with respect to the trained model, except the
optional long-context stabiliser below.

Long-context stabiliser (on by default, kicks in only past 1,024 tokens)
------------------------------------------------------------------------
Two parts of the trained state never decay: retention head 0 (its decay gamma was
stored in bf16 during training and rounded from 0.999 to exactly 1.0) and the
TTT fast weights. Both grow roughly linearly with position; from ~3k tokens the
loss starts to climb, and by ~11k tokens it is ~9 nats. From position
`stabilize_after` onward we
  * set head-0 gamma to 0.999 (the value the architecture intended), and
  * relax each TTT fast-weight matrix toward its initial value after every token:
    W <- W0 + 0.999 * (W - W0).
Measured on WikiText-103 (see docs/LONG_CONTEXT.md and results/), this keeps the
per-token loss flat out to at least 16k tokens. Within the first 1,024 tokens the
model is untouched. Pass stabilize_after=None to get the raw trained model.
"""
import codecs
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

import torch
import torch.nn.functional as F

from .config import TTTRetNetConfig
from .model import TTTRetNet

TRAIN_CONTEXT = 1024
EOT_TOKEN = 50256


# ── loading ───────────────────────────────────────────────────────────────────

def load_model(weights_path: str, device: str = "cpu",
               dtype: torch.dtype = torch.float32) -> TTTRetNet:
    """Build the model and load the released safetensors file (strict).

    The weights are stored in bf16 exactly as trained; loading into float32
    (the default) reproduces the numbers in results/ on CPU.
    """
    from safetensors.torch import load_file

    cfg = TTTRetNetConfig(dtype=dtype)
    model = TTTRetNet(cfg)
    state = load_file(weights_path)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def get_tokenizer():
    import tiktoken
    return tiktoken.get_encoding("gpt2")


# ── recurrent state ───────────────────────────────────────────────────────────

@dataclass
class State:
    """Per-block recurrent state: retention S (B,H,D,D) and TTT fast weights W (B,C,C)."""
    ret: List[Optional[torch.Tensor]]
    ttt: List[Optional[torch.Tensor]]
    pos: int = 0

    @classmethod
    def empty(cls, n_layers: int) -> "State":
        return cls([None] * n_layers, [None] * n_layers, 0)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.ret + self.ttt if t is not None)


@torch.no_grad()
def prefill(model: TTTRetNet, ids: torch.Tensor):
    """Exact parallel pass over ids (1, T<=1024) that also returns the recurrent state.
    Returns (logits of the last position (1, V), State)."""
    assert ids.shape[1] <= TRAIN_CONTEXT, "prefill at most one 1,024-token chunk"
    x = model.embedding(ids).to(model.config.dtype)
    state = State.empty(len(model.blocks))
    for i, blk in enumerate(model.blocks):
        x, state.ret[i], state.ttt[i] = blk(x, mode="prefill", position_offset=0)
    state.pos = ids.shape[1]
    return model.lm_head(x[:, -1:, :])[:, -1, :], state


@torch.no_grad()
def step(model: TTTRetNet, token: torch.Tensor, state: State,
         stabilize_after: Optional[int] = TRAIN_CONTEXT,
         head0_gamma: float = 0.999, ttt_relax: float = 0.999) -> torch.Tensor:
    """One recurrent step. token: (1, 1) long. Updates state in place, returns logits (1, V)."""
    stabilized = stabilize_after is not None and state.pos >= stabilize_after
    x = model.embedding(token).to(model.config.dtype)
    for i, blk in enumerate(model.blocks):
        if stabilized:
            gammas = blk.retention._gammas
            original = gammas[0].item()
            gammas[0] = head0_gamma
        try:
            x, state.ret[i], state.ttt[i] = blk(
                x, mode="recurrent", prev_ret_state=state.ret[i],
                prev_ttt_state=state.ttt[i], position_offset=state.pos)
        finally:
            if stabilized:
                gammas[0] = original
        if stabilized:
            W0 = blk.ttt.W0.float()
            state.ttt[i] = W0 + ttt_relax * (state.ttt[i] - W0)
    state.pos += 1
    return model.lm_head(x)[:, -1, :]


@torch.no_grad()
def encode_prompt(model: TTTRetNet, ids: List[int],
                  stabilize_after: Optional[int] = TRAIN_CONTEXT):
    """Run a prompt of any length: exact prefill for the first chunk, recurrent after.
    Returns (logits for the next token (1, V), State)."""
    device = next(model.parameters()).device
    n_prefill = min(len(ids), TRAIN_CONTEXT)
    if stabilize_after is not None:
        n_prefill = min(n_prefill, stabilize_after)
    if n_prefill > 0:
        logits, state = prefill(model, torch.tensor([ids[:n_prefill]], device=device))
    else:
        state = State.empty(len(model.blocks))
    for tok in ids[n_prefill:]:
        logits = step(model, torch.tensor([[tok]], device=device), state, stabilize_after)
    return logits, state


@torch.no_grad()
def stream_losses(model: TTTRetNet, ids: List[int],
                  stabilize_after: Optional[int] = TRAIN_CONTEXT,
                  **step_kwargs) -> torch.Tensor:
    """Per-token next-token loss when reading ids token by token (recurrent mode).
    step_kwargs (head0_gamma, ttt_relax) are passed to step(). Returns a float tensor
    of len(ids) - 1."""
    device = next(model.parameters()).device
    state = State.empty(len(model.blocks))
    losses = torch.empty(len(ids) - 1)
    for t in range(len(ids) - 1):
        logits = step(model, torch.tensor([[ids[t]]], device=device), state, stabilize_after,
                      **step_kwargs)
        losses[t] = F.cross_entropy(logits.float(), torch.tensor([ids[t + 1]], device=device))
    return losses


# ── sampling ──────────────────────────────────────────────────────────────────

def _sample(logits: torch.Tensor, temperature: float, top_k: Optional[int],
            top_p: Optional[float], greedy: bool, generator) -> int:
    # Sample on the CPU: the seeded generator is a CPU generator, and this keeps a given
    # seed reproducible across cpu / mps / cuda (one 50k-entry copy per token).
    logits = logits[0].float().cpu()
    if greedy or temperature <= 0:
        return int(torch.argmax(logits))
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < kth] = float("-inf")
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        remove = torch.cumsum(probs, dim=-1) - probs > top_p
        sorted_logits[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(0, sorted_idx, sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator))


@torch.no_grad()
def generate_stream(model: TTTRetNet, prompt: str, max_new_tokens: int = 128,
                    temperature: float = 0.8, top_k: Optional[int] = 50,
                    top_p: Optional[float] = 0.95, repetition_penalty: float = 1.0,
                    greedy: bool = False, seed: Optional[int] = None,
                    stabilize_after: Optional[int] = TRAIN_CONTEXT,
                    stop_at_eot: bool = True) -> Iterator[str]:
    """Yield generated text incrementally. Memory use is constant in the output length."""
    enc = get_tokenizer()
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    ids = enc.encode(prompt, disallowed_special=()) or [EOT_TOKEN]
    logits, state = encode_prompt(model, ids, stabilize_after)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    recent: List[int] = []
    for _ in range(max_new_tokens):
        if repetition_penalty != 1.0 and recent:
            idx = torch.tensor(sorted(set(recent)), device=logits.device)
            vals = logits[0, idx]
            logits[0, idx] = torch.where(vals > 0, vals / repetition_penalty,
                                         vals * repetition_penalty)
        tok = _sample(logits, temperature, top_k, top_p, greedy, generator)
        if stop_at_eot and tok == EOT_TOKEN:
            break
        recent = (recent + [tok])[-64:]
        piece = decoder.decode(enc.decode_single_token_bytes(tok))
        if piece:
            yield piece
        logits = step(model, torch.tensor([[tok]], device=device), state, stabilize_after)
    tail = decoder.decode(b"", final=True)
    if tail:
        yield tail


def generate(model: TTTRetNet, prompt: str, **kwargs) -> str:
    """Generate a continuation of prompt and return it as a string.
    Keyword arguments are those of generate_stream."""
    return "".join(generate_stream(model, prompt, **kwargs))
