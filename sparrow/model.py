"""
Sparrow 154M: TTT-RetNet hybrid language model, PyTorch.

Each of the 12 blocks is:  x -> MSR (retention) -> TTT-Linear -> SwiGLU, with
pre-norm residuals. GroupNorm everywhere, weight-tied embedding / LM head (computed
in float32), xPos positional encoding on Q and K.

Three execution modes compute the same function:
  parallel  : training / scoring, O(T^2)
  prefill   : parallel pass that also returns per-block recurrent state
  recurrent : O(1) memory and compute per token (state = 12 x (6x128x128 + 768x768))
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque

from .config import TTTRetNetConfig
from .retention import MultiScaleRetention
from .ttt import TTTLinear


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        hidden = int(2 * d_ffn / 3)
        hidden = ((hidden + 63) // 64) * 64   # round up to multiple of 64

        self.w1     = nn.Linear(d_model, hidden, bias=False)
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w2     = nn.Linear(hidden,  d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w_gate(x)) * self.w1(x))


class HybridBlock(nn.Module):
    """MSR -> TTT-Linear -> SwiGLU with pre-norm residuals."""
    def __init__(self, config: TTTRetNetConfig):
        super().__init__()
        self.norm1 = nn.GroupNorm(config.n_heads, config.d_model)
        self.norm2 = nn.GroupNorm(config.n_heads, config.d_model)
        self.norm3 = nn.GroupNorm(config.n_heads, config.d_model)

        self.retention = MultiScaleRetention(config.d_model, config.n_heads,
                                             config.xpos_base)
        self.ttt       = TTTLinear(config.d_model, config.ttt_lr,
                                   config.ttt_grad_clip)
        self.ffn       = SwiGLU(config.d_model, config.d_ffn)

    @staticmethod
    def _gn(norm_layer: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
        """GroupNorm on (B, T, C), per token: reshape to (B*T, C, 1) so PyTorch
        normalises each 128-feature group of each token independently."""
        B, T, C = x.shape
        return norm_layer(x.reshape(B * T, C, 1)).squeeze(-1).reshape(B, T, C)

    def forward(self, x: torch.Tensor, mode: str = 'parallel',
                prev_ret_state=None, prev_ttt_state=None,
                position_offset: int = 0):
        ret_out, new_ret = self.retention(
            self._gn(self.norm1, x), mode=mode,
            prev_state=prev_ret_state, position_offset=position_offset
        )
        x = x + ret_out
        ttt_out, new_ttt = self.ttt(
            self._gn(self.norm2, x), mode=mode, prev_W=prev_ttt_state
        )
        x = x + ttt_out
        x = x + self.ffn(self._gn(self.norm3, x))
        return x, new_ret, new_ttt


class TTTRetNet(nn.Module):
    def __init__(self, config: TTTRetNetConfig, verbose: bool = False):
        super().__init__()
        self.config = config

        self.embedding  = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks     = nn.ModuleList([HybridBlock(config)
                                         for _ in range(config.n_layers)])
        self.final_norm = nn.GroupNorm(config.n_heads, config.d_model)

        self._init_weights()
        # All params in config.dtype (bf16 for training); float32 casts for QK^T,
        # TTT and the LM head are done per-op.
        self.to(config.dtype)
        if verbose:
            n_params = sum(p.numel() for p in self.parameters())
            print(f"Model parameters: {n_params / 1e6:.1f}M")

    def _init_weights(self):
        """
        Linear layers: std=0.02 (standard GPT init).
        Embedding: std=0.036, matching the MLX glorot_uniform init. The larger std
        keeps logit magnitudes stable for the GroupNorm backward in bf16.
        """
        for name, p in self.named_parameters():
            if 'embedding' in name:
                nn.init.normal_(p, mean=0.0, std=0.036)
            elif p.dim() >= 2 and 'weight' in name:
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif 'bias' in name:
                nn.init.zeros_(p)

    def lm_head(self, x: torch.Tensor) -> torch.Tensor:
        """Final norm + weight-tied LM head in float32. x: (B, T, C) -> (B, T, V)"""
        B, T, C = x.shape
        x = self.final_norm(x.reshape(B * T, C, 1)).squeeze(-1).reshape(B, T, C)
        # float32 LM head: the bf16 backward of x @ W^T over B*T rows overflowed
        # and caused the embedding NaN at step ~62k of the MLX run.
        return x.float() @ self.embedding.weight.float().t()

    def forward(self, idx: torch.Tensor, targets=None, mode: str = 'parallel'):
        """
        idx    : (B, T) long tensor
        targets: (B, T) long tensor (optional)
        Returns: (logits_f32, loss)
        """
        x = self.embedding(idx).to(self.config.dtype)

        for block in self.blocks:
            x, _, _ = block(x, mode=mode)

        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 0.8, top_k: int = 50, top_p: float = None,
                 min_p: float = None, rep_penalty: float = 1.0,
                 rep_window: int = 64, banned_tokens=None,
                 stop_tokens=None):
        """
        Autoregressive generation for a single prompt: one parallel prefill pass
        (extracts S_T and W_T for every block), then O(1) recurrent decoding.

        For prompts longer than the 1,024-token training context, or for the
        long-context stabiliser, use sparrow.inference.generate instead.
        """
        import contextlib
        dtype  = self.config.dtype
        device = idx.device

        if device.type == 'cuda':
            amp_ctx = torch.amp.autocast('cuda', dtype=dtype)
        else:
            amp_ctx = contextlib.nullcontext()

        prompt_ids = idx[0].tolist()
        prompt_len = len(prompt_ids)

        # ── Prefill: extract S_T and W_T for every block ─────────────────────
        ret_states = []
        ttt_states = []
        with amp_ctx:
            x = self.embedding(idx).to(dtype)
            for block in self.blocks:
                x, ret_s, ttt_s = block(x, mode='prefill', position_offset=0)
                ret_states.append(ret_s)
                ttt_states.append(ttt_s)
        x_gen = x[:, -1:, :]

        rep_deque   = deque(prompt_ids[-rep_window:], maxlen=rep_window)
        stop_tokens = set(stop_tokens or [])
        generated   = []

        for step in range(max_new_tokens):
            logits = self.lm_head(x_gen)[:, -1, :] / max(temperature, 1e-6)  # (1, V)

            if rep_penalty != 1.0 and generated:
                for tok in rep_deque:
                    logits[0, tok] = (logits[0, tok] / rep_penalty
                                      if logits[0, tok] > 0
                                      else logits[0, tok] * rep_penalty)

            if banned_tokens:
                for t in banned_tokens:
                    logits[0, t] = float('-inf')

            if top_k is not None and top_k > 0:
                vals, _ = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                logits[logits < vals[:, -1:]] = float('-inf')

            if top_p is not None and top_p < 1.0:
                sorted_l, sorted_i = torch.sort(logits, descending=True)
                cum_p  = torch.cumsum(torch.softmax(sorted_l, dim=-1), dim=-1)
                remove = cum_p - torch.softmax(sorted_l, dim=-1) > top_p
                sorted_l[remove] = float('-inf')
                logits = torch.zeros_like(logits).scatter_(1, sorted_i, sorted_l)

            if min_p is not None and min_p > 0.0:
                probs = torch.softmax(logits, dim=-1)
                p_max = probs.max(dim=-1, keepdim=True).values
                logits[probs < min_p * p_max] = float('-inf')

            logits  = torch.nan_to_num(logits, nan=0.0, posinf=0.0,
                                       neginf=float('-inf'))
            probs   = torch.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, 1)[0, 0].item())

            generated.append(next_id)
            rep_deque.append(next_id)
            if next_id in stop_tokens:
                break

            # ── O(1) recurrent step ──────────────────────────────────────────
            tok_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
            with amp_ctx:
                x_gen = self.embedding(tok_tensor).to(dtype)
            pos = prompt_len + step
            for i, block in enumerate(self.blocks):
                x_gen, ret_states[i], ttt_states[i] = block(
                    x_gen, mode='recurrent',
                    prev_ret_state=ret_states[i],
                    prev_ttt_state=ttt_states[i],
                    position_offset=pos
                )

        return prompt_ids, generated
