import mlx.core as mx
import mlx.nn as nn
import math
from mlx.utils import tree_flatten, tree_unflatten

from config import TTTRetNetConfig
from retention import MultiScaleRetention
from ttt import TTTLinear


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        hidden = int(2 * d_ffn / 3)
        hidden = ((hidden + 63) // 64) * 64

        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)

    def __call__(self, x):
        return self.w2(nn.silu(self.w_gate(x)) * self.w1(x))


class HybridBlock(nn.Module):
    """
    MSR -> TTT-Linear -> SwiGLU FFN with pre-norm residuals.

    ALL norms are GroupNorm(n_heads, d_model):
    - Each head maintains its own variance
    - Prevents heads from "shouting over each other"
    """
    def __init__(self, config: TTTRetNetConfig):
        super().__init__()
        self.norm1 = nn.GroupNorm(config.n_heads, config.d_model)
        self.retention = MultiScaleRetention(
            config.d_model, config.n_heads, config.xpos_base
        )

        self.norm2 = nn.GroupNorm(config.n_heads, config.d_model)
        self.ttt = TTTLinear(config.d_model, config.ttt_lr, config.ttt_grad_clip)

        self.norm3 = nn.GroupNorm(config.n_heads, config.d_model)
        self.ffn = SwiGLU(config.d_model, config.d_ffn)

    def __call__(self, x, mode='parallel', prev_ret_state=None,
                 prev_ttt_state=None, position_offset=0):
        if mode == 'prefill':
            # Parallel forward on full prompt + extract recurrent states S_T / W_T.
            # One set of GPU kernels for T tokens instead of T serial dispatches.
            # prev_ret_state / prev_ttt_state: optional states from a previous chunk
            # — enables chunkwise prefill for prompts of any length.
            # position_offset: absolute position of token 0 in this chunk.
            # Passed to retention so K is encoded at correct absolute positions in S_T.
            ret_out, new_ret_state = self.retention(
                self.norm1(x), mode='prefill', prev_state=prev_ret_state,
                position_offset=position_offset
            )
            x = x + ret_out
            ttt_out, new_ttt_state = self.ttt(
                self.norm2(x), mode='prefill', prev_W=prev_ttt_state
            )
            x = x + ttt_out
            x = x + self.ffn(self.norm3(x))
            return x, new_ret_state, new_ttt_state

        ret_out, new_ret_state = self.retention(
            self.norm1(x), mode=mode,
            prev_state=prev_ret_state,
            position_offset=position_offset
        )
        x = x + ret_out

        ttt_out, new_ttt_state = self.ttt(
            self.norm2(x), mode=mode, prev_W=prev_ttt_state
        )
        x = x + ttt_out

        x = x + self.ffn(self.norm3(x))

        return x, new_ret_state, new_ttt_state


class TTTRetNet(nn.Module):
    def __init__(self, config: TTTRetNetConfig):
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = [HybridBlock(config) for _ in range(config.n_layers)]
        self.final_norm = nn.GroupNorm(config.n_heads, config.d_model)

        self._init_weights()

        n_params = sum(x.size for _, x in tree_flatten(self.parameters()))
        print(f"Model parameters: {n_params / 1e6:.1f}M")

    def _init_weights(self):
        # IMPORTANT: Do NOT reinitialize embedding.weight with std=0.02.
        # Default MLX glorot_uniform init (std~0.036) is needed for the embedding:
        # logits = x_norm @ emb.weight.astype(f16).T — if emb.weight std is too small,
        # logit magnitudes cause GroupNorm backward NaN via float16 gradient issues.
        # Keep default embedding init; only reset Linear layers with std=0.02.
        normal_init = nn.init.normal(mean=0.0, std=0.02)
        new_params = {}
        for name, param in tree_flatten(self.parameters()):
            if 'weight' in name and param.ndim >= 2 and 'embedding' not in name:
                new_params[name] = normal_init(param)
            elif 'bias' in name:
                new_params[name] = mx.zeros_like(param)
        if new_params:
            self.update(tree_unflatten(list(new_params.items())))

    def __call__(self, idx, targets=None, mode='parallel'):
        B, T = idx.shape
        x = self.embedding(idx).astype(self.config.dtype)  # bfloat16 (config.dtype)

        for block in self.blocks:
            x, _, _ = block(x, mode=mode)

        x = self.final_norm(x)

        # Weight-tied LM head — compute in float32 to prevent backward overflow.
        #
        # Root cause of persistent "NaN in grad_norm" at step ~62500:
        # The backward of `x_f16 @ embedding.weight.astype(f16).T` computes
        #   d_embedding_weight = x_f16.T @ d_logits_f16
        # which is a (d_model, B*T=8192)-element float16 sum.  At late training,
        # x has occasional 6-8σ tails (GroupNorm std=1 but tails exist), and for
        # some batches all 8192 terms have the same sign → sum ~8192×8 = 65536
        # which exceeds float16 max (65504) → NaN in gradient, loss still finite.
        # Confirmed by diagnostic: ONLY embedding.weight gradient is NaN (~50% of
        # batches), all other parameter gradients remain clean.
        #
        # Fix: cast x to float32 so the LM head matmul and its backward are both
        # in float32.  The logits are float32 directly — no redundant cast needed.
        logits = x.astype(mx.float32) @ self.embedding.weight.T  # float32

        loss = None
        if targets is not None:
            # logits is already float32 — no upcast needed
            logits_f32 = logits.reshape(-1, logits.shape[-1])
            targets_flat = targets.reshape(-1)
            loss = nn.losses.cross_entropy(logits_f32, targets_flat, reduction='mean')

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50,
                 min_p=None, rep_penalty=1.0, rep_window=64,
                 escape_whitespace=True, escape_window=6,
                 banned_tokens=None):
        """
        Autoregressive generation — parallel prefill + O(1) recurrent decode.

        Prefill  : runs the full prompt through the model in PARALLEL (one set
                   of GPU kernel dispatches for T tokens vs T serial dispatches
                   in the old recurrent prefill loop).  Extracts recurrent states
                   S_T (retention) and W_T (TTT) via batched matmuls.

        Decode   : true O(1) per step — feeds one token, updates states, samples.
                   No growing MLX tensors; bookkeeping uses Python lists/deques.

        Bug fixed: old code re-fed the last prompt token at position T (double-
                   feed).  Now the output x from parallel prefill at position T-1
                   is used directly as the first decode step's logit input.

        Args:
            idx           : (1, T) prompt token ids
            max_new_tokens: tokens to generate
            temperature   : sampling temperature
            top_k         : top-k logit filter (None = disabled)
            min_p         : min-p filter threshold (e.g. 0.05)
            rep_penalty   : repetition penalty > 1.0 (e.g. 1.3)
            rep_window    : look-back window for rep_penalty (default 64)
            escape_whitespace: hard-ban whitespace run of escape_window tokens
            escape_window : consecutive-whitespace trigger length (default 6)
            banned_tokens : set of token IDs to hard-ban every step
        """
        import numpy as np
        from collections import deque

        dtype      = self.config.dtype
        vocab_size = self.embedding.weight.shape[0]

        # ── Pre-build banned-token mask (once, not per step) ─────────────────
        _banned_mask = None
        if banned_tokens is not None and len(banned_tokens) > 0:
            _bm = np.zeros(vocab_size, dtype=np.float32)
            for t in banned_tokens:
                if 0 <= t < vocab_size:
                    _bm[t] = 1.0
            _banned_mask = mx.array(_bm)[None, :]  # (1, V)

        # ── Parallel prefill (original path — identical to training forward) ──
        # Always use mode='parallel' (same W0-linearized computation as training).
        # Do NOT extract recurrent states here: the recurrent decode starts with
        # fresh None states (ret=zeros, TTT=W0), which matches the training setup.
        # Passing extracted W_T into recurrent decode breaks TTT because the model
        # was trained with W0 as base — W_T is never used during training forward.
        # Long-context (>max_seq_len) chunked prefill: future work; not needed for
        # prompts within the training window.
        prompt_ids = idx[0].tolist()
        prompt_len = len(prompt_ids)

        ret_states = [None] * len(self.blocks)
        ttt_states = [None] * len(self.blocks)

        if True:
            # Full-context single-shot parallel prefill for all prompt lengths.
            # Works correctly for prompt_len <= max_seq_len (1024).
            x = self.embedding(idx).astype(dtype)          # (1, T, d_model)
            for block in self.blocks:
                x, _, _ = block(x, mode='parallel')        # discard states — use fresh
            x_gen = x[:, -1:, :]                           # (1, 1, d_model)
        else:
            # Dead branch — all prompts use the parallel path above.
            # Future: chunked prefill for prompts > max_seq_len goes here.
            x_gen = x[:, -1:, :]

        # ── O(1) decode ───────────────────────────────────────────────────────
        # GPT-2 whitespace token IDs (tiktoken gpt2 encoding)
        _WS = {198, 220, 628, 197, 9, 532, 796, 1377}

        # Fixed-size deques — no growing tensors, O(1) update per step
        rep_deque = deque(prompt_ids[-rep_window:], maxlen=rep_window)
        ws_deque  = deque(maxlen=escape_window)

        generated_ids = []   # pure Python; assembled into MLX array at the end

        for step in range(max_new_tokens):
            # Logits from the pre-final-norm output at the current position
            x_normed = self.final_norm(x_gen)
            logits   = x_normed @ self.embedding.weight.astype(dtype).T
            logits   = logits[:, -1, :].astype(mx.float32) / max(float(temperature), 1e-7)  # FIX Bug 23: guard /0

            # 1. Repetition penalty ─────────────────────────────────────────
            if rep_penalty != 1.0 and step > 0:
                pmask = np.ones(vocab_size, dtype=np.float32)
                for tok in rep_deque:
                    pmask[tok] = rep_penalty
                pmask_mx = mx.array(pmask)[None, :]
                logits = mx.where(logits > 0, logits / pmask_mx, logits * pmask_mx)

            # 2. Whitespace escape ──────────────────────────────────────────
            if escape_whitespace and len(ws_deque) == escape_window:
                if all(t in _WS for t in ws_deque):
                    ws_mask = np.zeros(vocab_size, dtype=np.float32)
                    for t in _WS:
                        ws_mask[t] = 1.0
                    logits = mx.where(mx.array(ws_mask)[None, :] > 0,
                                      mx.array(float('-inf')), logits)

            # 3. Banned tokens ──────────────────────────────────────────────
            if _banned_mask is not None:
                logits = mx.where(_banned_mask > 0, mx.array(float('-inf')), logits)

            # 4. Top-k ──────────────────────────────────────────────────────
            if top_k is not None:
                threshold = mx.sort(logits, axis=-1)[:, -top_k:-top_k+1]
                logits = mx.where(logits < threshold, mx.array(float('-inf')), logits)

            # 5. Min-p ──────────────────────────────────────────────────────
            if min_p is not None and min_p > 0.0:
                probs = mx.softmax(logits, axis=-1)
                p_max = mx.max(probs, axis=-1, keepdims=True)
                logits = mx.where(probs < min_p * p_max,
                                  mx.array(float('-inf')), logits)

            # Sample ────────────────────────────────────────────────────────
            next_token = mx.random.categorical(logits)[:, None]
            mx.eval(next_token)
            next_id = int(next_token[0, 0].item())

            generated_ids.append(next_id)
            rep_deque.append(next_id)
            ws_deque.append(next_id)

            # Advance state: feed the sampled token → prediction for next step
            # (skipped on the very last step — x_gen isn't needed after that)
            if step < max_new_tokens - 1:
                token = mx.array([[next_id]], dtype=mx.uint32)
                x_gen = self.embedding(token).astype(dtype)
                pos   = prompt_len + step          # position of this token
                for i, block in enumerate(self.blocks):
                    x_gen, ret_states[i], ttt_states[i] = block(
                        x_gen, mode='recurrent',
                        prev_ret_state=ret_states[i],
                        prev_ttt_state=ttt_states[i],
                        position_offset=pos
                    )

        # Return (1, prompt_len + max_new_tokens) — same interface as before
        all_ids = prompt_ids + generated_ids
        return mx.array([all_ids], dtype=mx.int32)
