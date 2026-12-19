import mlx.core as mx
import mlx.nn as nn
import math

from xpos import xPosEncoding


class MultiScaleRetention(nn.Module):
    """
    Multi-Scale Retention with H heads, each with a different gamma.
    Uses xPos for positional encoding.
    Uses GroupNorm with num_groups = num_heads.
    """
    def __init__(self, d_model: int, n_heads: int, xpos_base: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Projections (no bias)
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

        # GroupNorm: num_groups = num_heads
        # Each head maintains its own variance — prevents "value drift"
        self.group_norm = nn.GroupNorm(n_heads, d_model)

        # Per-head gammas: log-spaced between 0.9 and 0.999 (non-trainable)
        self._gammas = 1.0 - mx.exp(
            mx.linspace(math.log(1 - 0.999), math.log(1 - 0.9), n_heads)
        )

        # xPos
        self.xpos = xPosEncoding(self.d_head, n_heads, self._gammas, base=xpos_base)

        # D_matrix cache: decay matrix depends only on T and gammas (both fixed).
        # Recomputing mx.power(gammas, T×T decay) every forward pass adds 6M
        # elementwise-power ops to the graph per layer per step — cache it.
        # Use object.__setattr__ so cached mx.arrays stay OUT of model.parameters()
        # (otherwise 25 MB/layer × 12 layers = 300 MB added to every checkpoint).
        object.__setattr__(self, '_cached_D', None)
        object.__setattr__(self, '_cached_D_T', -1)

    def __call__(self, x, mode='parallel', prev_state=None, position_offset=0):
        if mode == 'parallel':
            return self._parallel_forward(x)
        elif mode == 'prefill':
            # prev_state: optional (B, H, D, D) float32 state from a previous chunk.
            # Enables chunkwise prefill: S_new = gamma^T * S_prev + S_local
            # position_offset: absolute position of the first token in this chunk.
            # CRITICAL: K must be encoded at absolute positions so that Q_n @ S is
            # correct when the recurrent decoder queries at absolute position n.
            return self._parallel_prefill_state(x, prev_state=prev_state,
                                                offset=position_offset)
        else:
            return self._recurrent_forward(x, prev_state, position_offset)

    def _parallel_forward(self, x):
        B, T, _ = x.shape
        H, D = self.n_heads, self.d_head

        Q = self.W_Q(x).reshape(B, T, H, D).transpose(0, 2, 1, 3)
        K = self.W_K(x).reshape(B, T, H, D).transpose(0, 2, 1, 3)
        V = self.W_V(x).reshape(B, T, H, D).transpose(0, 2, 1, 3)

        # Apply xPos (rotation + exponential scaling)
        Q, K = self.xpos(Q, K, offset=0)

        # D_matrix: lazy-evaluate once per unique T, then reuse as a constant.
        # mx.power(gammas, T×T) adds ~6M elementwise-pow ops to every forward
        # graph — caching eliminates that repeated GPU work across all steps.
        if T != self._cached_D_T:
            positions = mx.arange(T).astype(mx.float32)
            decay = positions[:, None] - positions[None, :]  # (T, T)
            mask = (decay >= 0).astype(mx.float32)
            gammas = self._gammas.reshape(-1, 1, 1)  # (H, 1, 1)
            D_matrix = mx.power(gammas, decay[None, :, :] * mask[None, :, :])
            # CRITICAL: Clamp to epsilon to prevent float16 underflow.
            # At T=1024, gamma=0.969: 0.969^1000 ≈ 1.4e-14 — deep subnormal in float16.
            # Without this clamp, gradients vanish → NaN during backprop.
            D_matrix = mx.maximum(D_matrix, 1e-6)
            D_matrix = D_matrix * mask[None, :, :]  # (H, T, T) — mask zeros out future
            mx.eval(D_matrix)         # materialise as a constant — breaks recompute chain
            object.__setattr__(self, '_cached_D', D_matrix)
            object.__setattr__(self, '_cached_D_T', T)
        D_matrix = self._cached_D

        # Retention: (Q @ K^T * D) @ V
        # Cast Q and K to float32 BEFORE the QK^T matmul.
        # Root cause of NaN after step ~60k: W_Q/W_K weights grow to std≥1.5 during
        # training. At that point Q@K^T elements (d_head=128 sum) can exceed float16
        # max (65504), producing NaN in both the forward AND the backward pass.
        # Casting here fixes both: float32 forward is stable, and MLX computes the
        # gradient of Q and K through the float32 matmul (no float16 grad overflow).
        qk = Q.astype(mx.float32) @ mx.swapaxes(K.astype(mx.float32), -1, -2)  # float32
        qk = qk * D_matrix[None, :, :, :]  # float32 * float32 = float32

        # qk is already float32; cast V and do the T=1024 sum in float32 too.
        out = (qk @ V.astype(mx.float32)).astype(x.dtype)  # (B, H, T, D)

        # Reshape: (B, H, T, D) -> (B, T, d_model)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)

        # GroupNorm — MLX takes (B, T, d_model) directly
        out = self.group_norm(out)
        out = self.W_O(out)
        return out, None

    def _parallel_prefill_state(self, x, prev_state=None, offset=0):
        """
        Parallel forward pass + extract recurrent state S_T for generation.

        Replaces the O(T) serial recurrent prefill loop with a single set of
        batched matmuls — reduces kernel dispatches from T×layers to 1×layers.

        S_T = Σ_{t=0}^{T-1}  gamma^(T-1-t) * K_t^T @ V_t
            = (decay_weighted K)^T @ V   — one batched matmul per head

        K already has xPos applied (same rotation as training), so the state
        is bit-for-bit identical to what T serial recurrent steps would produce.

        Chunkwise chaining (prev_state is not None):
            S_new = gamma^T * S_prev + S_local
        This enables correct multi-chunk prefill for prompts of any length.
        The output x does not include cross-chunk attention (acceptable — only
        state matters for subsequent generation quality).

        Returns: (output, S_T)
            output : (B, T, d_model)  — same as _parallel_forward
            S_T    : (B, H, D, D) float32 — recurrent state after all T tokens
        """
        B, T, _ = x.shape
        H, D = self.n_heads, self.d_head

        Q = self.W_Q(x).reshape(B, T, H, D).transpose(0, 2, 1, 3)
        K = self.W_K(x).reshape(B, T, H, D).transpose(0, 2, 1, 3)
        V = self.W_V(x).reshape(B, T, H, D).transpose(0, 2, 1, 3)
        # offset = absolute position of token 0 in this chunk.
        # xPos Q@K^T is translation-invariant so output is unaffected by offset.
        # But K stored in S_T must be at absolute positions so that the recurrent
        # decoder's Q_n @ S_T gives rotation(n - abs_t) * scale^(n - abs_t).
        Q, K = self.xpos(Q, K, offset=offset)

        # ── Parallel output (reuse D-matrix cache) ────────────────────────
        if T != self._cached_D_T:
            positions = mx.arange(T).astype(mx.float32)
            decay = positions[:, None] - positions[None, :]
            mask = (decay >= 0).astype(mx.float32)
            gammas = self._gammas.reshape(-1, 1, 1)
            D_matrix = mx.power(gammas, decay[None, :, :] * mask[None, :, :])
            D_matrix = mx.maximum(D_matrix, 1e-6)
            D_matrix = D_matrix * mask[None, :, :]
            mx.eval(D_matrix)
            object.__setattr__(self, '_cached_D', D_matrix)
            object.__setattr__(self, '_cached_D_T', T)
        D_matrix = self._cached_D

        # Same float32 fix as _parallel_forward: cast Q, K before QK^T and
        # use float32 for the T=1024 sum. (The original code had no float32
        # cast here at all — both sources of overflow were present.)
        qk = Q.astype(mx.float32) @ mx.swapaxes(K.astype(mx.float32), -1, -2)
        qk = qk * D_matrix[None, :, :, :]
        out = (qk @ V.astype(mx.float32)).astype(x.dtype)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
        out = self.group_norm(out)
        out = self.W_O(out)

        # ── Extract recurrent state S_T ────────────────────────────────────
        # decay_weights[h, t] = gamma_h^(T-1-t): weight for K_t in the final state
        t_idx = mx.arange(T).astype(mx.float32)
        decay_weights = mx.power(
            self._gammas[:, None],         # (H, 1)
            (T - 1 - t_idx)[None, :]       # (1, T)
        )  # (H, T)
        # K has xPos applied — same as what recurrent mode stores in state
        weighted_K = K * decay_weights[None, :, :, None]  # (B, H, T, D)
        # S_T[b,h] = weighted_K[b,h]^T @ V[b,h]  →  (B, H, D, D) float32
        S_local = mx.swapaxes(weighted_K.astype(mx.float32), -1, -2) @ V.astype(mx.float32)

        # ── Chain with previous chunk state ───────────────────────────────
        if prev_state is not None:
            # S_new = gamma^T * S_prev + S_local
            # gamma^T per head: (H,) → (1, H, 1, 1)
            gamma_T = mx.power(self._gammas, mx.array(float(T))).reshape(1, -1, 1, 1)
            S_T = gamma_T.astype(mx.float32) * prev_state + S_local
        else:
            S_T = S_local

        return out, S_T

    def _recurrent_forward(self, x, prev_state, position_offset):
        """Single-step recurrence. x: (B, 1, d_model)"""
        B = x.shape[0]
        H, D = self.n_heads, self.d_head

        Q = self.W_Q(x).reshape(B, 1, H, D).transpose(0, 2, 1, 3)
        K = self.W_K(x).reshape(B, 1, H, D).transpose(0, 2, 1, 3)
        V = self.W_V(x).reshape(B, 1, H, D).transpose(0, 2, 1, 3)

        # xPos at current position
        Q, K = self.xpos(Q, K, offset=position_offset)

        # S_t = gamma * S_{t-1} + K_t^T @ V_t
        # State kept in FLOAT32: for gamma=0.999 the steady-state magnitude is
        # ~1000× the KV product amplitude. float16 max is 65504; if any KV element
        # exceeds ~65 the state overflows, producing NaN/Inf → \ufffd garbage tokens.
        # Keeping S_t in float32 costs no extra compute — it's just a buffer.
        if prev_state is None:
            prev_state = mx.zeros((B, H, D, D), dtype=mx.float32)

        kv = mx.swapaxes(K, -1, -2) @ V  # (B, H, D, D) — float16 compute
        gammas = self._gammas.reshape(1, -1, 1, 1)
        new_state = (gammas.astype(mx.float32) * prev_state
                     + kv.astype(mx.float32))              # float32 accumulation

        # Output: compute matmul in float32 so that large new_state values
        # (γ=0.999 steady-state ~1000× KV amplitude) don't overflow when
        # cast to float16.  Cast the result back to float16 afterward.
        out = (Q.astype(mx.float32) @ new_state).astype(Q.dtype)  # (B, H, 1, D)
        out = out.transpose(0, 2, 1, 3).reshape(B, 1, self.d_model)
        out = self.group_norm(out)
        out = self.W_O(out)

        return out, new_state
