"""
Multi-Scale Retention (RetNet, Sun et al. 2023), PyTorch.

Three modes that compute the same function:
  parallel  : training form, O(T^2) per sequence, out = ((Q K^T) * D) V
  prefill   : parallel form that also returns the recurrent state S_T
  recurrent : one token at a time, O(1) per token, S_t = gamma * S_{t-1} + K_t^T V_t

Numerical fixes found while training (see docs/TRAINING_JOURNEY.md):
  1. D-matrix underflow: clamp to 1e-6 after pow() and BEFORE masking (bf16 subnormals -> NaN)
  2. QK^T overflow: Q, K, V cast to float32 before the matmul (d_head=128 sum overflows bf16)
  3. D-matrix cached once per sequence length
  4. GroupNorm applied per token: reshape (B*T, C, 1)
  5. Recurrent state kept in float32 (steady-state magnitude exceeds bf16 range)

Note on the released checkpoint: `_gammas` was stored in bfloat16 during training, so the
intended per-head decays [0.999, 0.9975, 0.9937, 0.9842, 0.9602, 0.9] were trained as
[1.0, 0.9961, 0.9922, 0.9844, 0.9609, 0.8984]. Head 0 therefore has no decay at all.
Loading the checkpoint restores exactly these trained values. See docs/LESSONS.md.
"""
import math
import torch
import torch.nn as nn

from .xpos import xPosEncoding


class MultiScaleRetention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, xpos_base: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads

        # Projections (no bias)
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

        # GroupNorm over heads, applied per token (see _apply_groupnorm)
        self.group_norm = nn.GroupNorm(n_heads, d_model)

        # Per-head gammas: log-spaced [0.999 ... 0.9] (non-trainable buffer)
        gammas = 1.0 - torch.exp(
            torch.linspace(math.log(1 - 0.999), math.log(1 - 0.9), n_heads)
        )
        self.register_buffer('_gammas', gammas)   # (n_heads,)

        # xPos encoding (uses gammas)
        self.xpos = xPosEncoding(self.d_head, n_heads, gammas, base=xpos_base)

        # D-matrix cache, rebuilt when T changes. Not saved in checkpoints.
        self._cached_D_T: int = -1
        self.register_buffer('_cached_D', torch.zeros(1), persistent=False)

    # ── helpers ───────────────────────────────────────────────────────────────
    def _build_D_matrix(self, T: int) -> torch.Tensor:
        """
        D[h, n, m] = gamma_h^(n-m)  if n >= m  else  0.

        CRITICAL: clamp to 1e-6 BEFORE zeroing future positions.
        gamma^1000 ~ 1e-14 is a deep subnormal in bf16 (min normal 6e-5),
        and subnormals produce NaN in bf16 tensor-core matmuls.
        """
        device = self._gammas.device
        pos    = torch.arange(T, dtype=torch.float32, device=device)
        decay  = pos.unsqueeze(1) - pos.unsqueeze(0)      # (T, T)
        mask   = (decay >= 0).float()
        gammas = self._gammas.view(-1, 1, 1)               # (H, 1, 1)
        D = torch.pow(gammas, decay.unsqueeze(0).abs() * mask.unsqueeze(0))  # (H,T,T)
        D = torch.clamp(D, min=1e-6)                       # prevent bf16 subnormals
        D = D * mask.unsqueeze(0)                          # zero upper triangle
        return D  # (H, T, T) float32

    def _get_D(self, T: int) -> torch.Tensor:
        if T != self._cached_D_T or self._cached_D.device != self._gammas.device:
            self._cached_D   = self._build_D_matrix(T)
            self._cached_D_T = T
        return self._cached_D

    def _apply_groupnorm(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) -> GroupNorm per token -> (B, T, C).
        Reshaping to (B*T, C, 1) normalises over the C/groups = 128 features of each
        head for each token, matching the original MLX GroupNorm semantics.
        """
        B, T, C = x.shape
        return self.group_norm(x.reshape(B * T, C, 1)).squeeze(-1).reshape(B, T, C)

    # ── forward modes ─────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor, mode: str = 'parallel',
                prev_state=None, position_offset: int = 0):
        if mode == 'parallel':
            return self._parallel_forward(x)
        elif mode == 'prefill':
            return self._parallel_prefill_state(x, prev_state=prev_state,
                                                offset=position_offset)
        else:
            return self._recurrent_forward(x, prev_state, position_offset)

    def _parallel_forward(self, x: torch.Tensor):
        """Standard parallel training forward. Returns (out, None)."""
        B, T, _ = x.shape
        H, D    = self.n_heads, self.d_head

        Q = self.W_Q(x).reshape(B, T, H, D).permute(0, 2, 1, 3)  # (B,H,T,D)
        K = self.W_K(x).reshape(B, T, H, D).permute(0, 2, 1, 3)
        V = self.W_V(x).reshape(B, T, H, D).permute(0, 2, 1, 3)

        Q, K = self.xpos(Q, K, offset=0)

        D_mat = self._get_D(T)  # (H, T, T) float32

        # float32 BEFORE QK^T: the d_head=128 dot product overflows bf16 once
        # Q/K weights grow (observed after ~60k steps in the MLX run)
        Q_f32 = Q.float()
        K_f32 = K.float()
        V_f32 = V.float()

        qk  = torch.matmul(Q_f32, K_f32.transpose(-1, -2))     # (B,H,T,T) f32
        qk  = qk * D_mat.unsqueeze(0)                           # broadcast over B
        out = torch.matmul(qk, V_f32).to(x.dtype)              # (B,H,T,D)

        out = out.permute(0, 2, 1, 3).reshape(B, T, self.d_model)
        out = self._apply_groupnorm(out)
        out = self.W_O(out)
        return out, None

    def _parallel_prefill_state(self, x: torch.Tensor, prev_state=None,
                                offset: int = 0):
        """
        Parallel forward + extract the retention state S_T for generation.

        S_T = sum_{t=0}^{T-1}  gamma^(T-1-t) * K_t^T @ V_t

        Use this for a single prompt chunk (prev_state=None). The chunk-chaining
        branch carries the state forward correctly, but the chunk's OUTPUTS do not
        attend to earlier chunks, so for long inputs use the recurrent mode
        (see sparrow/inference.py).
        """
        B, T, _ = x.shape
        H, D    = self.n_heads, self.d_head

        Q = self.W_Q(x).reshape(B, T, H, D).permute(0, 2, 1, 3)
        K = self.W_K(x).reshape(B, T, H, D).permute(0, 2, 1, 3)
        V = self.W_V(x).reshape(B, T, H, D).permute(0, 2, 1, 3)
        Q, K = self.xpos(Q, K, offset=offset)

        D_mat = self._get_D(T)
        Q_f32, K_f32, V_f32 = Q.float(), K.float(), V.float()
        qk  = torch.matmul(Q_f32, K_f32.transpose(-1, -2)) * D_mat.unsqueeze(0)
        out = torch.matmul(qk, V_f32).to(x.dtype)
        out = out.permute(0, 2, 1, 3).reshape(B, T, self.d_model)
        out = self._apply_groupnorm(out)
        out = self.W_O(out)

        # Extract S_T ──────────────────────────────────────────────────────
        t_idx         = torch.arange(T, dtype=torch.float32, device=x.device)
        decay_weights = torch.pow(
            self._gammas.float().unsqueeze(1),  # (H, 1)
            (T - 1 - t_idx).unsqueeze(0)        # (1, T)
        )  # (H, T)
        weighted_K = K_f32 * decay_weights.unsqueeze(0).unsqueeze(-1)  # (B,H,T,D)
        S_local    = torch.matmul(weighted_K.transpose(-1, -2), V_f32) # (B,H,D,D)

        if prev_state is not None:
            gamma_T = torch.pow(self._gammas.float(), float(T)).view(1, -1, 1, 1)
            S_T = gamma_T * prev_state.float() + S_local
        else:
            S_T = S_local

        return out, S_T  # S_T is float32

    def _recurrent_forward(self, x: torch.Tensor, prev_state, position_offset: int):
        """Single-token recurrent step. x: (B, 1, d_model)"""
        B = x.shape[0]
        H, D = self.n_heads, self.d_head

        Q = self.W_Q(x).reshape(B, 1, H, D).permute(0, 2, 1, 3)
        K = self.W_K(x).reshape(B, 1, H, D).permute(0, 2, 1, 3)
        V = self.W_V(x).reshape(B, 1, H, D).permute(0, 2, 1, 3)
        Q, K = self.xpos(Q, K, offset=position_offset)

        if prev_state is None:
            prev_state = torch.zeros(B, H, D, D, dtype=torch.float32,
                                     device=x.device)

        # Accumulate state in float32
        kv        = torch.matmul(K.float().transpose(-1, -2), V.float())  # (B,H,D,D)
        gammas    = self._gammas.view(1, -1, 1, 1)
        new_state = gammas.float() * prev_state + kv

        out = torch.matmul(Q.float(), new_state).to(x.dtype)   # (B,H,1,D)
        out = out.permute(0, 2, 1, 3).reshape(B, 1, self.d_model)
        out = self._apply_groupnorm(out)
        out = self.W_O(out)
        return out, new_state
