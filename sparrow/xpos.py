"""
xPos Positional Encoding — PyTorch version.

Applies to Q and K in retention:
  - Rotary embedding  (relative position via sin/cos rotation, like RoPE)
  - Exponential scaling tied to per-head gamma  (recurrent state stability)

For position n, head h with decay gamma_h:
    Q_n = rotate(Q_n, n*theta) * scale_h^n
    K_m = rotate(K_m, m*theta) * scale_h^(-m)

  =>  Q_n @ K_m^T  contains  rotation(n-m) * gamma_h^((n-m)/(2*d_head))

The D-matrix provides the REMAINING decay to reach total gamma_h^(n-m).
"""
import math
import torch
import torch.nn as nn


class xPosEncoding(nn.Module):
    def __init__(self, d_head: int, n_heads: int, gammas: torch.Tensor,
                 base: float = 10000.0):
        super().__init__()
        self.d_head  = d_head
        self.n_heads = n_heads

        # RoPE frequencies — (d_head/2,) shared across heads
        freqs = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))
        self.register_buffer('_freqs', freqs)

        # Per-head xPos magnitude scale: scale_h = gamma_h^(1/(2*d_head))
        scales = torch.pow(gammas.float(), 1.0 / (2.0 * d_head))  # (n_heads,)
        self.register_buffer('_scales', scales)

    def forward(self, q: torch.Tensor, k: torch.Tensor,
                offset: int = 0) -> tuple:
        """
        Args:
            q, k : (B, H, T, d_head)
            offset: absolute position of token 0 (for chunked / recurrent mode)
        Returns:
            q_xpos, k_xpos : same shapes
        """
        T = q.shape[2]
        device = q.device
        positions = torch.arange(offset, offset + T, dtype=torch.float32,
                                 device=device)

        # ── Rotation (RoPE) ────────────────────────────────────────────────
        # CRITICAL: _freqs is a bf16 buffer (model.to(bfloat16) converts all buffers).
        # Cast to float32 before the multiply — freq values near 1e-4 to 1.0 are
        # representable in bf16 but lose precision that accumulates over large offsets.
        angles = positions.unsqueeze(1) * self._freqs.float().unsqueeze(0)  # (T, d_head/2)
        cos_a  = torch.cos(angles)   # (T, d_head/2)
        sin_a  = torch.sin(angles)

        q_rot = self._apply_rotation(q, cos_a, sin_a)
        k_rot = self._apply_rotation(k, cos_a, sin_a)

        # ── Exponential Scaling (xPos) ─────────────────────────────────────
        # NOTE: for gamma = 0.999, scale = 0.999^(1/256) ≈ 0.999996 (0.99959 for gamma = 0.9).
        # The training run cast the model, buffers included, to bf16 at construction, and
        # bf16 (spacing 1/256 just below 1.0) rounds every one of these scales to exactly 1.0.
        # pow(1.0, position) = 1.0, so in the released checkpoint the magnitude scaling is a
        # no-op and positions are encoded by the rotation alone (as in RoPE). The .float()
        # below cannot recover precision lost before training; it keeps pow() in fp32 for
        # models built and trained in fp32. See docs/LESSONS.md.
        # This matters especially for streaming at large position offsets (>1000 tokens).
        scale_factors = torch.pow(
            self._scales.float().unsqueeze(1),    # (H, 1) float32
            positions.unsqueeze(0)                 # (1, T) float32
        )  # (H, T)

        q_scale = scale_factors.unsqueeze(0).unsqueeze(-1)          # (1, H, T, 1)
        k_scale = (1.0 / scale_factors).unsqueeze(0).unsqueeze(-1)  # (1, H, T, 1)

        return q_rot * q_scale, k_rot * k_scale

    def _apply_rotation(self, x: torch.Tensor,
                        cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x: (B,H,T,d_head)  cos/sin: (T, d_head/2)"""
        d_half = x.shape[-1] // 2
        x1, x2 = x[..., :d_half], x[..., d_half:]
        cos = cos.unsqueeze(0).unsqueeze(0)  # (1,1,T,d_half)
        sin = sin.unsqueeze(0).unsqueeze(0)
        return torch.cat([x1 * cos - x2 * sin,
                          x2 * cos + x1 * sin], dim=-1)
