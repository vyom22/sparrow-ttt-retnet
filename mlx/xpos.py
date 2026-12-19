import mlx.core as mx
import mlx.nn as nn
import math


class xPosEncoding(nn.Module):
    """
    xPos: Extrapolatable Positional Embedding for RetNet.

    Applies to Q and K:
    - Rotary embedding (relative position via angle rotation)
    - Exponential scaling tied to per-head gamma (recurrent stability)

    For position n, head h with decay gamma_h:
        Q_n = rotate(Q_n, n*theta) * scale_h^n
        K_m = rotate(K_m, m*theta) * scale_h^(-m)

    Where scale_h = gamma_h^(1 / (2 * d_head))

    This means Q_n @ K_m^T contains:
        rotation_component * gamma_h^((n-m) / (2*d_head))

    The D matrix provides the REMAINING decay to reach total gamma_h^(n-m).
    """
    def __init__(self, d_head: int, n_heads: int, gammas: mx.array, base: float = 10000.0):
        super().__init__()
        self.d_head = d_head
        self.n_heads = n_heads

        # RoPE frequencies: (d_head/2,) shared across heads
        freqs = 1.0 / (base ** (mx.arange(0, d_head, 2).astype(mx.float32) / d_head))
        self._freqs = freqs

        # Per-head xPos magnitude scaling factor
        # scale_h = gamma_h^(1 / (2 * d_head))
        self._scales = mx.power(gammas, 1.0 / (2.0 * d_head))  # (n_heads,)

    def __call__(self, q, k, offset: int = 0):
        """
        Apply xPos to Q and K.

        Args:
            q: (B, H, T, d_head)
            k: (B, H, T, d_head)
            offset: position offset (for recurrent mode)

        Returns:
            q_xpos, k_xpos: same shapes with rotation + scaling
        """
        T = q.shape[2]
        positions = mx.arange(offset, offset + T).astype(mx.float32)

        # --- Rotation (RoPE-style) ---
        angles = positions[:, None] * self._freqs[None, :]  # (T, d_head/2)
        cos_a = mx.cos(angles)
        sin_a = mx.sin(angles)

        q_rot = self._apply_rotation(q, cos_a, sin_a)
        k_rot = self._apply_rotation(k, cos_a, sin_a)

        # --- Exponential Scaling (xPos) ---
        # scale_factors[h, t] = scales[h]^t
        scale_factors = mx.power(
            self._scales[:, None],      # (H, 1)
            positions[None, :]           # (1, T)
        )  # (H, T)

        q_scale = scale_factors[None, :, :, None]           # (1, H, T, 1)
        k_scale = (1.0 / scale_factors)[None, :, :, None]   # (1, H, T, 1)

        q_out = q_rot * q_scale
        k_out = k_rot * k_scale

        return q_out, k_out

    def _apply_rotation(self, x, cos, sin):
        """
        Rotary embedding: split x into halves, rotate.
        x: (B, H, T, d_head), cos/sin: (T, d_head/2)
        """
        d_half = x.shape[-1] // 2
        x1 = x[..., :d_half]
        x2 = x[..., d_half:]

        cos = cos[None, None, :, :]  # (1, 1, T, d_half)
        sin = sin[None, None, :, :]

        return mx.concatenate([
            x1 * cos - x2 * sin,
            x2 * cos + x1 * sin
        ], axis=-1)
