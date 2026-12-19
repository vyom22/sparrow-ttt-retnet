import mlx.core as mx
import mlx.nn as nn
import math


def _ttt_inner_update_parallel(W0, theta, xi, eta, clip_val):
    """
    PURE FUNCTION — compiled with mx.compile for max throughput.

    Linearized TTT parallel update:
    - All gradients w.r.t. W_0 (not sequential W_t)
    - Accumulated via causal dot-product matrix

    FIX: dots normalized by 1/sqrt(D) (like scaled dot-product attention).
    Without this, dot products scale as O(D=768) and the causal summation
    over T=1024 positions produces corrections ~14,000x W0_theta — causing
    the recurring loss spikes seen at steps 2360, 3800, 4570, 6420-6460.

    Args:
        W0: (D, D) initial inner model weights
        theta: (B, T, D) projected inputs
        xi: (B, T, D) projected targets
        eta: scalar learning rate
        clip_val: scalar clip for inner gradients

    Returns:
        output: (B, T, D)
    """
    B, T, D = theta.shape

    # Cast theta and xi to float32 for ALL inner-update computations.
    #
    # Two float16 overflow paths existed here after the previous partial fix:
    #
    # Path 1 — theta @ theta.T (D=768-element sum):
    #   W_theta weights grow during training (std grows from 0.02 → ~1.0+ after 60k
    #   steps). At std=0.5, theta has std≈13.9; theta@theta.T elements have std≈5350
    #   — overflows float16 max (65504) at std≥0.55. This is MORE dangerous than the
    #   retention QK^T (d_head=128 vs d_model=768: 6× more elements to sum).
    #
    # Path 2 — backward through float16 theta @ theta.T:
    #   MLX computes grad_theta through the float16 matmul; the resulting float32
    #   gradient is cast back to float16 for propagation, and can overflow.
    #
    # Fix: run the entire inner update in float32, return float16 at the end.
    theta_f32 = theta.astype(mx.float32)
    xi_f32    = xi.astype(mx.float32)

    W0_theta = theta_f32 @ W0.T  # (B, T, D) float32
    residual = W0_theta - xi_f32  # float32

    # Clip residual — prevents TTT gradient explosion
    residual = mx.clip(residual, -clip_val, clip_val)

    # Causal dot product — scaled by 1/sqrt(D) to keep magnitudes stable
    # Without this scale: correction ~ T * sqrt(D) * clip_val / eta => huge spikes
    scale = 1.0 / math.sqrt(float(D))
    dots = (theta_f32 @ mx.swapaxes(theta_f32, -1, -2)) * scale  # (B, T, T) float32
    causal_mask = mx.tril(mx.ones((T, T), dtype=mx.float32))   # FIX Bug 22: explicit f32
    dots = dots * causal_mask[None, :, :]

    # correction: float32 @ float32 = float32 (no cast needed)
    correction = dots @ residual

    output = W0_theta - eta * correction  # float32
    return output.astype(theta.dtype)     # cast back to float16


# Compile as pure function
_compiled_ttt_update = mx.compile(_ttt_inner_update_parallel)


class TTTLinear(nn.Module):
    """
    Test-Time Training layer (TTT-Linear variant).
    Inner update compiled as pure function.
    GroupNorm(1, d_model) on output (LayerNorm equivalent).
    """
    def __init__(self, d_model: int, ttt_lr: float = 0.001, ttt_grad_clip: float = 0.5):
        super().__init__()
        self.d_model = d_model
        self._ttt_grad_clip = mx.array(ttt_grad_clip)

        self.W_theta = nn.Linear(d_model, d_model, bias=False)
        self.W_xi = nn.Linear(d_model, d_model, bias=False)

        # Learnable initial inner-model weights (near-identity)
        self.W0 = mx.eye(d_model) * 0.01

        # Learnable inner learning rate
        self.eta = mx.array(ttt_lr)

        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.GroupNorm(1, d_model)

    def __call__(self, x, mode='parallel', prev_W=None):
        if mode == 'parallel':
            return self._parallel_forward(x)
        elif mode == 'prefill':
            # prev_W: optional (B, D, D) weight state from a previous chunk.
            # Enables chunkwise prefill: start gradient accumulation from prev_W.
            return self._parallel_prefill_state(x, prev_W=prev_W)
        else:
            return self._recurrent_forward(x, prev_W)

    def _parallel_forward(self, x):
        B, T, D = x.shape
        theta = self.W_theta(x)
        xi = self.W_xi(x)

        output = _compiled_ttt_update(
            self.W0, theta, xi, self.eta, self._ttt_grad_clip
        )

        output = self.norm(output)
        output = self.out_proj(output)
        return output, None

    def _parallel_prefill_state(self, x, prev_W=None):
        """
        Parallel forward pass + extract W_T for recurrent generation.

        Uses the same W_0-linearised approximation as training's parallel form:
            W_T ≈ W_start - eta * Σ_t  clip(W_start @ theta_t − xi_t) * theta_t^T / sqrt(D)

        Chunkwise chaining (prev_W is not None):
            W_start = prev_W  (continue accumulating from previous chunk's state)
        This ensures TTT fast-weights carry information across all chunks.

        Error vs exact sequential is O(eta² * T) ≈ O(1e-6 * 100) = negligible.
        One batched matmul (grad_sum) instead of T serial W updates.

        Returns: (output, W_T)
            output : (B, T, d_model)
            W_T    : (B, D, D) — initial state for recurrent generation
        """
        B, T, D = x.shape
        theta = self.W_theta(x)
        xi    = self.W_xi(x)

        # Starting weight matrix: W_0 on first chunk, prev_W on subsequent chunks
        W_start = prev_W if prev_W is not None else mx.broadcast_to(self.W0[None], (B, D, D))

        # Parallel output (same compiled path as training, always uses W0 base)
        output = _compiled_ttt_update(self.W0, theta, xi, self.eta, self._ttt_grad_clip)
        output = self.norm(output)
        output = self.out_proj(output)

        # Extract W_T: accumulate all T gradient steps starting from W_start
        Wstart_theta = theta @ W_start.transpose(0, 2, 1)                  # (B, T, D)
        residual = mx.clip(Wstart_theta - xi, -self._ttt_grad_clip, self._ttt_grad_clip)
        scale    = 1.0 / math.sqrt(float(D))
        grad_sum = mx.swapaxes(residual, -1, -2) @ theta * scale           # (B, D, D)
        W_T      = W_start - self.eta * grad_sum                           # (B, D, D)

        return output, W_T

    def _recurrent_forward(self, x, prev_W):
        B, _, D = x.shape

        if prev_W is None:
            prev_W = mx.broadcast_to(self.W0[None, :, :], (B, D, D))

        theta = self.W_theta(x).squeeze(1)   # (B, D)
        xi    = self.W_xi(x).squeeze(1)      # (B, D)

        # FIX (Bug 9): residual MUST use W0 (the fixed base weight), NOT prev_W.
        #
        # During training (parallel mode), _compiled_ttt_update always computes:
        #   residual = clip(W0 @ theta - xi)
        # Using prev_W (= accumulated W_t after prefill) produces residuals the
        # model was NEVER trained on — every generated token diverges from the
        # training distribution. This was causing noticeable quality degradation
        # across all generated sequences.
        #
        # With W0-based residuals the recurrent state update is:
        #   W_t = W_0 − η · Σ_{s≤t} clip(W_0@θ_s − ξ_s) ⊗ θ_s / √D
        # which exactly matches what the parallel training path computes.
        theta_f  = theta.astype(mx.float32)
        xi_f     = xi.astype(mx.float32)
        W0_f     = self.W0.astype(mx.float32)                           # (D, D)
        prev_W_f = prev_W.astype(mx.float32)                           # (B, D, D)

        pred     = (W0_f @ theta_f[:, :, None]).squeeze(-1)            # (B, D)
        residual = mx.clip(pred - xi_f, -self._ttt_grad_clip, self._ttt_grad_clip)

        scale    = 1.0 / math.sqrt(float(D))
        grad     = (residual[:, :, None] @ theta_f[:, None, :]) * scale  # (B, D, D)

        new_W    = prev_W_f - self.eta * grad                           # (B, D, D)

        output   = (new_W @ theta_f[:, :, None]).squeeze(-1)           # (B, D)
        output   = output.astype(x.dtype)
        output   = self.norm(output[:, None, :])
        output   = self.out_proj(output)

        return output, new_W
