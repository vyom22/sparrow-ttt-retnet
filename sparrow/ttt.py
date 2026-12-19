"""
TTT-Linear (Test-Time Training layer, Sun et al. 2024), PyTorch.

The hidden state is a weight matrix W_t that takes one gradient step per token on a
self-supervised reconstruction loss. Linearised form (all gradients taken at W0):

    W_t = W0 - eta * sum_{s<=t} clip(W0 theta_s - xi_s, +-0.3) theta_s^T / sqrt(D)
    out_t = W_t theta_t

The parallel (training) and recurrent (decoding) paths below compute the same
function; tests/test_equivalence.py checks this.

Numerical fixes found while training (see docs/TRAINING_JOURNEY.md):
  1. All inner-update ops in float32 (theta @ theta^T over 768 dims overflows bf16)
  2. Residual clipped at +-0.3 (prevents inner-loop gradient explosions)
  3. Dot products scaled by 1/sqrt(D) (without it the correction grows ~T*sqrt(D)
     and caused recurring loss spikes)
  4. eta's gradient scaled by 0.1 in training/train.py (meant as a 10x slower learning
     rate; under Adam a gradient scale mostly acts as a 10x larger epsilon instead)
  5. Recurrent residual evaluated at W0, not at the previous W (Bug 9)
"""
import math
import torch
import torch.nn as nn


def _ttt_inner_update(W0: torch.Tensor, theta: torch.Tensor,
                      xi: torch.Tensor, eta: torch.Tensor,
                      clip_val: float) -> torch.Tensor:
    """
    Linearised parallel TTT update (pure function).

    Args:
        W0      : (D, D)    initial inner-model weights
        theta   : (B, T, D) projected inputs
        xi      : (B, T, D) projected targets
        eta     : ()        inner learning rate (scalar tensor)
        clip_val: float     residual clip threshold

    Returns:
        output  : (B, T, D) in input dtype
    """
    original_dtype = theta.dtype
    theta_f = theta.float()
    xi_f    = xi.float()
    W0_f    = W0.float()

    W0_theta = torch.matmul(theta_f, W0_f.t())                    # (B, T, D)
    residual = torch.clamp(W0_theta - xi_f, -clip_val, clip_val)  # float32

    scale = 1.0 / math.sqrt(float(theta_f.shape[-1]))
    dots  = torch.matmul(theta_f, theta_f.transpose(-1, -2)) * scale  # (B, T, T)

    T    = theta_f.shape[1]
    mask = torch.tril(torch.ones(T, T, device=theta.device, dtype=torch.float32))
    dots = dots * mask

    correction = torch.matmul(dots, residual)                      # (B, T, D)
    output     = W0_theta - eta.float() * correction

    return output.to(original_dtype)


# torch.compile is used on CUDA only (kernel fusion for training). On CPU/MPS the
# plain function is used, so the model runs anywhere without a compiler toolchain.
_compiled_ttt_update = None


def ttt_update(W0, theta, xi, eta, clip_val):
    global _compiled_ttt_update
    if theta.is_cuda:
        if _compiled_ttt_update is None:
            _compiled_ttt_update = torch.compile(_ttt_inner_update, mode="default")
        return _compiled_ttt_update(W0, theta, xi, eta, clip_val)
    return _ttt_inner_update(W0, theta, xi, eta, clip_val)


class TTTLinear(nn.Module):
    """
    Test-Time Training layer (TTT-Linear).
    GroupNorm(1, d_model) on the output is equivalent to LayerNorm.
    """
    def __init__(self, d_model: int, ttt_lr: float = 0.001,
                 ttt_grad_clip: float = 0.3):
        super().__init__()
        self.d_model       = d_model
        self.ttt_grad_clip = ttt_grad_clip

        self.W_theta  = nn.Linear(d_model, d_model, bias=False)
        self.W_xi     = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm = nn.GroupNorm(1, d_model)

        # Learnable initial inner-model weights (near-identity start)
        self.W0  = nn.Parameter(torch.eye(d_model) * 0.01)

        # Learnable inner learning rate (its gradient is scaled by 0.1 during training)
        self.eta = nn.Parameter(torch.tensor(ttt_lr))

    def _apply_norm(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) -> GroupNorm per token -> (B, T, C)"""
        B, T, C = x.shape
        return self.norm(x.reshape(B * T, C, 1)).squeeze(-1).reshape(B, T, C)

    def forward(self, x: torch.Tensor, mode: str = 'parallel', prev_W=None):
        if mode == 'parallel':
            return self._parallel_forward(x)
        elif mode == 'prefill':
            return self._parallel_prefill_state(x, prev_W=prev_W)
        else:
            return self._recurrent_forward(x, prev_W)

    def _parallel_forward(self, x: torch.Tensor):
        theta  = self.W_theta(x)
        xi     = self.W_xi(x)
        output = ttt_update(self.W0, theta, xi, self.eta, self.ttt_grad_clip)
        output = self._apply_norm(output)
        output = self.out_proj(output)
        return output, None

    def _parallel_prefill_state(self, x: torch.Tensor, prev_W=None):
        """
        Parallel forward + extract W_T for recurrent generation.

        W_T = W0 - eta * sum_t clip(W0 theta_t - xi_t) theta_t^T / sqrt(D)

        Exact for a single prompt chunk (prev_W=None). Chaining chunks through prev_W
        is NOT equivalent to the recurrent mode (the residual is taken at prev_W and the
        chunk outputs ignore earlier chunks); sparrow/inference.py therefore prefills at
        most one chunk and continues recurrently.
        """
        B, T, D = x.shape
        theta   = self.W_theta(x)
        xi      = self.W_xi(x)

        output = ttt_update(self.W0, theta, xi, self.eta, self.ttt_grad_clip)
        output = self._apply_norm(output)
        output = self.out_proj(output)

        W_start = prev_W if prev_W is not None else self.W0.unsqueeze(0).expand(B, -1, -1)

        theta_f    = theta.float()
        xi_f       = xi.float()
        W_start_f  = W_start.float()

        Wt         = torch.matmul(theta_f, W_start_f.transpose(-1, -2))  # (B,T,D)
        residual   = torch.clamp(Wt - xi_f, -self.ttt_grad_clip, self.ttt_grad_clip)
        scale      = 1.0 / math.sqrt(float(D))
        grad_sum   = torch.matmul(residual.transpose(-1, -2), theta_f) * scale  # (B,D,D)
        W_T        = W_start_f - self.eta.float() * grad_sum

        return output, W_T

    def _recurrent_forward(self, x: torch.Tensor, prev_W=None):
        B, _, D = x.shape

        if prev_W is None:
            prev_W = self.W0.unsqueeze(0).expand(B, -1, -1).float()

        theta_f = self.W_theta(x).squeeze(1).float()   # (B, D)
        xi_f    = self.W_xi(x).squeeze(1).float()

        # The residual is evaluated at W0 (the fixed base weight), NOT at prev_W.
        # Training evaluates every residual against W0, so this keeps decoding
        # mathematically identical to training:
        #   W_t = W0 - eta * sum_{s<=t} clip(W0 theta_s - xi_s) theta_s^T / sqrt(D)
        # Using prev_W here (Bug 9) makes decoding diverge from the trained model.
        W0_f     = self.W0.float()                                          # (D, D)
        W0_pred  = torch.matmul(W0_f, theta_f.unsqueeze(-1)).squeeze(-1)   # (B, D)
        residual = torch.clamp(W0_pred - xi_f, -self.ttt_grad_clip, self.ttt_grad_clip)

        scale    = 1.0 / math.sqrt(float(D))
        grad     = torch.matmul(residual.unsqueeze(-1), theta_f.unsqueeze(-2)) * scale
        new_W    = prev_W - self.eta.float() * grad

        output   = torch.matmul(new_W, theta_f.unsqueeze(-1)).squeeze(-1)  # (B, D)
        output   = output.to(x.dtype).unsqueeze(1)                         # (B,1,D)
        output   = self._apply_norm(output)
        output   = self.out_proj(output)
        return output, new_W
