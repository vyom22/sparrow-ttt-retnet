"""
CPU tests on small random-init models (no weights download needed):

    python -m pytest tests -q

The key property: the parallel (training) form and the recurrent (O(1) decoding)
form compute the same function, for both retention and TTT.
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sparrow.config import TTTRetNetConfig  # noqa: E402
from sparrow.model import TTTRetNet  # noqa: E402
from sparrow import inference  # noqa: E402

torch.set_grad_enabled(False)


def tiny_model(vocab=512, seed=0, eta=0.05):
    torch.manual_seed(seed)
    cfg = TTTRetNetConfig(vocab_size=vocab, d_model=64, n_layers=2, n_heads=2, d_head=32,
                          d_ffn=128, dtype=torch.float32)
    model = TTTRetNet(cfg).eval()
    for blk in model.blocks:
        blk.ttt.eta.fill_(eta)  # make the TTT path matter (default init is 0.001)
        blk.ttt.W0.add_(0.05 * torch.randn_like(blk.ttt.W0))
    return model


def recurrent_logits(model, ids, stabilize_after=None):
    state = inference.State.empty(len(model.blocks))
    out = [inference.step(model, ids[:, t:t + 1], state, stabilize_after)
           for t in range(ids.shape[1])]
    return torch.stack(out, 1), state


def test_init_loss_is_uniform():
    model = tiny_model()
    ids = torch.randint(0, 512, (2, 64))
    _, loss = model(ids[:, :-1], targets=ids[:, 1:])
    assert abs(loss.item() - math.log(512)) < 0.5


@pytest.mark.parametrize("T", [1, 7, 64])
def test_parallel_equals_recurrent(T):
    model = tiny_model()
    ids = torch.randint(0, 512, (1, T))
    par, _ = model(ids)
    rec, _ = recurrent_logits(model, ids)
    assert torch.allclose(par, rec, atol=1e-4, rtol=1e-4), (par - rec).abs().max()


def test_prefill_state_matches_recurrent_state():
    model = tiny_model()
    ids = torch.randint(0, 512, (1, 48))
    last, pstate = inference.prefill(model, ids)
    rec, rstate = recurrent_logits(model, ids)
    assert torch.allclose(last, rec[:, -1], atol=1e-4, rtol=1e-4)
    for a, b in zip(pstate.ret + pstate.ttt, rstate.ret + rstate.ttt):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()


def test_prefill_then_decode_matches_parallel():
    model = tiny_model()
    ids = torch.randint(0, 512, (1, 40))
    par, _ = model(ids)
    _, state = inference.prefill(model, ids[:, :25])
    for t in range(25, 40):
        logits = inference.step(model, ids[:, t:t + 1], state)
        assert torch.allclose(logits, par[:, t], atol=1e-4, rtol=1e-4)


def test_stabilizer_is_inactive_before_threshold_and_restores_gamma():
    model = tiny_model()
    gammas_before = [b.retention._gammas.clone() for b in model.blocks]
    ids = torch.randint(0, 512, (1, 30))
    raw, _ = recurrent_logits(model, ids, stabilize_after=None)
    late, _ = recurrent_logits(model, ids, stabilize_after=20)
    assert torch.allclose(raw[:, :20], late[:, :20], atol=1e-6)
    assert not torch.allclose(raw[:, 20:], late[:, 20:], atol=1e-6)
    for b, g in zip(model.blocks, gammas_before):
        assert torch.equal(b.retention._gammas, g)


def test_safetensors_roundtrip(tmp_path):
    from safetensors.torch import save_file
    model = tiny_model()
    path = tmp_path / "tiny.safetensors"
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path))
    # load into a fresh model of the same shape
    fresh = tiny_model(seed=1)
    from safetensors.torch import load_file
    fresh.load_state_dict(load_file(str(path)), strict=True)
    ids = torch.randint(0, 512, (1, 16))
    assert torch.equal(model(ids)[0], fresh(ids)[0])


def test_generate_runs_end_to_end():
    model = tiny_model(vocab=50257)
    text = inference.generate(model, "Hello world", max_new_tokens=8, greedy=True)
    assert isinstance(text, str)
    again = inference.generate(model, "Hello world", max_new_tokens=8, greedy=True)
    assert text == again
