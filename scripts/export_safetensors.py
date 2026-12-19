"""
Convert the raw training checkpoint into the released inference file.

    python scripts/export_safetensors.py <training_ckpt.pt> <out_dir>

Writes:
  <out_dir>/sparrow-154m-base.safetensors   model weights + buffers (bf16, as trained)
  <out_dir>/config.json                     model hyperparameters

What is removed: the AdamW optimizer state and the `_cached_D` retention buffers
(a cached decay matrix that is rebuilt at runtime). Nothing else is changed: the
model was trained with bf16 parameters, so the bf16 export is bit-exact.
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sparrow.config import TTTRetNetConfig  # noqa: E402


def main(ckpt_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt["model"]
    step, val_loss = ckpt.get("step"), ckpt.get("val_loss")

    dropped = [k for k in state if k.endswith("_cached_D")]
    tensors = {k: v.contiguous() for k, v in state.items() if not k.endswith("_cached_D")}

    dtypes = {}
    for v in tensors.values():
        dtypes[str(v.dtype)] = dtypes.get(str(v.dtype), 0) + 1
    n_params = sum(v.numel() for k, v in tensors.items() if not k.split(".")[-1].startswith("_"))

    meta = {"format": "pt", "model": "sparrow-154m-base (TTT-RetNet)",
            "step": str(step), "val_loss": f"{val_loss:.4f}"}
    out_path = os.path.join(out_dir, "sparrow-154m-base.safetensors")
    save_file(tensors, out_path, metadata=meta)

    cfg = TTTRetNetConfig()
    config = {
        "architecture": "TTTRetNet",
        "vocab_size": cfg.vocab_size, "d_model": cfg.d_model, "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads, "d_head": cfg.d_head, "d_ffn": cfg.d_ffn,
        "xpos_base": cfg.xpos_base, "ttt_lr": cfg.ttt_lr, "ttt_grad_clip": cfg.ttt_grad_clip,
        "max_seq_len": cfg.max_seq_len, "tokenizer": "tiktoken:gpt2",
        "torch_dtype": "bfloat16", "training_step": step, "val_loss": round(float(val_loss), 4),
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"step={step} val_loss={val_loss:.4f}")
    print(f"dropped {len(dropped)} _cached_D buffers; kept {len(tensors)} tensors {dtypes}")
    print(f"parameters: {n_params:,}")
    print(f"wrote {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
