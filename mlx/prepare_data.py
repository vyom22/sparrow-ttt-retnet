"""
prepare_data.py — Download, tokenize, and blend FineWeb + DCLM into train/val shards.

FULL RUN (10B tokens):
    TOTAL_TOKENS = 10_000_000_000  ← default below

Usage:
    pip install datasets tiktoken
    python prepare_data.py

Output:
    data/fineweb_dclm/train.bin   (~20 GB, np.memmap uint16)
    data/fineweb_dclm/val.bin     (~20 MB)

RAM usage: ~200 MB max (streaming shard-writer — no full array in memory).
Disk: ~20 GB free space required.
Time: 2–5 hours depending on download speed.
"""
import os
import sys
import struct
import numpy as np
import tiktoken
from datasets import load_dataset

# Force unbuffered output for live log monitoring
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)
sys.stderr = os.fdopen(sys.stderr.fileno(), 'w', buffering=1)

# ── Config ────────────────────────────────────────────────────────────────────
OUTPUT_DIR     = "data/fineweb_dclm"
TOTAL_TOKENS   = 10_000_000_000   # 10B tokens total
FINEWEB_RATIO  = 0.7              # 70% FineWeb sample-10BT
VAL_TOKENS     = 10_000_000       # 10M tokens held out for validation
SHARD_SIZE     = 50_000_000       # 50M-token ring buffer → ~100 MB RAM
REPORT_EVERY   = 100_000_000      # Print progress every 100M tokens

os.makedirs(OUTPUT_DIR, exist_ok=True)
enc = tiktoken.get_encoding("gpt2")
EOT = enc._special_tokens['<|endoftext|>']

# ── Streaming tokenizer ────────────────────────────────────────────────────────
def token_stream(ds_iter, max_tokens):
    """
    Generator: yields np.uint16 token arrays one document at a time.
    Stops after max_tokens total tokens have been yielded.
    """
    total = 0
    for doc in ds_iter:
        if total >= max_tokens:
            return
        text = doc.get('text', doc.get('content', ''))
        if not text or len(text) < 50:
            continue
        tokens = enc.encode_ordinary(text)
        tokens.append(EOT)
        arr = np.array(tokens, dtype=np.uint16)
        # Trim to stay within budget
        remaining = max_tokens - total
        if len(arr) > remaining:
            arr = arr[:remaining]
        yield arr
        total += len(arr)


# ── Shard writer ───────────────────────────────────────────────────────────────
def write_stream(token_gen, out_path, target_tokens, label, mode='wb'):
    """
    Writes token arrays from token_gen to out_path in SHARD_SIZE chunks.
    mode='wb'  → create/overwrite
    mode='ab'  → append to existing file
    Returns actual number of tokens written.
    """
    buf = np.empty(SHARD_SIZE, dtype=np.uint16)
    buf_pos = 0
    written = 0
    last_report = 0

    with open(out_path, mode) as f:
        for arr in token_gen:
            src = 0
            while src < len(arr):
                space = SHARD_SIZE - buf_pos
                chunk_len = min(len(arr) - src, space)
                buf[buf_pos: buf_pos + chunk_len] = arr[src: src + chunk_len]
                buf_pos += chunk_len
                src += chunk_len
                written += chunk_len

                if buf_pos == SHARD_SIZE:
                    f.write(buf.tobytes())
                    buf_pos = 0

                if written - last_report >= REPORT_EVERY:
                    pct = 100.0 * written / target_tokens if target_tokens else 0
                    print(f"  {label}: {written/1e6:.0f}M / {target_tokens/1e6:.0f}M tokens  ({pct:.1f}%)")
                    last_report = written

        # Flush remaining partial shard
        if buf_pos > 0:
            f.write(buf[:buf_pos].tobytes())

    return written


# ── Dataset loaders ────────────────────────────────────────────────────────────
def load_fineweb(split='train'):
    print("  Connecting to HuggingFaceFW/fineweb  (sample-10BT) ...")
    return load_dataset(
        "HuggingFaceFW/fineweb",
        name="sample-10BT",
        split=split,
        streaming=True,
    )


def load_dclm(split='train'):
    print("  Connecting to mlfoundations/dclm-baseline-1.0 ...")
    return load_dataset(
        "mlfoundations/dclm-baseline-1.0",
        split=split,
        streaming=True,
    )


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    fineweb_target = int(TOTAL_TOKENS * FINEWEB_RATIO)   # 7B tokens
    dclm_target    = TOTAL_TOKENS - fineweb_target        # 3B tokens
    train_target   = TOTAL_TOKENS - VAL_TOKENS

    val_path   = os.path.join(OUTPUT_DIR, 'val.bin')
    train_path = os.path.join(OUTPUT_DIR, 'train.bin')

    print("=" * 64)
    print("  TTT-RetNet Data Preparation  (10B token full run)")
    print("=" * 64)
    print(f"  Total tokens : {TOTAL_TOKENS/1e9:.1f}B")
    print(f"  FineWeb      : {fineweb_target/1e9:.1f}B  (70%)")
    print(f"  DCLM         : {dclm_target/1e9:.1f}B  (30%)")
    print(f"  Val held-out : {VAL_TOKENS/1e6:.0f}M tokens")
    print(f"  Output dir   : {OUTPUT_DIR}/")
    print(f"  Estimated disk: ~{TOTAL_TOKENS*2/1e9:.0f} GB")
    print()

    # ── Phase 1: FineWeb → val.bin (first 10M tokens) ──────────────────────
    print("[1/3]  Writing val.bin from FineWeb (first 10M tokens) ...")
    fw_ds = load_fineweb()
    fw_iter = iter(fw_ds)
    val_stream = token_stream(fw_iter, VAL_TOKENS)
    n_val = write_stream(val_stream, val_path, VAL_TOKENS, "val/FineWeb")
    print(f"  val.bin done: {n_val/1e6:.2f}M tokens  "
          f"({os.path.getsize(val_path)/1e6:.1f} MB)\n")

    # ── Phase 2: FineWeb → train.bin (next 6.99B tokens) ───────────────────
    fw_train_target = fineweb_target - VAL_TOKENS   # 6_990_000_000
    print(f"[2/3]  Writing FineWeb portion of train.bin ({fw_train_target/1e9:.2f}B tokens) ...")
    print("       (continuing the same FineWeb stream — no tokens wasted)\n")
    fw_train_stream = token_stream(fw_iter, fw_train_target)
    n_fw = write_stream(fw_train_stream, train_path, fw_train_target,
                        "train/FineWeb", mode='wb')
    print(f"\n  FineWeb train done: {n_fw/1e6:.0f}M tokens  "
          f"({os.path.getsize(train_path)/1e9:.2f} GB)\n")

    # ── Phase 3: DCLM → append to train.bin (3B tokens) ────────────────────
    print(f"[3/3]  Appending DCLM portion to train.bin ({dclm_target/1e9:.1f}B tokens) ...")
    dclm_ds = load_dclm()
    dclm_stream = token_stream(iter(dclm_ds), dclm_target)
    n_dclm = write_stream(dclm_stream, train_path, dclm_target,
                          "train/DCLM", mode='ab')
    print(f"\n  DCLM done: {n_dclm/1e6:.0f}M tokens appended\n")

    # ── Final stats ─────────────────────────────────────────────────────────
    total_train = n_fw + n_dclm
    train_bytes = os.path.getsize(train_path)
    val_bytes   = os.path.getsize(val_path)

    print("=" * 64)
    print("  Done!")
    print(f"  train.bin : {train_bytes/1e9:.2f} GB  ({total_train/1e9:.3f}B tokens)")
    print(f"  val.bin   : {val_bytes/1e6:.1f} MB  ({n_val/1e6:.1f}M tokens)")
    print()
    print("  Next step:")
    print("    python3 train.py --resume")
    print("=" * 64)


if __name__ == "__main__":
    main()
