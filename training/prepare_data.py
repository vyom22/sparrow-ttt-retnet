"""
Data preparation for Sparrow 154M pre-training.

As used in March 2026 (datasets 2.x). Some of these Hugging Face datasets have since
moved, been gated, or dropped script loading, so expect to adjust names/arguments.
The 2x A100 run log records a build of ~1.82B tokens (--total_tokens 2_000_000_000;
the medical and conversational sources ran out before their targets):
  FineWeb 796M, DCLM 398M, medical 467M, conversational 161M.
The size of the build used for the later 2x H200 run was not recorded.

Downloads and tokenizes:
  FineWeb sample-10BT       → data/fineweb_train.bin + data/fineweb_val.bin    (40%)
  DCLM baseline             → data/dclm_train.bin    + data/dclm_val.bin       (20%)
  Medical corpus            → data/medical_train.bin + data/medical_val.bin    (25%)
    - PubMed abstracts (pubmed_qa + pubmed central subset)
    - MedQA USMLE questions
    - Medical instruction text (medalpaca)
  Conversational corpus     → data/conversational_train.bin + ..._val.bin      (15%)
    - OpenHermes 2.5 conversations
    - Alpaca instruction data

Token format: uint16 GPT-2 tiktoken IDs.
Val split: last 0.5% of each source.

Usage:
  pip install datasets tiktoken tqdm
  python training/prepare_data.py --total_tokens 2_000_000_000

For quick smoke test:
  python training/prepare_data.py --total_tokens 100_000_000
"""
import os, sys, argparse
import numpy as np
import tiktoken
from tqdm import tqdm

os.makedirs('data', exist_ok=True)

ENC          = tiktoken.get_encoding('gpt2')
EOT          = ENC.eot_token      # 50256
VAL_FRACTION = 0.005              # 0.5% val split


def encode_text(text: str) -> list:
    """Encode text to GPT-2 token IDs with EOT separator."""
    return ENC.encode(text, allowed_special={'<|endoftext|>'}) + [EOT]


def save_bin(tokens: list, path: str):
    arr = np.array(tokens, dtype=np.uint16)
    arr.tofile(path)
    print(f"  Saved {path}: {len(arr):,} tokens ({len(arr)/1e6:.1f}M)")


def split_and_save(tokens: list, base_name: str):
    """Split into train (first 99.5%) and val (last 0.5%) and save both.

    Note: an earlier copy of this file sliced the val split as tokens[n_val:]
    (everything except the first 0.5%) instead of tokens[n_train:]. The A100 run log
    records ~3.6 GB of token files for 1.82B tokens, which is consistent with a small
    val split, not a 99.5% one. The slice is fixed here.
    """
    n_val   = max(1, int(len(tokens) * VAL_FRACTION))
    n_train = len(tokens) - n_val
    save_bin(tokens[:n_train], f"data/{base_name}_train.bin")
    save_bin(tokens[n_train:], f"data/{base_name}_val.bin")


# ── Source downloaders ────────────────────────────────────────────────────────

def prepare_fineweb(target_tokens: int):
    print(f"\n[1/4] FineWeb sample-10BT (target {target_tokens/1e6:.0f}M tokens)")
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT",
                      split="train", streaming=True, trust_remote_code=True)
    tokens = []
    with tqdm(total=target_tokens, unit='tok') as pbar:
        for ex in ds:
            t = encode_text(ex['text'])
            tokens.extend(t)
            pbar.update(len(t))
            if len(tokens) >= target_tokens:
                break
    split_and_save(tokens[:target_tokens], 'fineweb')


def prepare_dclm(target_tokens: int):
    print(f"\n[2/4] DCLM baseline (target {target_tokens/1e6:.0f}M tokens)")
    from datasets import load_dataset
    try:
        ds = load_dataset("mlfoundations/dclm-baseline-1.0",
                          split="train", streaming=True, trust_remote_code=True)
    except Exception:
        # Fallback: use RedPajama CommonCrawl if DCLM unavailable
        print("  DCLM unavailable — using RedPajama C4 as fallback")
        ds = load_dataset("togethercomputer/RedPajama-Data-1T",
                          name="c4", split="train", streaming=True,
                          trust_remote_code=True)
    tokens = []
    with tqdm(total=target_tokens, unit='tok') as pbar:
        for ex in ds:
            text = ex.get('text') or ex.get('content', '')
            if not text:
                continue
            t = encode_text(text)
            tokens.extend(t)
            pbar.update(len(t))
            if len(tokens) >= target_tokens:
                break
    split_and_save(tokens[:target_tokens], 'dclm')


def prepare_medical(target_tokens: int):
    """
    Medical corpus from multiple sources:
      - PubMed QA abstracts
      - MedQA USMLE (questions + explanations)
      - MedAlpaca medical meadow
      - Clinical guidelines text
    """
    print(f"\n[3/4] Medical corpus (target {target_tokens/1e6:.0f}M tokens)")
    from datasets import load_dataset

    tokens = []

    # Source A: PubMed QA — question + context + long_answer
    try:
        print("  Downloading PubMedQA...")
        ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled",
                          split="train", trust_remote_code=True)
        for ex in tqdm(ds, desc="  PubMedQA"):
            ctx  = " ".join(ex.get('context', {}).get('contexts', []))
            ans  = ex.get('long_answer', '')
            text = f"Question: {ex['question']}\nContext: {ctx}\nAnswer: {ans}"
            tokens.extend(encode_text(text))
            if len(tokens) >= target_tokens // 4:
                break
    except Exception as e:
        print(f"  PubMedQA failed: {e}")

    # Source B: MedQA USMLE
    try:
        print("  Downloading MedQA...")
        ds = load_dataset("GBaker/MedQA-USMLE-4-options",
                          split="train", trust_remote_code=True)
        for ex in tqdm(ds, desc="  MedQA"):
            opts = ex.get('options', {})
            opts_str = " | ".join(f"{k}: {v}" for k, v in opts.items())
            text = f"Medical question: {ex['question']}\nOptions: {opts_str}\nAnswer: {ex.get('answer','')}"
            tokens.extend(encode_text(text))
            if len(tokens) >= target_tokens // 2:
                break
    except Exception as e:
        print(f"  MedQA failed: {e}")

    # Source C: MedAlpaca medical meadow (instruction-style medical QA)
    try:
        print("  Downloading MedAlpaca...")
        ds = load_dataset("medalpaca/medical_meadow_mediqa",
                          split="train", trust_remote_code=True)
        for ex in tqdm(ds, desc="  MedAlpaca"):
            text = f"{ex.get('input','')}\n{ex.get('output','')}"
            tokens.extend(encode_text(text))
            if len(tokens) >= int(target_tokens * 0.7):
                break
    except Exception as e:
        print(f"  MedAlpaca failed: {e}")

    # Source D: PubMed abstracts streaming (fill remainder)
    if len(tokens) < target_tokens:
        try:
            print("  Downloading PubMed abstracts (streaming)...")
            ds = load_dataset("ccdv/pubmed-summarization", "document",
                              split="train", streaming=True, trust_remote_code=True)
            with tqdm(total=target_tokens - len(tokens), unit='tok') as pbar:
                for ex in ds:
                    text = ex.get('article', '') or ex.get('abstract', '')
                    if text:
                        t = encode_text(text)
                        tokens.extend(t)
                        pbar.update(len(t))
                    if len(tokens) >= target_tokens:
                        break
        except Exception as e:
            print(f"  PubMed abstracts failed: {e}")

    if len(tokens) < 1000:
        print("  WARNING: very few medical tokens collected — check internet access")
    split_and_save(tokens[:target_tokens], 'medical')


def prepare_conversational(target_tokens: int):
    """
    Conversational corpus:
      - OpenHermes 2.5 multi-turn conversations
      - Alpaca instruction-response pairs
      - Dolly15k instruction data
    """
    print(f"\n[4/4] Conversational corpus (target {target_tokens/1e6:.0f}M tokens)")
    from datasets import load_dataset

    tokens = []

    # Source A: OpenHermes 2.5 — diverse multi-turn conversations
    try:
        print("  Downloading OpenHermes 2.5...")
        ds = load_dataset("teknium/OpenHermes-2.5",
                          split="train", trust_remote_code=True)
        for ex in tqdm(ds, desc="  OpenHermes"):
            convs = ex.get('conversations', [])
            text  = "\n".join(f"{c['from'].capitalize()}: {c['value']}"
                              for c in convs)
            tokens.extend(encode_text(text))
            if len(tokens) >= target_tokens // 2:
                break
    except Exception as e:
        print(f"  OpenHermes failed: {e}")

    # Source B: Alpaca cleaned (instruction + response)
    try:
        print("  Downloading Alpaca...")
        ds = load_dataset("yahma/alpaca-cleaned",
                          split="train", trust_remote_code=True)
        for ex in tqdm(ds, desc="  Alpaca"):
            inp  = ex.get('input', '')
            text = (f"Instruction: {ex['instruction']}\n"
                    + (f"Input: {inp}\n" if inp else "")
                    + f"Response: {ex['output']}")
            tokens.extend(encode_text(text))
            if len(tokens) >= int(target_tokens * 0.75):
                break
    except Exception as e:
        print(f"  Alpaca failed: {e}")

    # Source C: Dolly 15k
    if len(tokens) < target_tokens:
        try:
            print("  Downloading Dolly...")
            ds = load_dataset("databricks/databricks-dolly-15k",
                              split="train", trust_remote_code=True)
            for ex in tqdm(ds, desc="  Dolly"):
                ctx  = ex.get('context', '')
                text = (f"Instruction: {ex['instruction']}\n"
                        + (f"Context: {ctx}\n" if ctx else "")
                        + f"Response: {ex['response']}")
                tokens.extend(encode_text(text))
        except Exception as e:
            print(f"  Dolly failed: {e}")

    if len(tokens) < 1000:
        print("  WARNING: very few conversational tokens — check internet access")
    split_and_save(tokens[:target_tokens], 'conversational')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--total_tokens', type=int, default=10_000_000_000,
                        help='Total tokens to prepare (default: 10B)')
    args = parser.parse_args()

    T = args.total_tokens
    # Mixture fractions
    targets = {
        'fineweb':        int(T * 0.40),
        'dclm':           int(T * 0.20),
        'medical':        int(T * 0.25),
        'conversational': int(T * 0.15),
    }

    print(f"Preparing {T/1e9:.1f}B tokens total:")
    for k, v in targets.items():
        print(f"  {k:<16} {v/1e6:>8.0f}M")

    prepare_fineweb(targets['fineweb'])
    prepare_dclm(targets['dclm'])
    prepare_medical(targets['medical'])
    prepare_conversational(targets['conversational'])

    print("\nData preparation complete.")
    print("   Files written to data/")
    for split in ['train', 'val']:
        for src in ['fineweb', 'dclm', 'medical', 'conversational']:
            p = f"data/{src}_{split}.bin"
            if os.path.exists(p):
                sz = os.path.getsize(p) / 1e9
                print(f"   {p}: {sz:.2f} GB")


if __name__ == '__main__':
    main()
