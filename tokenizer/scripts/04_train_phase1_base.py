"""
Step 4: Train Phase 1 — General Indic Base Tokenizer (40k vocab).

Uses train_from_iterator (not train) so we have a Python-level iterator
that reports real-time progress to both stdout AND a progress file.

Progress is written to: /tmp/sparrow_phase1_progress.log
Monitor live with:  tail -f /tmp/sparrow_phase1_progress.log
"""
import json
import sys
import time
import threading
from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Metaspace
from tokenizers.decoders import Metaspace as MetaspaceDecoder
from tokenizers.normalizers import NFKC

PROGRESS_FILE = "/tmp/sparrow_phase1_progress.log"

with open("data/weighted/phase1_files.json") as f:
    PHASE1_FILES = json.load(f)

with open("config/special_tokens.json") as f:
    special_tokens_config = json.load(f)

with open("config/tokenizer_config.json") as f:
    config = json.load(f)

ALL_SPECIAL_TOKENS = (
    special_tokens_config["structural_tokens"] +
    special_tokens_config["clinical_structure_tokens"] +
    special_tokens_config["pii_tokens"] +
    special_tokens_config["medical_semantic_tokens"] +
    special_tokens_config["language_context_tokens"] +
    special_tokens_config["healthcare_system_tokens"]
)


def log(msg: str):
    """Write to both stdout (flushed) and the progress file."""
    timestamp = time.strftime("%H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line, flush=True)
    with open(PROGRESS_FILE, "a") as f:
        f.write(line + "\n")


def count_lines(files: list) -> dict:
    """Count lines in each file upfront so we can show % progress."""
    log("Counting lines in corpus files...")
    counts = {}
    for path in set(files):  # unique files only
        p = Path(path)
        if p.exists():
            count = sum(1 for _ in open(path, "r", encoding="utf-8", errors="ignore"))
            counts[path] = count
            log(f"  {p.name:45s} {count:>12,} lines  ({p.stat().st_size/(1024**3):.2f} GB)")
    return counts


def corpus_iterator(files: list, line_counts: dict):
    """
    Yields one line at a time from all corpus files.
    Reports progress every 500k lines to the progress file.
    Accounts for repeated files (oversampling).
    """
    REPORT_EVERY = 500_000

    # Total lines including repetitions
    total_lines = sum(line_counts.get(f, 0) for f in files)
    log(f"Total corpus size (with oversampling): {total_lines:,} lines")
    log("Starting corpus iteration for BPE training...")
    log("NOTE: BPE builds frequency table first, then performs merges.")
    log("      Progress below = corpus scanning phase only.")

    yielded = 0
    start_time = time.time()

    for file_idx, fpath in enumerate(files):
        p = Path(fpath)
        if not p.exists():
            log(f"  SKIP (not found): {fpath}")
            continue

        file_lines = line_counts.get(fpath, 0)
        log(f"  [{file_idx+1}/{len(files)}] Reading: {p.name} ({file_lines:,} lines)")

        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line
                    yielded += 1
                    if yielded % REPORT_EVERY == 0:
                        elapsed = time.time() - start_time
                        pct = 100 * yielded / total_lines if total_lines > 0 else 0
                        rate = yielded / elapsed if elapsed > 0 else 0
                        eta_s = (total_lines - yielded) / rate if rate > 0 else 0
                        eta_m = eta_s / 60
                        log(f"  Scanned {yielded:>12,} / {total_lines:,} lines "
                            f"({pct:5.1f}%)  "
                            f"rate={rate/1000:.0f}k/s  "
                            f"ETA={eta_m:.0f}m")

    elapsed = time.time() - start_time
    log(f"Corpus scan complete: {yielded:,} lines in {elapsed/60:.1f} min")
    log("BPE merge phase starting (this is single-threaded and takes longer)...")


def monitor_merges(output_dir: Path, vocab_target: int, check_interval: int = 60):
    """
    Background thread: once the tokenizer.json appears, report final vocab size.
    While waiting for merges to complete, prints heartbeat every minute.
    """
    merge_start = time.time()
    last_heartbeat = time.time()

    while True:
        time.sleep(10)
        now = time.time()

        # Check if output file appeared (training complete)
        if (output_dir / "tokenizer.json").exists():
            elapsed = time.time() - merge_start
            log(f"BPE merge phase COMPLETE in {elapsed/60:.1f} min")
            return

        # Heartbeat every minute
        if now - last_heartbeat >= check_interval:
            elapsed = now - merge_start
            log(f"  BPE merges in progress... {elapsed/60:.0f} min elapsed "
                f"(target: {vocab_target:,} tokens)")
            last_heartbeat = now


def build_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.normalizer = NFKC()
    # Metaspace: splits on whitespace, marks word boundaries with ▁
    # — allows numbers, punctuation, and mixed alphanumerics (HbA1c, mg/dL,
    #   500mg, Tab) to stay as single pre-tokens rather than being shredded.
    # MetaspaceDecoder enables perfect round-trip reconstruction.
    tokenizer.pre_tokenizer = Metaspace(replacement="▁", prepend_scheme="first")
    tokenizer.decoder = MetaspaceDecoder(replacement="▁", prepend_scheme="first")
    return tokenizer


if __name__ == "__main__":
    output_dir = Path("models/phase1_base_40k")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Clear progress log
    with open(PROGRESS_FILE, "w") as f:
        f.write(f"=== Sparrow Phase 1 Training Log ===\n")
        f.write(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    log("=" * 60)
    log("Phase 1: Training General Indic Base Tokenizer (40k)")
    log("=" * 60)
    log(f"Monitor live: tail -f {PROGRESS_FILE}")

    available_files = [f for f in PHASE1_FILES if Path(f).exists()]
    missing = set(PHASE1_FILES) - set(available_files)
    if missing:
        log(f"WARNING: Missing files: {missing}")
    if not available_files:
        log("ERROR: No corpus files available.")
        sys.exit(1)

    log(f"Corpus files: {len(available_files)}")

    # Count lines first (for % progress reporting)
    line_counts = count_lines(available_files)

    # Build tokenizer
    tokenizer = build_tokenizer()

    trainer = BpeTrainer(
        vocab_size=config["training"]["phase1_vocab_size"],
        special_tokens=ALL_SPECIAL_TOKENS,
        min_frequency=config["training"]["min_frequency"],
        show_progress=True,
        initial_alphabet=[],
    )

    log(f"Target vocab size: {config['training']['phase1_vocab_size']:,}")
    log(f"Special tokens: {len(ALL_SPECIAL_TOKENS)}")
    log(f"Min frequency: {config['training']['min_frequency']}")

    # Start merge monitor in background thread
    monitor_thread = threading.Thread(
        target=monitor_merges,
        args=(output_dir, config["training"]["phase1_vocab_size"]),
        daemon=True
    )
    monitor_thread.start()

    # Train using iterator (Python-level, gives us progress visibility)
    train_start = time.time()
    tokenizer.train_from_iterator(
        corpus_iterator(available_files, line_counts),
        trainer=trainer,
        length=sum(line_counts.get(f, 0) for f in available_files),
    )
    train_elapsed = time.time() - train_start

    log(f"Training complete in {train_elapsed/60:.1f} min")

    # Save
    tokenizer.save(str(output_dir / "tokenizer.json"))
    vocab_size = tokenizer.get_vocab_size()
    log(f"Saved tokenizer. Vocab size: {vocab_size:,}")

    # Sanity check
    log("Sanity check:")
    test_cases = [
        "रोगी को बुखार है",
        "நோயாளிக்கு காய்ச்சல்",
        "Apko problem hai",
        "Tab Metformin 500mg",
    ]
    for text in test_cases:
        encoded = tokenizer.encode(text)
        log(f"  '{text}' → {encoded.tokens}")

    log(f"Phase 1 DONE. Model: {output_dir}/tokenizer.json")
    log(f"Next step: python scripts/05_train_phase2_medical.py")
