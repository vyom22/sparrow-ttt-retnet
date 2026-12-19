"""
Step 5: Train Phase 2 — Medical Expansion to 64k Vocabulary.

Uses train_from_iterator for real-time progress visibility.
Monitor live: tail -f /tmp/sparrow_phase2_progress.log

The weighted corpus (medical files repeated 4-8x) ensures medical terminology
dominates BPE merge decisions without wasting disk space.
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

PROGRESS_FILE = "/tmp/sparrow_phase2_progress.log"

with open("data/weighted/phase2_files.json") as f:
    PHASE2_FILES = json.load(f)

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
    timestamp = time.strftime("%H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line, flush=True)
    with open(PROGRESS_FILE, "a") as f:
        f.write(line + "\n")


def count_lines(files: list) -> dict:
    """Count lines per unique file."""
    log("Counting lines in corpus files...")
    counts = {}
    for path in set(files):
        p = Path(path)
        if p.exists():
            count = sum(1 for _ in open(path, "r", encoding="utf-8", errors="ignore"))
            counts[path] = count
    return counts


def corpus_iterator(files: list, line_counts: dict):
    """Yields lines from all files (with repeats for oversampling). Reports progress."""
    REPORT_EVERY = 100_000
    total_lines = sum(line_counts.get(f, 0) for f in files)
    log(f"Total corpus lines (with oversampling): {total_lines:,}")

    # Show breakdown
    from collections import Counter
    file_counts = Counter(files)
    for fpath, reps in sorted(file_counts.items(), key=lambda x: -x[1]):
        sz = Path(fpath).stat().st_size / (1024**2)
        log(f"  {Path(fpath).name:45s} x{reps}  ({sz:.1f} MB)")

    log("Starting corpus iteration...")
    yielded = 0
    start_time = time.time()

    for file_idx, fpath in enumerate(files):
        p = Path(fpath)
        if not p.exists():
            log(f"  SKIP: {fpath}")
            continue
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line
                    yielded += 1
                    if yielded % REPORT_EVERY == 0:
                        elapsed = time.time() - start_time
                        pct = 100 * yielded / total_lines if total_lines else 0
                        rate = yielded / elapsed if elapsed > 0 else 0
                        eta_s = (total_lines - yielded) / rate if rate > 0 else 0
                        log(f"  Scanned {yielded:>10,} / {total_lines:,} lines "
                            f"({pct:5.1f}%)  rate={rate/1000:.0f}k/s  ETA={eta_s/60:.1f}m")

    elapsed = time.time() - start_time
    log(f"Scan complete: {yielded:,} lines in {elapsed:.1f}s")
    log("BPE merge phase starting (single-threaded)...")


def get_phase1_vocab() -> list:
    phase1_path = Path("models/phase1_base_40k/tokenizer.json")
    if not phase1_path.exists():
        raise FileNotFoundError("Phase 1 tokenizer not found. Run script 04 first.")
    with open(phase1_path) as f:
        data = json.load(f)
    vocab = list(data["model"]["vocab"].keys())
    log(f"Loaded {len(vocab):,} tokens from Phase 1 as seed alphabet")
    return vocab


def monitor_merges(output_dir: Path, vocab_target: int):
    """Background heartbeat every 30s while merges run."""
    start = time.time()
    last = time.time()
    while True:
        time.sleep(10)
        if (output_dir / "tokenizer.json").exists():
            log(f"BPE merge phase complete in {(time.time()-start)/60:.1f} min")
            return
        if time.time() - last >= 30:
            log(f"  BPE merges running... {(time.time()-start)/60:.1f} min elapsed (target {vocab_target:,} tokens)")
            last = time.time()


if __name__ == "__main__":
    output_dir = Path("models/sparrow_sovereign_64k")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(PROGRESS_FILE, "w") as f:
        f.write(f"=== Sparrow Phase 2 Training Log ===\nStarted: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    log("=" * 60)
    log("Phase 2: Training Sparrow Sovereign Tokenizer (64k)")
    log("=" * 60)
    log(f"Monitor live: tail -f {PROGRESS_FILE}")

    available_files = [f for f in PHASE2_FILES if Path(f).exists()]
    if not available_files:
        log("ERROR: No corpus files. Run scripts 01 and 02 first.")
        sys.exit(1)

    line_counts = count_lines(available_files)
    phase1_vocab = get_phase1_vocab()

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.normalizer = NFKC()
    tokenizer.pre_tokenizer = Metaspace(replacement="▁", prepend_scheme="first")
    tokenizer.decoder = MetaspaceDecoder(replacement="▁", prepend_scheme="first")

    trainer = BpeTrainer(
        vocab_size=config["training"]["vocab_size"],       # 64,000
        special_tokens=ALL_SPECIAL_TOKENS,
        min_frequency=config["training"]["min_frequency"], # 2
        show_progress=True,
        initial_alphabet=phase1_vocab,
    )

    log(f"Target vocab size: {config['training']['vocab_size']:,}")
    log(f"Phase 1 seed:      {len(phase1_vocab):,} tokens")
    log(f"New slots:         {config['training']['vocab_size'] - len(phase1_vocab):,}")
    log(f"Special tokens:    {len(ALL_SPECIAL_TOKENS)}")

    monitor_thread = threading.Thread(
        target=monitor_merges,
        args=(output_dir, config["training"]["vocab_size"]),
        daemon=True
    )
    monitor_thread.start()

    total_lines = sum(line_counts.get(f, 0) for f in available_files)
    train_start = time.time()
    tokenizer.train_from_iterator(
        corpus_iterator(available_files, line_counts),
        trainer=trainer,
        length=total_lines,
    )
    elapsed = time.time() - train_start

    tokenizer.save(str(output_dir / "tokenizer.json"))
    vocab_size = tokenizer.get_vocab_size()
    log(f"Training complete in {elapsed/60:.1f} min. Vocab size: {vocab_size:,}")

    log("Sanity check:")
    for cat, text in [
        ("Hindi",    "रोगी को बुखार और खांसी है"),
        ("Hinglish", "Apko liver cirrhosis ke symptoms hain"),
        ("Drug",     "Tab Metformin 500mg BD after food"),
        ("Lab",      "HbA1c 8.2% FBS 186 mg/dL"),
        ("Tamil",    "நோயாளிக்கு காய்ச்சல் உள்ளது"),
    ]:
        tokens = tokenizer.encode(text).tokens
        log(f"  [{cat}] {len(tokens):2d} tokens: {tokens}")

    log(f"Phase 2 DONE. Saved: {output_dir}/tokenizer.json")
    log("Next step: python scripts/06_validate_coverage.py")
