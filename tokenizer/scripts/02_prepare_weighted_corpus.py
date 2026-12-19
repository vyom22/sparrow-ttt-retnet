"""
Step 2: Build weighted corpus file lists for BPE training.

KEY INSIGHT: The HuggingFace BPE trainer's `files` parameter accepts the same
file path multiple times. Repeating a file N times in the list is equivalent
to N× oversampling — no disk space wasted on physical copies.

For large files (Sangraha >1GB): reference original, no copying.
For small files (medical <100MB): create physical oversampled copies only if needed.
"""
import json
from pathlib import Path

RAW_DIR = Path("data/raw")
WEIGHTED_DIR = Path("data/weighted")
WEIGHTED_DIR.mkdir(parents=True, exist_ok=True)

with open("config/tokenizer_config.json") as f:
    config = json.load(f)

WEIGHTS = config["corpus_weights"]

# Files above this size will NOT be physically copied — referenced directly N times
LARGE_FILE_THRESHOLD_MB = 50


def get_weighted_file_list(source_name: str, weight: float) -> list:
    """
    Returns a list of file paths that simulate `weight`× oversampling.

    Strategy:
      - For large files: repeat the original path floor(weight) times (no copy).
      - For small files: create a single physical oversampled copy.
      - Fractional weight (e.g., 2.5): use 2 full + fractional physical subset.

    Returns: list of paths (may contain duplicates for large files).
    """
    source_path = RAW_DIR / f"{source_name}.txt"
    if not source_path.exists():
        print(f"  ⚠️  Skipping {source_name}: not found at {source_path}")
        return []

    size_mb = source_path.stat().st_size / (1024 * 1024)
    full_copies = int(weight)
    fraction = weight - full_copies

    if size_mb > LARGE_FILE_THRESHOLD_MB:
        # Large file: repeat path in list (BPE trainer handles duplicates)
        paths = [str(source_path)] * full_copies

        if fraction > 0:
            # Create a small fractional subset file
            subset_path = WEIGHTED_DIR / f"{source_name}_frac.txt"
            if not subset_path.exists():
                with open(source_path, "r", encoding="utf-8") as f:
                    lines = []
                    target = int(sum(1 for _ in open(source_path, encoding="utf-8")) * fraction)
                    with open(source_path, "r", encoding="utf-8") as fin:
                        for i, line in enumerate(fin):
                            if i >= target:
                                break
                            lines.append(line)
                with open(subset_path, "w", encoding="utf-8") as f:
                    f.writelines(lines)
            paths.append(str(subset_path))

        total_effective = full_copies + fraction
        print(f"  ✅ {source_name:35s} → {full_copies}× ref + frac  {size_mb:8.1f} MB  (effective {total_effective:.1f}×)")
        return paths

    else:
        # Small file: create physical oversampled copy
        out_path = WEIGHTED_DIR / f"{source_name}_weighted.txt"

        with open(source_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        if not lines:
            print(f"  ⚠️  Skipping {source_name}: file is empty")
            return []

        fractional_lines = lines[:int(len(lines) * fraction)]

        with open(out_path, "w", encoding="utf-8") as f:
            for _ in range(full_copies):
                f.writelines(lines)
            f.writelines(fractional_lines)

        total_lines = full_copies * len(lines) + len(fractional_lines)
        out_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  ✅ {source_name:35s} → {total_lines:>8,} lines  {out_mb:6.1f} MB  (weight={weight}×)")
        return [str(out_path)]


def build_phase1_corpus() -> list:
    """Phase 1: General Indic corpus. Sangraha languages at 1× (reference, no copy)."""
    print("\n[Phase 1 Corpus] General Indic Foundation")
    phase1_files = []

    for lang in ["hi", "ta", "bn", "te", "mr"]:
        paths = get_weighted_file_list(f"sangraha_{lang}", weight=1.0)
        phase1_files.extend(paths)

    # Hinglish at 1× baseline
    paths = get_weighted_file_list("hinglish_conversations", weight=1.0)
    phase1_files.extend(paths)

    return phase1_files


def build_phase2_corpus() -> list:
    """Phase 2: Medical-weighted expansion. Sangraha at 1×, medical at high weights."""
    print("\n[Phase 2 Corpus] Medical-Weighted Expansion")
    phase2_files = []

    for source_name, weight in WEIGHTS.items():
        paths = get_weighted_file_list(source_name, weight)
        phase2_files.extend(paths)

    return phase2_files


if __name__ == "__main__":
    # Check disk before proceeding
    import shutil
    free_gb = shutil.disk_usage("/").free / (1024 ** 3)
    print(f"Disk space available: {free_gb:.1f} GB")
    if free_gb < 5:
        print("⚠️  Less than 5GB free — proceeding carefully (large files referenced, not copied)")

    p1_files = build_phase1_corpus()
    p2_files = build_phase2_corpus()

    # Deduplicate for display but keep repeats for training
    print(f"\nPhase 1: {len(p1_files)} file references ({len(set(p1_files))} unique files)")
    print(f"Phase 2: {len(p2_files)} file references ({len(set(p2_files))} unique files)")

    with open(WEIGHTED_DIR / "phase1_files.json", "w") as f:
        json.dump(p1_files, f, indent=2)

    with open(WEIGHTED_DIR / "phase2_files.json", "w") as f:
        json.dump(p2_files, f, indent=2)

    print(f"\n✅ Corpus file lists saved.")
    print(f"\nNext step: python scripts/03_benchmark_tiktoken_baseline.py")
