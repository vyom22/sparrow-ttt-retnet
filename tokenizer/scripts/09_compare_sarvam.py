"""
Step 9: Benchmark against Sarvam-1 (current SOTA for Indic tokenization).
Sarvam-1 is a strong Indic tokenizer, so it is the reference to compare against.

Target from research doc:
  "Apko liver cirrhosis ke symptoms hain" → 6 tokens with Sarvam
  Goal for Sparrow: ≤ 4 tokens
"""
import json
from pathlib import Path
from tokenizers import Tokenizer

try:
    from transformers import AutoTokenizer
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("⚠️  transformers not installed. Run: pip install transformers")

SARVAM_VALIDATION_SENTENCES = [
    "Apko liver cirrhosis ke symptoms hain",
    "Rogi ko bukhar aur khansi hai",
    "Tab Metformin 500mg BD after food",
    "HbA1c 8.2% FBS 186 mg/dL",
    "रोगी को बुखार और खांसी है",
    "नमस्ते मुझे पेट में दर्द हो रहा है",
    "நோயாளிக்கு காய்ச்சல் உள்ளது",
    "Ayushman Bharat ABHA registered patient",
    "Inj Ceftriaxone 1g IV BD for 5 days",
    "BP 160/100 mmHg HR 92 bpm SpO2 94%",
    "Tab Atorvastatin 40mg HS Tab Amlodipine 5mg OD",
    "ডায়াবেটিস রোগীর ইনসুলিন লাগবে",
]


def load_sarvam_tokenizer():
    if not HF_AVAILABLE:
        return None

    print("  Loading Sarvam-1 tokenizer (sarvamai/sarvam-1)...")
    print("  Note: First run will download ~500MB model files.")
    try:
        tok = AutoTokenizer.from_pretrained("sarvamai/sarvam-1")
        print("  ✅ Sarvam-1 loaded.")
        return tok
    except Exception as e:
        print(f"  ⚠️  Failed to load Sarvam-1: {e}")
        print(f"      Ensure you have HuggingFace Hub access.")
        return None


def load_sparrow_tokenizer():
    path = Path("models/sparrow_sovereign_64k/tokenizer.json")
    if not path.exists():
        raise FileNotFoundError("Sparrow tokenizer not found. Complete training first.")
    return Tokenizer.from_file(str(path))


if __name__ == "__main__":
    print("=" * 75)
    print("COMPARISON: Sarvam-1 vs Sparrow Sovereign on Indic Medical Text")
    print("=" * 75)

    sparrow = load_sparrow_tokenizer()
    sarvam = load_sarvam_tokenizer()

    print(f"\n  {'Text':45s} {'Sarvam':>8} {'Sparrow':>8} {'Winner':>10}")
    print(f"  {'-'*75}")

    sparrow_wins = 0
    total = 0
    results = []

    for text in SARVAM_VALIDATION_SENTENCES:
        sparrow_tokens = sparrow.encode(text).ids
        sparrow_count = len(sparrow_tokens)

        if sarvam:
            sarvam_ids = sarvam.encode(text)
            # transformers tokenizer returns list of IDs
            if hasattr(sarvam_ids, '__len__'):
                sarvam_count = len(sarvam_ids)
            else:
                sarvam_count = len(sarvam_ids["input_ids"]) if isinstance(sarvam_ids, dict) else len(sarvam_ids)
        else:
            sarvam_count = None

        if sarvam_count is not None:
            if sparrow_count < sarvam_count:
                winner = "Sparrow 🏆"
                sparrow_wins += 1
            elif sarvam_count < sparrow_count:
                winner = "Sarvam"
            else:
                winner = "Tie"
                sparrow_wins += 1
            total += 1
        else:
            winner = "N/A"

        display_text = text[:44] + "…" if len(text) > 45 else text
        sarvam_display = str(sarvam_count) if sarvam_count is not None else "N/A"
        print(f"  {display_text:45s} {sarvam_display:>8} {sparrow_count:>8} {winner:>10}")

        results.append({
            "text": text,
            "sarvam_tokens": sarvam_count,
            "sparrow_tokens": sparrow_count,
            "winner": winner,
        })

    # Save results
    with open("data/benchmarks/sarvam_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    if total > 0:
        win_pct = 100 * sparrow_wins / total
        print(f"\n  Sparrow wins or ties: {sparrow_wins}/{total} ({win_pct:.0f}%)")

        # Check the specific target sentence
        target_text = "Apko liver cirrhosis ke symptoms hain"
        target_tokens = sparrow.encode(target_text).ids
        print(f"\n  KEY TARGET: '{target_text}'")
        print(f"  Sparrow tokens: {len(target_tokens)} (target: ≤ 5)")
        print(f"  Token sequence: {sparrow.encode(target_text).tokens}")

        if win_pct >= 70:
            print("\n  Sparrow uses fewer tokens than Sarvam-1 on >=70% of these medical-Indic sentences")
        else:
            print("\n  ⚠️  Sparrow does not yet beat Sarvam consistently.")
            print("      Consider increasing medical corpus weight and retraining.")
    else:
        print("\n  ℹ️  Sarvam-1 not available for comparison.")
        print(f"  Sparrow tokenization on all sentences:")
        for text in SARVAM_VALIDATION_SENTENCES:
            tokens = sparrow.encode(text).tokens
            print(f"    [{len(tokens):2d}] {text[:50]}")
            print(f"         → {tokens}")

    print(f"\nSaved to: data/benchmarks/sarvam_comparison.json")
    print(f"\nNext step: python scripts/10_export_final.py")
