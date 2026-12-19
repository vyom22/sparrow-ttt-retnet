"""
Step 8: Measure Sparrow tokenizer fertility and compare against tiktoken baseline.
Run AFTER training is complete.
"""
import json
import statistics
from pathlib import Path
from tokenizers import Tokenizer

with open("data/benchmarks/benchmark_sentences.json") as f:
    BENCHMARK_SENTENCES = json.load(f)

with open("data/benchmarks/tiktoken_baseline.json") as f:
    tiktoken_baseline = json.load(f)

TARGETS = {
    "pure_hindi": 1.8,
    "hinglish": 2.2,
    "drug_names": 1.3,
    "lab_values": 2.0,
    "tamil": 1.9,
    "bengali": 1.9,
    "soap_note": 2.0,
    "OVERALL": 2.0,
}


def compute_fertility(encode_fn, sentences: list) -> dict:
    categories = {}
    per_sentence = {}

    for item in sentences:
        tokens = encode_fn(item["text"])
        token_count = len(tokens)
        fertility = token_count / item["word_count"]

        cat = item["lang"]
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(fertility)

        per_sentence[item["id"]] = {
            "text": item["text"],
            "word_count": item["word_count"],
            "token_count": token_count,
            "fertility": round(fertility, 3)
        }

    summary = {}
    for cat, values in categories.items():
        summary[cat] = {
            "mean_fertility": round(statistics.mean(values), 3),
            "max_fertility": round(max(values), 3),
            "min_fertility": round(min(values), 3),
        }

    all_fertilities = [r["fertility"] for r in per_sentence.values()]
    summary["OVERALL"] = {
        "mean_fertility": round(statistics.mean(all_fertilities), 3),
        "max_fertility": round(max(all_fertilities), 3),
        "min_fertility": round(min(all_fertilities), 3),
    }

    return {"per_sentence": per_sentence, "summary": summary}


def run_sparrow_benchmark():
    sparrow_path = Path("models/sparrow_sovereign_64k/tokenizer.json")
    tokenizer = Tokenizer.from_file(str(sparrow_path))

    sparrow_results = compute_fertility(
        lambda text: tokenizer.encode(text).ids,
        BENCHMARK_SENTENCES
    )

    with open("data/benchmarks/sparrow_results.json", "w") as f:
        json.dump(sparrow_results, f, ensure_ascii=False, indent=2)

    return sparrow_results


def print_comparison_report(sparrow_results: dict, tiktoken_results: dict) -> bool:
    print("\n" + "=" * 85)
    print("FERTILITY COMPARISON: tiktoken cl100k_base vs Sparrow Sovereign 64k")
    print("=" * 85)
    print(f"\n  {'Category':20s} {'tiktoken':>10} {'Sparrow':>10} {'Improvement':>12} {'Target':>8} {'Pass':>6}")
    print(f"  {'-'*70}")

    all_pass = True
    for cat in TARGETS:
        tiktoken_val = tiktoken_results["summary"].get(cat, {}).get("mean_fertility", 0)
        sparrow_val = sparrow_results["summary"].get(cat, {}).get("mean_fertility", 0)

        if tiktoken_val > 0 and sparrow_val > 0:
            improvement = ((tiktoken_val - sparrow_val) / tiktoken_val) * 100
            target = TARGETS[cat]
            passed = sparrow_val <= target
            status = "✅" if passed else "❌"
            if not passed:
                all_pass = False

            print(f"  {cat:20s} {tiktoken_val:>10.3f} {sparrow_val:>10.3f} {improvement:>11.1f}% {target:>8.1f} {status:>6}")

    print()
    if all_pass:
        print("🎉 ALL TARGETS MET — Tokenizer is ready for Sparrow integration")
    else:
        print("⚠️  Some targets not met. Consider increasing pharmacopoeia weight and retraining.")
        print("   Or run scripts/07_force_inject_terms.py if not already done.")

    return all_pass


def print_per_sentence_detail(sparrow_results: dict):
    """Print detailed per-sentence tokenization for inspection."""
    print("\n" + "=" * 85)
    print("Per-Sentence Detail")
    print("=" * 85)
    for sid, data in sparrow_results["per_sentence"].items():
        print(f"\n  [{sid}] {data['text']}")
        print(f"  Tokens: {data['token_count']}  |  Words: {data['word_count']}  |  Fertility: {data['fertility']:.3f}")


if __name__ == "__main__":
    print("=" * 60)
    print("Benchmarking Sparrow Sovereign Tokenizer")
    print("=" * 60)

    sparrow_results = run_sparrow_benchmark()
    all_pass = print_comparison_report(sparrow_results, tiktoken_baseline)
    print_per_sentence_detail(sparrow_results)

    print(f"\nSaved to: data/benchmarks/sparrow_results.json")
    print(f"\nNext step: python scripts/09_compare_sarvam.py")
