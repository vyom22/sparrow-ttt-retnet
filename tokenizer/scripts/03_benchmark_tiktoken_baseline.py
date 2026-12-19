"""
Step 3: Measure baseline fertility ratio using tiktoken (cl100k_base).
This is your "before" measurement. Record these numbers.

Fertility Ratio = (number of tokens) / (number of whitespace-split words)
Lower is better. English averages ~1.1-1.3. tiktoken on Hindi averages 4-6.
Target for Sparrow: < 1.8 on medical-Indic text.
"""
import json
import statistics
from pathlib import Path
import tiktoken

BENCHMARK_SENTENCES = [
    # Category 1: Pure Hindi Clinical
    {"id": "hi_001", "lang": "pure_hindi", "text": "रोगी को बुखार और खांसी है", "word_count": 6},
    {"id": "hi_002", "lang": "pure_hindi", "text": "आपको मधुमेह की जांच करवानी चाहिए", "word_count": 6},
    {"id": "hi_003", "lang": "pure_hindi", "text": "यकृत में सूजन और दर्द की शिकायत है", "word_count": 7},
    {"id": "hi_004", "lang": "pure_hindi", "text": "रोगी को तीन दिन से बुखार है उच्च तापमान के साथ", "word_count": 10},
    {"id": "hi_005", "lang": "pure_hindi", "text": "हृदय की धड़कन अनियमित है और सांस लेने में तकलीफ है", "word_count": 10},

    # Category 2: Hinglish Code-Switched
    {"id": "hg_001", "lang": "hinglish", "text": "Apko liver cirrhosis ke symptoms hain", "word_count": 6},
    {"id": "hg_002", "lang": "hinglish", "text": "Aapka sugar level bahut high hai control nahi ho raha", "word_count": 10},
    {"id": "hg_003", "lang": "hinglish", "text": "Is patient ko diabetes aur hypertension dono hain", "word_count": 8},
    {"id": "hg_004", "lang": "hinglish", "text": "Chest pain ho raha hai aur breathing mein problem hai", "word_count": 10},
    {"id": "hg_005", "lang": "hinglish", "text": "Raat ko khaana khane ke baad pet mein dard hota hai", "word_count": 12},

    # Category 3: Drug Names (English medical)
    {"id": "dr_001", "lang": "drug_names", "text": "Tab Metformin 500mg BD after food", "word_count": 6},
    {"id": "dr_002", "lang": "drug_names", "text": "Inj Insulin Glargine 10 units at bedtime subcutaneous", "word_count": 8},
    {"id": "dr_003", "lang": "drug_names", "text": "Tab Atorvastatin 40mg HS Tab Amlodipine 5mg OD Tab Metoprolol 25mg BD", "word_count": 12},
    {"id": "dr_004", "lang": "drug_names", "text": "Syrup Amoxicillin 250mg per 5mL one teaspoon TDS for seven days", "word_count": 11},
    {"id": "dr_005", "lang": "drug_names", "text": "Inj Ceftriaxone 1g IV BD for five days", "word_count": 8},

    # Category 4: Lab Values (numeric handling)
    {"id": "lab_001", "lang": "lab_values", "text": "HbA1c 8.2% FBS 186 mg/dL PPBS 242 mg/dL", "word_count": 7},
    {"id": "lab_002", "lang": "lab_values", "text": "BP 160/100 mmHg HR 92 bpm SpO2 96% RR 18/min", "word_count": 8},
    {"id": "lab_003", "lang": "lab_values", "text": "Hb 9.2 g/dL WBC 11400/mm3 Platelets 182000/mm3", "word_count": 6},
    {"id": "lab_004", "lang": "lab_values", "text": "S.Creatinine 1.4 mg/dL eGFR 58 mL/min/1.73m2 Urea 42 mg/dL", "word_count": 7},
    {"id": "lab_005", "lang": "lab_values", "text": "TSH 8.4 mIU/L T3 89 ng/dL T4 6.2 mcg/dL", "word_count": 7},

    # Category 5: Tamil Clinical
    {"id": "ta_001", "lang": "tamil", "text": "நோயாளிக்கு காய்ச்சல் உள்ளது", "word_count": 2},
    {"id": "ta_002", "lang": "tamil", "text": "நீரிழிவு நோய் உள்ள நோயாளிக்கு இன்சுலின் தேவை", "word_count": 5},
    {"id": "ta_003", "lang": "tamil", "text": "இரத்த அழுத்தம் அதிகமாக உள்ளது மருந்து கொடுக்கவும்", "word_count": 5},

    # Category 6: Bengali Clinical
    {"id": "bn_001", "lang": "bengali", "text": "রোগীর জ্বর আছে তিন দিন ধরে", "word_count": 6},
    {"id": "bn_002", "lang": "bengali", "text": "ডায়াবেটিস রোগীর ইনসুলিন লাগবে", "word_count": 3},

    # Category 7: Full SOAP note snippets
    {"id": "soap_001", "lang": "soap_note", "text": "S: Patient complains of chest pain and dyspnea for 2 days. O: BP 160/100 HR 96 bpm SpO2 94%. A: Unstable angina. P: Admit CCU Tab Aspirin 150mg stat Inj Heparin 5000 units IV.", "word_count": 35},
    {"id": "soap_002", "lang": "soap_note", "text": "Rogi ko 3 din se chest pain hai aur sans lene mein takleef hai. BP: 150/95 mmHg. ECG: ST depression. Diagnosis: NSTEMI. Admit karo.", "word_count": 25},
]

Path("data/benchmarks").mkdir(parents=True, exist_ok=True)
with open("data/benchmarks/benchmark_sentences.json", "w", encoding="utf-8") as f:
    json.dump(BENCHMARK_SENTENCES, f, ensure_ascii=False, indent=2)


def compute_fertility(tokenizer_encode_fn, sentences: list) -> dict:
    """Compute per-category and overall fertility ratios."""
    results = {}
    categories = {}

    for item in sentences:
        tokens = tokenizer_encode_fn(item["text"])
        token_count = len(tokens)
        fertility = token_count / item["word_count"]

        cat = item["lang"]
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(fertility)

        results[item["id"]] = {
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

    overall = [r["fertility"] for r in results.values()]
    summary["OVERALL"] = {
        "mean_fertility": round(statistics.mean(overall), 3),
        "max_fertility": round(max(overall), 3),
        "min_fertility": round(min(overall), 3),
    }

    return {"per_sentence": results, "summary": summary}


if __name__ == "__main__":
    enc = tiktoken.get_encoding("cl100k_base")

    print("=" * 60)
    print("BASELINE: tiktoken cl100k_base Fertility Analysis")
    print("=" * 60)

    results = compute_fertility(lambda text: enc.encode(text), BENCHMARK_SENTENCES)

    with open("data/benchmarks/tiktoken_baseline.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\nFertility by Category:")
    print(f"  {'Category':30s} {'Mean':>8} {'Max':>8} {'Min':>8}")
    print(f"  {'-'*54}")
    for cat, stats in results["summary"].items():
        target_met = "✅" if stats["mean_fertility"] < 1.8 else "❌"
        print(f"  {cat:30s} {stats['mean_fertility']:>8.3f} {stats['max_fertility']:>8.3f} {stats['min_fertility']:>8.3f} {target_met}")

    print(f"\n📌 Record these numbers. Sparrow target: OVERALL mean < 2.0")
    print(f"   Saved to: data/benchmarks/tiktoken_baseline.json")
    print(f"\nNext step: python scripts/04_train_phase1_base.py")
