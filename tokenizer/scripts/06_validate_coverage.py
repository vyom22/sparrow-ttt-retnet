"""
Step 6: Validate that critical medical terms are represented as whole tokens.

A drug name that is fragmented (e.g., "Metformin" → ["Met", "form", "in"])
provides poor gradient signal for TTT and breaks the fertility ratio target.
This script identifies fragmented terms for force-injection in Step 7.
"""
import json
from pathlib import Path
from tokenizers import Tokenizer

CRITICAL_MEDICAL_TERMS = {
    "tier1_drugs_oral": [
        "Paracetamol", "Metformin", "Atorvastatin", "Amlodipine",
        "Metoprolol", "Losartan", "Glibenclamide", "Levothyroxine",
        "Pantoprazole", "Ondansetron", "Diclofenac", "Tramadol",
        "Ciprofloxacin", "Azithromycin", "Amoxicillin", "Cotrimoxazole",
        "Doxycycline", "Carbamazepine", "Valproate", "Haloperidol",
        "Escitalopram", "Olanzapine", "Pregabalin", "Gabapentin",
        "Etoricoxib", "Sitagliptin", "Empagliflozin", "Rosuvastatin",
    ],
    "tier1_drugs_injectable": [
        "Ceftriaxone", "Furosemide", "Dexamethasone", "Insulin",
        "Heparin", "Morphine", "Atropine", "Adrenaline",
        "Enoxaparin", "Methylprednisolone", "Ondansetron",
    ],
    "lab_tests_and_markers": [
        "HbA1c", "eGFR", "SpO2", "mmHg", "mg/dL", "mIU/L",
        "Creatinine", "Bilirubin", "Hemoglobin", "Troponin",
        "Cholesterol", "Triglycerides", "Platelets",
    ],
    "clinical_abbreviations": [
        "OD", "BD", "TDS", "QID", "HS", "PRN", "SOS", "STAT",
        "IV", "IM", "SC", "PO", "INR", "CBC", "LFT", "RFT",
        "ECG", "USG", "ECHO", "MRI", "ICU", "CCU", "OPD", "IPD",
        "SOAP", "NSTEMI", "STEMI", "COPD", "GERD", "UTI", "RTI",
        "ACS", "DKA", "HTN", "DM", "CKD", "CLD",
    ],
    "indic_medical_terms": [
        "Ayushman", "Bharat", "ABHA", "PMJAY",
        "बुखार", "खांसी", "दर्द", "पेट", "सिरदर्द",
        "மருந்து", "நோய்", "காய்ச்சல்",
        "ওষুধ", "রোগ", "জ্বর",
    ],
    "hinglish_clinical": [
        "tablet", "capsule", "syrup", "injection", "dosage",
    ],
    "healthcare_system": [
        "Janaushadhi", "Ayushman", "ASHA", "Anganwadi",
        "PHC", "CHC", "AIIMS", "CGHS", "PMJAY", "ABHA",
    ],
}


def check_coverage(tokenizer: Tokenizer) -> dict:
    results = {
        "whole_token": [],
        "fragmented": [],
        "fragmented_by_tier": {}
    }

    for tier, terms in CRITICAL_MEDICAL_TERMS.items():
        tier_fragmented = []

        for term in terms:
            encoded = tokenizer.encode(term)
            token_count = len(encoded.ids)

            if token_count == 1:
                results["whole_token"].append(term)
            else:
                results["fragmented"].append({
                    "term": term,
                    "tier": tier,
                    "fragments": encoded.tokens,
                    "fragment_count": token_count
                })
                tier_fragmented.append(term)

        results["fragmented_by_tier"][tier] = tier_fragmented

    total = sum(len(terms) for terms in CRITICAL_MEDICAL_TERMS.values())
    whole = len(results["whole_token"])
    fragmented = len(results["fragmented"])

    results["stats"] = {
        "total_checked": total,
        "whole_token_count": whole,
        "fragmented_count": fragmented,
        "coverage_pct": round(100 * whole / total, 1)
    }

    return results


if __name__ == "__main__":
    tokenizer = Tokenizer.from_file("models/sparrow_sovereign_64k/tokenizer.json")

    print("=" * 60)
    print("Vocabulary Coverage Validation")
    print("=" * 60)

    results = check_coverage(tokenizer)
    stats = results["stats"]

    print(f"\nTotal terms checked: {stats['total_checked']}")
    print(f"Whole tokens:        {stats['whole_token_count']} ({stats['coverage_pct']}%)")
    print(f"Fragmented:          {stats['fragmented_count']}")

    if results["fragmented"]:
        print(f"\nFragmented terms requiring force-injection (Step 7):")
        print(f"  {'Term':25s} {'Tier':30s} {'Fragments'}")
        print(f"  {'-'*75}")
        for item in sorted(results["fragmented"], key=lambda x: x["fragment_count"], reverse=True):
            print(f"  {item['term']:25s} {item['tier']:30s} {item['fragments']}")

    with open("data/benchmarks/coverage_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    target = 85.0
    if stats["coverage_pct"] >= target:
        print(f"\n✅ Coverage target met ({target}%): {stats['coverage_pct']}%")
    else:
        print(f"\n⚠️  Coverage below target ({target}%): {stats['coverage_pct']}%")
        print(f"   Run scripts/07_force_inject_terms.py to fix this.")

    print(f"\nNext step: python scripts/07_force_inject_terms.py")
