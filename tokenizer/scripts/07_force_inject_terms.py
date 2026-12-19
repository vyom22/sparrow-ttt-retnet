"""
Step 7: Force-inject critical medical terms that BPE failed to learn as whole tokens.

Uses HuggingFace tokenizers add_tokens mechanism to insert terms directly
into the vocabulary as added tokens.

Force-injected tokens always encode as a single token, bypassing BPE.
Use sparingly for truly critical terms.
"""
import json
from pathlib import Path
from tokenizers import Tokenizer, AddedToken


def load_fragmented_terms() -> list:
    coverage_path = Path("data/benchmarks/coverage_results.json")
    if not coverage_path.exists():
        print("Run scripts/06_validate_coverage.py first.")
        return []

    with open(coverage_path) as f:
        results = json.load(f)

    return [item["term"] for item in results["fragmented"]]


METASPACE = "▁"   # U+2581 — prefix Metaspace adds to word-initial sub-tokens


def force_inject_terms(tokenizer: Tokenizer, terms: list) -> Tokenizer:
    """
    Inject ASCII terms that BPE failed to learn as whole tokens.

    Metaspace strategy:
    ───────────────────
    Metaspace replaces leading spaces with ▁, so in the token stream
    "eGFR" (after a space) appears as "▁eGFR". We inject the token
    WITH the ▁ prefix so the pre-token matches directly and
    MetaspaceDecoder reconstructs the space correctly on decode.

    Non-ASCII terms (Indic script) are skipped: BPE subword splits for
    Devanagari/Tamil decode perfectly and need no injection.
    """
    added_tokens = []

    for term in terms:
        if not term.isascii():
            continue  # let BPE handle Indic — lstrip injection breaks round-trip

        prefixed = METASPACE + term
        encoded = tokenizer.encode(term)
        if len(encoded.ids) > 1:
            added_token = AddedToken(
                prefixed,
                single_word=False,   # ▁ is word-boundary marker, not part of word
                lstrip=False,        # no stripping — ▁ is already in the string
                rstrip=False,
                normalized=False,    # ▁ must survive NFKC normalization unchanged
                special=False,
            )
            added_tokens.append(added_token)

    if added_tokens:
        tokenizer.add_tokens(added_tokens)
        print(f"  Force-injected {len(added_tokens)} terms as single-token vocabulary entries")
    else:
        print(f"  No terms needed force-injection (all already whole tokens)")

    return tokenizer


# Critical terms that must always be whole tokens regardless of BPE training outcome
CRITICAL_FORCE_INJECT = [
    # ── Prescription prefixes (very high frequency in Indian clinical text) ──
    "Tab", "tab", "Tabs", "tabs",
    "Inj", "inj",
    "Cap", "cap", "Caps", "caps",
    "Syr", "syr",
    "Susp", "susp",
    "Oint", "oint",
    "Drp", "drp", "Drps",
    "Pdr", "Sach",
    "Gel",
    "Neb",                              # nebulisation

    # ── Dose frequency abbreviations ──
    "OD", "BD", "TDS", "QID",          # once/twice/thrice/four times daily
    "SOS", "PRN",                       # as needed
    "HS", "AC", "PC",                   # at bedtime / before / after food
    "STAT", "stat",                     # immediately
    "QHS", "QAM",

    # ── Route of administration ──
    "IV", "IM", "SC", "SL", "PR", "PO", "TOP",
    "IVPB", "IVP",

    # ── Measurement units — simple ──
    "mg", "mL", "mcg", "IU", "mEq",
    "gm",                               # grams (Indian prescription style)

    # ── Measurement units — compound (highest fertility offenders) ──
    "mg/dL", "g/dL", "mg/L",
    "mIU/L", "IU/L", "IU/mL", "U/mL",
    "mEq/L", "mmol/L", "nmol/L",
    "mmHg", "cmH2O",
    "bpm", "rpm",
    "mg/kg",

    # ── Common dose tokens (frequent pre-token in prescriptions) ──
    "500mg", "250mg", "100mg", "50mg", "25mg", "10mg", "5mg", "2.5mg",
    "1g", "2g",
    "400mg", "300mg", "200mg", "150mg", "75mg", "40mg", "20mg",
    "0.5mg", "0.25mg", "1mg", "2mg",
    "1mL", "2mL", "5mL", "10mL", "15mL",

    # ── Lab test names / abbreviations ──
    "HbA1c", "eGFR", "SpO2",
    "FBS", "PPBS", "RBS", "FPG",        # glucose
    "LFT", "RFT", "KFT",               # function tests
    "CBC", "HCT", "Hct",
    "ESR", "CRP", "PCT",               # inflammatory markers
    "TSH", "T3", "T4",                 # thyroid
    "PSA", "CEA", "CA125", "AFP",      # tumour markers
    "UPCR", "ACR", "UACR",            # urine protein
    "BUN", "SCr",                      # renal
    "HCV", "HBsAg", "HBeAg",          # hepatitis
    "INR", "PT", "aPTT",              # coagulation
    "ANA", "dsDNA", "ANCA",           # autoimmune
    "ABG", "PaO2", "PaCO2", "SaO2",   # blood gas
    "ECHO", "ECG", "EEG", "EMG",
    "USG", "CECT", "HRCT",

    # ── Vital sign abbreviations ──
    "BP", "HR", "RR", "BMI", "BSA",
    "SBP", "DBP", "MAP",

    # ── Clinical diagnosis abbreviations ──
    "NSTEMI", "STEMI", "ACS", "UAP",
    "DVT", "PE", "ARDS",
    "CKD", "AKI", "ESRD",
    "DKA", "HHS",
    "HTN", "DM", "T2DM", "T1DM",
    "IHD", "CAD", "CCF", "HF",
    "COPD", "LRTI", "URTI", "RTI", "UTI", "PID",
    "GERD", "IBD", "IBS",
    "CVA", "TIA", "SAH",
    "OA", "RA", "SLE",
    "HIV", "AIDS", "TB",
    "PCOS", "GDM",
    "ADHD", "OCD", "PTSD",

    # ── Healthcare settings & Indian health system ──
    "OPD", "IPD", "ICU", "CCU", "NICU", "PICU",
    "OT", "ED", "ER",
    "Ayushman", "PMJAY", "ABHA", "ABDM",
    "Janaushadhi", "Anganwadi", "ASHA",
    "PHC", "CHC", "UPHC",

    # ── Tier 1 drugs ──
    "Metformin", "Atorvastatin", "Amlodipine", "Metoprolol",
    "Glibenclamide", "Levothyroxine", "Pantoprazole", "Ceftriaxone",
    "Ciprofloxacin", "Azithromycin", "Paracetamol", "Amoxicillin",
    "Hydroxychloroquine", "Carbamazepine", "Valproate", "Haloperidol",
    "Losartan", "Ramipril", "Enalapril", "Lisinopril",
    "Ondansetron", "Metoclopramide", "Domperidone",
    "Escitalopram", "Sertraline", "Fluoxetine", "Amitriptyline",
    "Pregabalin", "Gabapentin", "Levetiracetam", "Lamotrigine",
    "Olanzapine", "Risperidone", "Quetiapine",
    "Empagliflozin", "Dapagliflozin", "Sitagliptin", "Liraglutide",
    "Rosuvastatin", "Ezetimibe", "Fenofibrate",
    "Warfarin", "Rivaroxaban", "Apixaban", "Dabigatran",
    "Furosemide", "Spironolactone", "Eplerenone",
    "Dexamethasone", "Prednisolone", "Methylprednisolone",
    "Salbutamol", "Budesonide", "Tiotropium", "Ipratropium",
    "Clopidogrel", "Ticagrelor", "Enoxaparin",
    "Digoxin", "Bisoprolol", "Carvedilol", "Ivabradine",
    "Methotrexate", "Adalimumab", "Rituximab", "Imatinib",
    "Allopurinol", "Colchicine", "Alendronate",
    "Acyclovir", "Oseltamivir", "Tenofovir", "Efavirenz", "Dolutegravir",
    "Tramadol", "Morphine", "Fentanyl",
    "Diclofenac", "Ibuprofen", "Etoricoxib",
    "Insulin", "Glargine", "Detemir", "Aspart", "Lispro",
    "Telmisartan", "Valsartan", "Olmesartan", "Irbesartan",
    "Nifedipine", "Diltiazem", "Verapamil",
    "Atenolol", "Nebivolol", "Propranolol",
    "Aspirin", "Prasugrel",
    "Omeprazole", "Rabeprazole", "Esomeprazole", "Lansoprazole",
    "Ampicillin", "Cloxacillin", "Piperacillin",
    "Cefixime", "Cefpodoxime", "Cefuroxime", "Cephalexin",
    "Gentamicin", "Amikacin", "Tobramycin",
    "Vancomycin", "Teicoplanin", "Linezolid",
    "Meropenem", "Imipenem", "Ertapenem",
    "Fluconazole", "Voriconazole", "Itraconazole",
    "Chloroquine", "Primaquine", "Artemether", "Lumefantrine",
    "Rifampicin", "Isoniazid", "Ethambutol", "Pyrazinamide",
    "Albendazole", "Mebendazole", "Ivermectin",

    # ── Indian generic/brand names ──
    "Glucophage", "Lipitor", "Norvasc", "Augmentin", "Zithromax",
    "Calpol", "Dolo", "Combiflam", "Coartem", "Clexane",
    "Glycomet", "Telma", "Arkamin", "Thyronorm", "Eltroxin",
]


if __name__ == "__main__":
    tokenizer_path = Path("models/sparrow_sovereign_64k/tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    print("=" * 60)
    print("Force-Injecting Critical Medical Terms")
    print("=" * 60)

    fragmented_terms = load_fragmented_terms()
    print(f"\nFragmented terms from coverage check: {len(fragmented_terms)}")

    all_inject = list(set(fragmented_terms + CRITICAL_FORCE_INJECT))
    print(f"Total candidates for force-injection: {len(all_inject)}")

    vocab_size_before = tokenizer.get_vocab_size()
    tokenizer = force_inject_terms(tokenizer, all_inject)
    vocab_size_after = tokenizer.get_vocab_size()

    print(f"\nVocab size before: {vocab_size_before:,}")
    print(f"Vocab size after:  {vocab_size_after:,}")
    print(f"Tokens added:      {vocab_size_after - vocab_size_before:,}")

    print("\n[Verification] Testing key terms:")
    verify_terms = [
        # Prescription prefixes
        ("Tab",        "Tab Metformin 500mg BD after food"),
        ("Inj",        "Inj Ceftriaxone 1g IV BD"),
        # Units
        ("mg/dL",      "FBS 186 mg/dL"),
        ("mmHg",       "BP 160/100 mmHg"),
        ("500mg",      "Tab Metformin 500mg"),
        # Lab
        ("HbA1c",      "HbA1c 8.2%"),
        ("SpO2",       "SpO2 94%"),
        # Drugs
        ("Metformin",  "Metformin"),
        ("Atorvastatin","Atorvastatin"),
        ("Empagliflozin","Empagliflozin"),
    ]
    all_pass = True
    for term, context in verify_terms:
        tokens = tokenizer.encode(term).tokens
        ctx_tokens = tokenizer.encode(context).tokens
        status = "✅" if len(tokens) == 1 else "❌"
        if len(tokens) != 1:
            all_pass = False
        print(f"  {status} '{term}' → {tokens}")
        print(f"       context: '{context}' → {ctx_tokens}")

    tokenizer.save(str(tokenizer_path))
    print(f"\n✅ Tokenizer updated with force-injected terms.")
    print(f"   Final vocab size: {vocab_size_after:,}")
    print(f"   Saved to: {tokenizer_path}")

    if all_pass:
        print(f"\n✅ All verification terms are whole tokens.")
    else:
        print(f"\n⚠️  Some terms still fragmented. Review force-injection logic.")

    print(f"\nNext step: python scripts/08_benchmark_sparrow.py")
