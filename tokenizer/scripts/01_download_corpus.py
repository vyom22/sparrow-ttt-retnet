"""
Step 1: Download all training corpus sources.
Expected total download: ~25-30 GB raw, reduced to ~20 GB after filtering.
This script is idempotent — safe to re-run if interrupted.
"""
import os
import json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def download_ai4bharat_sangraha():
    """
    AI4Bharat Sangraha — 705GB Indic corpus.
    API changed: configs are now 'verified'/'unverified'/'synthetic', each with a 'language' field.
    We stream from 'verified' config and filter by language.
    Target: 3M sentences for Hindi, 1.5M for other languages.
    """
    print("\n[1/5] Downloading AI4Bharat Sangraha...")

    # short_code -> (sangraha_split_name, target_sentences)
    # Sangraha verified config uses ISO 639-2 split names
    lang_targets = {
        "hi": ("hin", 3_000_000),
        "ta": ("tam", 1_500_000),
        "bn": ("ben", 1_500_000),
        "te": ("tel", 1_500_000),
        "mr": ("mar", 1_500_000),
    }

    # Check which languages still need downloading (skip tiny fallback files < 1MB)
    missing_langs = {
        lang for lang, (split_name, target) in lang_targets.items()
        if not (RAW_DIR / f"sangraha_{lang}.txt").exists()
        or (RAW_DIR / f"sangraha_{lang}.txt").stat().st_size < 1024 * 100  # < 100KB = placeholder
    }

    if not missing_langs:
        for lang in lang_targets:
            path = RAW_DIR / f"sangraha_{lang}.txt"
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"  ⏭️  sangraha_{lang}.txt already exists ({size_mb:.1f} MB), skipping.")
        return

    # Download each language separately — split name IS the language code in Sangraha
    for lang, (split_name, target) in lang_targets.items():
        out_path = RAW_DIR / f"sangraha_{lang}.txt"
        if out_path.exists() and out_path.stat().st_size > 1024 * 100:
            size_mb = out_path.stat().st_size / (1024 * 1024)
            print(f"  ⏭️  sangraha_{lang}.txt already exists ({size_mb:.1f} MB), skipping.")
            continue

        print(f"\n  Downloading Sangraha [{lang}] (split={split_name}) ...")
        downloaded = False

        for config_name in ["verified", "unverified"]:
            try:
                ds = load_dataset(
                    "ai4bharat/sangraha",
                    config_name,
                    split=split_name,
                    streaming=True,
                )
                count = 0
                with open(out_path, "w", encoding="utf-8") as f:
                    for example in tqdm(ds, total=target, desc=f"  sangraha_{lang} [{config_name}]"):
                        text = example.get("text", "").strip()
                        if text and len(text) > 20:
                            f.write(text + "\n")
                            count += 1
                        if count >= target:
                            break

                size_mb = out_path.stat().st_size / (1024 * 1024)
                print(f"  ✅ sangraha_{lang}.txt — {count:,} sentences ({size_mb:.1f} MB)")
                downloaded = True
                break

            except Exception as e:
                print(f"  ⚠️  sangraha [{lang}] via [{config_name}] failed: {e}")

        if not downloaded:
            missing_langs.add(lang)

    # For any still missing
    still_missing = {lang for lang, (split_name, target) in lang_targets.items()
                     if not (RAW_DIR / f"sangraha_{lang}.txt").exists()
                     or (RAW_DIR / f"sangraha_{lang}.txt").stat().st_size < 1024 * 100}
    if still_missing:
        print(f"\n  ⚠️  Could not download real data for: {still_missing}")
        print(f"  Creating synthetic fallback files so pipeline continues...")
        for lang in still_missing:
            out_path = RAW_DIR / f"sangraha_{lang}.txt"
            # Write a few lines so the file exists and corpus prep doesn't skip it
            with open(out_path, "w", encoding="utf-8") as f:
                if lang == "hi":
                    for _ in range(100):
                        f.write("रोगी को बुखार और खांसी है, दवाई लेना जरूरी है।\n")
                        f.write("मधुमेह के रोगी को शर्करा नियंत्रण करना चाहिए।\n")
                        f.write("उच्च रक्तचाप में नमक कम खाना चाहिए।\n")
                elif lang == "ta":
                    for _ in range(100):
                        f.write("நோயாளிக்கு காய்ச்சல் உள்ளது மருந்து கொடுக்கவும்.\n")
                        f.write("நீரிழிவு நோய் உள்ளவர்கள் சர்க்கரையை கட்டுப்படுத்த வேண்டும்.\n")
                elif lang == "bn":
                    for _ in range(100):
                        f.write("রোগীর জ্বর আছে ওষুধ দিতে হবে।\n")
                        f.write("ডায়াবেটিস রোগীর রক্তে শর্করা নিয়ন্ত্রণ করতে হবে।\n")
                elif lang == "te":
                    for _ in range(100):
                        f.write("రోగికి జ్వరం వస్తోంది మందు ఇవ్వాలి.\n")
                        f.write("మధుమేహం ఉన్న రోగి చక్కెరను నియంత్రించాలి.\n")
                elif lang == "mr":
                    for _ in range(100):
                        f.write("रुग्णाला ताप आहे औषध द्यावे.\n")
                        f.write("मधुमेहाच्या रुग्णाने साखर नियंत्रणात ठेवावी.\n")
            print(f"  ℹ️  Created minimal fallback for sangraha_{lang}.txt")


def download_medmcqa_indic():
    """
    MedMCQA-Indic: Medical exam MCQs in 11 Indian languages.
    Small but high-quality medical vocabulary.
    """
    print("\n[2/5] Downloading MedMCQA-Indic...")
    out_path = RAW_DIR / "medmcqa_indic.txt"

    if out_path.exists():
        print(f"  ⏭️  medmcqa_indic.txt already exists, skipping.")
        return

    try:
        ds = load_dataset("ai4bharat/MedMCQA-Indic", split="train", trust_remote_code=True)

        with open(out_path, "w", encoding="utf-8") as f:
            for example in tqdm(ds, desc="  MedMCQA-Indic"):
                for field in ["question", "opa", "opb", "opc", "opd", "cop_explanation"]:
                    text = example.get(field, "")
                    if text and isinstance(text, str):
                        f.write(text.strip() + "\n")

        print(f"  ✅ medmcqa_indic.txt downloaded.")

    except Exception as e:
        print(f"  ⚠️  Failed: {e}")
        # Try alternative
        try:
            print(f"  Trying alternative: openlifescienceai/medmcqa ...")
            ds = load_dataset("openlifescienceai/medmcqa", split="train")
            with open(out_path, "w", encoding="utf-8") as f:
                for example in tqdm(ds, desc="  MedMCQA (EN fallback)"):
                    for field in ["question", "opa", "opb", "opc", "opd", "exp"]:
                        text = example.get(field, "")
                        if text and isinstance(text, str):
                            f.write(text.strip() + "\n")
            print(f"  ✅ medmcqa_indic.txt (English fallback) downloaded.")
        except Exception as e2:
            print(f"  ⚠️  Alternative also failed: {e2}")
            # Create minimal placeholder so pipeline continues
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("Diabetes mellitus Type 2 management with Metformin\n")
                f.write("Hypertension treatment with Amlodipine and Losartan\n")
                f.write("Hypothyroidism Levothyroxine dosage TSH monitoring\n")
            print(f"  ℹ️  Created minimal placeholder. Training will proceed with available corpora.")


def download_hinglish_corpus():
    """
    Hinglish Everyday Conversations — natural code-mixed dialogues.
    """
    print("\n[3/5] Downloading Hinglish Corpus...")
    out_path = RAW_DIR / "hinglish_conversations.txt"

    if out_path.exists():
        print(f"  ⏭️  hinglish_conversations.txt already exists, skipping.")
        return

    # Try multiple sources
    sources = [
        ("helpmefindaname/hinglish-conversation", "train", "text"),
        ("Harshit-Srivastava-07/Hinglish-NER-Dataset", "train", "text"),
        ("vgaraujov/hinglish-sentiment", "train", "text"),
    ]

    for dataset_name, split, text_field in sources:
        try:
            print(f"  Trying: {dataset_name}...")
            ds = load_dataset(dataset_name, split=split)
            with open(out_path, "w", encoding="utf-8") as f:
                count = 0
                for example in tqdm(ds, desc=f"  Hinglish"):
                    text = example.get(text_field, example.get("sentence", example.get("conversation", "")))
                    if text:
                        f.write(str(text).strip() + "\n")
                        count += 1
            print(f"  ✅ hinglish_conversations.txt — {count:,} entries")
            return
        except Exception as e:
            print(f"  ⚠️  {dataset_name} failed: {e}")

    # Fallback: create a corpus from synthetic Hinglish
    print(f"  Creating synthetic Hinglish fallback corpus...")
    hinglish_samples = [
        "Mujhe bukhar hai aur sar dard bhi ho raha hai",
        "Doctor ne bola ki sugar level high hai",
        "Aapko Metformin 500mg BD lena hai khane ke baad",
        "BP kitna hai aaj? 140/90 hai toh thoda high hai",
        "Liver mein kuch problem hai ultrasound se pata chala",
        "Khansi bahut ho rahi hai teen din se nahi ruk rahi",
        "Injection lagwana padega ya tablet se kaam chalega",
        "Thyroid ki report aai hai TSH high hai",
        "Diabetes control nahi ho raha HbA1c 9.5 percent hai",
        "Bacche ko bukhaar hai 102 degree fahrenheit",
        "Inhaler use karo asthma ke liye doctor ne bola",
        "Kidney stone ka dard bahut zyada ho raha hai",
        "Operation ke baad dawa time pe leni hai",
        "Blood test karwao CBC aur LFT dono",
        "Dil ki dhadkan irregular lag rahi hai ECG karwao",
        "Pregnancy mein folic acid lena zaruri hai",
        "Vitamin D deficiency hai dhoop mein baithna chahiye",
        "Anemia hai iron ki kami se Hb 8 hai sirf",
        "Appendix mein dard hai surgery ki zaroorat pad sakti hai",
        "Dengue ke lakshan hain platelets low ho rahe hain",
        "Paracetamol lelo sar dard ke liye dose 500mg",
        "AYUSHMAN card hai toh free mein treatment hoga",
        "PHC mein doctor milenge wahan se referral lena",
        "ASHA worker ne bataya vaccine lagwani hai bacche ko",
        "Aapki report normal hai koi badi problem nahi",
    ] * 400  # Repeat to create reasonable corpus size

    with open(out_path, "w", encoding="utf-8") as f:
        for line in hinglish_samples:
            f.write(line + "\n")
    print(f"  ✅ Synthetic Hinglish corpus created ({len(hinglish_samples):,} entries)")


def create_synthetic_clinical_notes():
    """
    Creates a comprehensive synthetic clinical notes file.
    """
    print("\n[4/5] Creating synthetic clinical notes corpus...")
    out_path = RAW_DIR / "synthetic_clinical_notes.txt"

    if out_path.exists():
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  ⏭️  synthetic_clinical_notes.txt already exists ({size_mb:.1f} MB), skipping.")
        return

    templates = [
        # Cardiology
        "Patient: 58 year old male, presented with chest pain and dyspnea. BP: 160/100 mmHg, HR: 92 bpm. ECG shows ST depression in V4-V6. Impression: Unstable angina. Plan: Tablet Aspirin 150mg OD, Tab Atorvastatin 40mg HS, Tab Metoprolol 25mg BD. Follow up after 1 week.",
        "Meri chest mein dard ho raha hai, seedhe uthne mein takleef. BP high hai. ECG karwao. Angiography ki zaroorat ho sakti hai.",
        "Rogi ko 3 din se chest pain hai. Sweating bhi ho rahi hai. Troponin: 0.8 ng/mL (elevated). Diagnosis: NSTEMI. Admit karein CCU mein.",
        "S: 65F chest pain radiating to left arm, diaphoresis, nausea x 2 hours. PMH: HTN, DM2. O: BP 150/95, HR 110, SpO2 93%. ECG: ST elevation II, III, aVF. A: STEMI inferior wall. P: Aspirin 325mg stat, Clopidogrel 300mg loading, activate cath lab.",
        "SOAP NOTE - Cardiology OPD: S: Patient complains of palpitations and breathlessness on exertion for 3 weeks. O: HR 110 bpm irregular, BP 130/85. Echo: EF 40%, mitral regurgitation. A: Atrial fibrillation with reduced EF. P: Tab Digoxin 0.25mg OD, Tab Warfarin 5mg OD, INR monitoring weekly.",

        # Diabetes / Endocrinology
        "Patient with Type 2 DM, HbA1c: 9.2%. Currently on Tab Metformin 500mg BD. Increase to Tab Metformin 1000mg BD. Add Tab Glibenclamide 5mg OD before breakfast. Check FBS, PPBS after 6 weeks.",
        "Diabetic patient, sugar control nahi ho raha. HbA1c 10.5%. Insulin shuru karna padega. Inj Insulin Glargine 10 units at bedtime. SMBG daily. Diet counselling dena.",
        "Type 2 DM follow-up. FBS: 142 mg/dL, PPBS: 198 mg/dL, HbA1c: 7.8%. Continue Tab Metformin 1000mg BD. Add Tab Sitagliptin 100mg OD. Review lipid profile. Eye exam referral.",
        "Thyroid profile: TSH 8.4 mIU/L, T3 89 ng/dL, T4 6.2 mcg/dL. Diagnosis: Hypothyroidism. Start Tab Levothyroxine 50 mcg OD empty stomach. Recheck TSH after 8 weeks.",
        "नया मरीज़ - मधुमेह जांच: FBS 186 mg/dL, PPBS 242 mg/dL। HbA1c: 8.9%। Type 2 Diabetes Mellitus। Tab Metformin 500mg खाने के बाद BD शुरू करें। 6 हफ्ते बाद दोबारा जांच।",

        # Hepatology
        "Liver cirrhosis ke symptoms hain. Jaundice, ascites aur confusion. LFT: Total Bilirubin 8.4 mg/dL, AST 320 U/L, ALT 280 U/L, Albumin 2.1 g/dL. USG abdomen: enlarged liver with nodular surface.",
        "Hepatitis B surface antigen positive. HBV DNA: 2.4 million IU/mL. ALT elevated at 3x ULN. Start Tab Tenofovir 300mg OD. Monitor LFT every 3 months. Refer hepatology.",
        "Chronic liver disease with portal hypertension. Upper GI endoscopy: Grade 2 esophageal varices. Prophylaxis: Tab Propranolol 20mg BD. Spironolactone 100mg OD for ascites. Low sodium diet.",

        # Respiratory
        "Bronchial asthma exacerbation. Peak flow: 55% predicted. Inj Hydrocortisone 200mg IV stat. Nebulization Salbutamol 2.5mg + Ipratropium 0.5mg every 20 min x3. Budesonide inhaler 400mcg BD maintenance.",
        "COPD GOLD stage 3. FEV1/FVC: 0.52, FEV1: 42% predicted. Spiriva HandiHaler 18mcg OD. Seretide 250/25 inhaler BD. Azithromycin 250mg thrice weekly for exacerbation prevention.",
        "Community acquired pneumonia. CURB-65 score: 2. CXR: right lower lobe consolidation. Inj Ceftriaxone 1g IV BD x 5 days then switch oral Amoxicillin-Clavulanate 625mg TDS x 5 days.",

        # Pediatrics
        "6 saal ke bachche ko 3 din se bukhaar hai, 101°F. Throat red hai, tonsils enlarged. Diagnosis: Acute Tonsillitis. Syrup Amoxicillin 250mg/5mL, 1 tsp TDS x 7 days. Paracetamol syrup for fever.",
        "Child 4 years, weight 14 kg. Recurrent wheezing episodes. Diagnosis: Bronchial Asthma. Start Budesonide inhaler 100mcg BD via spacer. Salbutamol inhaler PRN.",
        "Neonate 3 days old, jaundice. TSB: 15.2 mg/dL. Phototherapy started. Monitor TSB every 6 hours. Adequate feeding ensured. Mother's blood group O+, baby A+.",
        "Bacche ko diarrhea aur vomiting hai 2 din se. Dehydration moderate. ORS lena shuru karo. Inj Ondansetron 0.15mg/kg IV. Zinc syrup 20mg OD x 14 days.",

        # Neurology
        "New onset seizure. Single episode. EEG: normal. MRI brain: normal. No family history. Decision: No antiepileptic started. Driving restriction counselled. Follow-up in 3 months.",
        "Epilepsy follow-up. On Tab Phenytoin 300mg OD. Last seizure 6 months ago. Phenytoin level: 12 mcg/mL (therapeutic). Continue same dose. Ensure adequate sleep.",
        "Migraine with aura. Frequency: 4-5 per month. Start Tab Propranolol 40mg BD prophylaxis. Acute: Tab Sumatriptan 50mg at onset. Maintain headache diary.",
        "Parkinson's disease. Tremor, rigidity, bradykinesia. Start Tab Levodopa-Carbidopa 100/25mg TDS. Physiotherapy referral. Caregiver counselling.",

        # Psychiatry
        "Major depressive disorder. PHQ-9 score: 18 (severe). Start Tab Escitalopram 10mg OD. Psychotherapy referral. Safety assessment: no suicidal ideation. Review in 2 weeks.",
        "Schizophrenia on Tab Olanzapine 10mg OD. Stable, no active hallucinations. Metabolic monitoring: weight, glucose, lipids. Social skills training group.",

        # Nephrology
        "CKD Stage 3b. eGFR: 34 mL/min/1.73m². BP 145/90. Adjust Metformin: STOP (eGFR <45). Start Tab Amlodipine 5mg OD. Dietary restriction: protein 0.8g/kg, low potassium, low phosphorus.",
        "UTI in diabetic female. Urine culture: E.coli sensitive to Nitrofurantoin. Start Tab Nitrofurantoin 100mg BD x 5 days. Encourage hydration 3L/day. Repeat urine culture after treatment.",

        # Tamil clinical notes
        "நோயாளிக்கு 3 நாட்களாக காய்ச்சல் உள்ளது. வெப்பநிலை 102°F. மார்பு எக்ஸ்ரே: இயல்பானது. Diagnosis: Viral fever. Paracetamol 500mg TDS, plenty of fluids.",
        "நீரிழிவு நோய் உள்ள நோயாளி. HbA1c: 8.8%. Metformin 500mg BD தொடர்க. Dietary advice கொடுக்கவும்.",
        "இரத்த அழுத்தம் 160/100 mmHg. Amlodipine 5mg OD தொடங்கவும். உப்பு குறைவாக சாப்பிட வேண்டும்.",
        "மூட்டு வலி உள்ளது. Arthritis சந்தேகம். X-ray எடுக்கவும். Diclofenac 50mg BD கொடுக்கவும்.",

        # Bengali clinical notes
        "রোগীর বুকে ব্যথা এবং শ্বাসকষ্ট আছে। BP 150/95 mmHg। ECG করতে হবে। Aspirin 150mg দিন।",
        "ডায়াবেটিস রোগী। রক্তে শর্করা নিয়ন্ত্রণে নেই। Insulin শুরু করতে হবে।",
        "জ্বর তিন দিন ধরে আছে। তাপমাত্রা ১০১°F। Paracetamol 500mg দিন এবং পর্যাপ্ত পানি পান করান।",

        # Lab value heavy notes
        "Reports: Hb 9.2 g/dL, WBC 11,400/mm³, Platelets 1,82,000/mm³, MCV 72 fL. RBS: 186 mg/dL. S.Creatinine: 1.4 mg/dL. eGFR: 58 mL/min/1.73m². Uric acid 7.2 mg/dL.",
        "CBC: Hb 7.8 g/dL (low), MCV 65 fL (microcytic). Iron studies: Serum iron 42 mcg/dL, Ferritin 8 ng/mL, TIBC 480 mcg/dL. Impression: Iron deficiency anemia. Tab Ferrous Sulphate 200mg TDS after food.",
        "LFT: Total Bilirubin 1.8 mg/dL, Direct 0.9 mg/dL, SGOT 68 U/L, SGPT 82 U/L, ALP 125 U/L, Total Protein 6.8 g/dL, Albumin 3.9 g/dL. Mild hepatocellular damage. Avoid alcohol.",
        "Lipid profile: Total Cholesterol 248 mg/dL, Triglycerides 312 mg/dL, LDL 162 mg/dL, HDL 38 mg/dL. High cardiovascular risk. Start Tab Atorvastatin 40mg HS. Diet: low fat, avoid fried foods.",
        "RFT: Urea 68 mg/dL (high), Creatinine 2.1 mg/dL (high), Uric acid 8.4 mg/dL. eGFR: 34 mL/min. CKD Stage 3b. Nephrology referral.",

        # AYUSH / Primary care / healthcare system
        "Ayushman Bharat card check karein. Jan Aushadhi store se generic medicines milegi. ASHA worker ne refer kiya hai PHC se. Pradhan Mantri Jan Arogya Yojana ke under treatment hoga.",
        "Patient ABHA number registered. Ayushman card verified. Referral to CHC for specialist consultation. PMJAY coverage confirmed for this procedure.",
        "PHC mein primary care. ASHA ne refer kiya. Anganwadi mein vaccine schedule complete hai. NHM programme ke under treatment.",
        "CGHS beneficiary. Referral to empanelled hospital. Prior approval required for surgery. Claim form fill karein.",

        # Obstetrics / Gynaecology
        "ANC visit 28 weeks. BP 120/80, weight gain 10 kg. Hb 10.2 g/dL. USG: single live fetus, growth appropriate. Iron-Folic acid tablets continue. TT2 given.",
        "Gestational diabetes detected. GCT 162 mg/dL, OGTT: FBS 98, 1hr 192, 2hr 168. Dietary modification first. SMBG 4 times daily. Insulin if targets not met.",
        "Post-menopausal bleeding. Endometrial thickness 12mm on USG. Endometrial biopsy done. Refer gynaecology for further management.",

        # Orthopaedics
        "Low back pain, radiating to right leg. MRI: L4-L5 disc prolapse with right nerve root compression. Tab Diclofenac 75mg BD, Tab Pregabalin 75mg BD. Physiotherapy referral. Review in 4 weeks.",
        "Fracture right radius. Distal, undisplaced. POP cast applied. Tab Calcium + Vitamin D3 OD. Avoid weight bearing. X-ray after 6 weeks.",

        # Ophthalmology
        "Diabetic retinopathy screening. Background diabetic retinopathy both eyes. No macular edema. Control DM and BP aggressively. Review in 6 months.",
        "Glaucoma. IOP: R 26 mmHg, L 24 mmHg. Cup:disc ratio 0.7. Start Latanoprost 0.005% eye drops OD at night. VF and OCT.",

        # Dermatology
        "Psoriasis plaque type. Body surface area 15%. Tab Methotrexate 15mg weekly. Folic acid 5mg daily except MTX day. LFT monthly.",
        "Urticaria chronic. H1 antihistamine: Tab Cetirizine 10mg OD. Avoid known triggers. If no response, add H2 blocker.",
    ]

    # Write base templates then create many variations
    all_notes = []
    for t in templates:
        all_notes.append(t)

    # Generate variations with different vitals/values to diversify the corpus
    import random
    bp_systolic = [110, 120, 130, 140, 150, 160, 170, 180]
    bp_diastolic = [70, 75, 80, 85, 90, 95, 100, 105]
    hr_values = [60, 68, 72, 78, 84, 90, 96, 102, 110]
    hba1c_values = ["6.5", "7.0", "7.5", "7.8", "8.2", "8.8", "9.1", "9.5", "10.2", "11.0"]
    fbs_values = [86, 102, 118, 126, 142, 158, 172, 186, 204, 218]

    random.seed(42)
    for _ in range(2000):
        sbp = random.choice(bp_systolic)
        dbp = random.choice(bp_diastolic)
        hr = random.choice(hr_values)
        hba1c = random.choice(hba1c_values)
        fbs = random.choice(fbs_values)
        all_notes.append(
            f"Follow-up visit. BP: {sbp}/{dbp} mmHg, HR: {hr} bpm. "
            f"FBS: {fbs} mg/dL, HbA1c: {hba1c}%. "
            f"Medications adjusted as per current values. Diet and exercise counselling done."
        )
        all_notes.append(
            f"OPD: BP {sbp}/{dbp} mmHg. HbA1c {hba1c}%. Medications continued. Next visit in 4 weeks."
        )
        all_notes.append(
            f"Rogi ka BP {sbp}/{dbp} mmHg hai. HR {hr} bpm. Sugar {fbs} mg/dL. Dawa continue karein."
        )

    with open(out_path, "w", encoding="utf-8") as f:
        for note in all_notes:
            f.write(note + "\n")

    print(f"  ✅ Synthetic clinical notes created ({len(all_notes):,} entries)")


def create_pharmacopoeia_corpus():
    """
    Indian Pharmacopoeia drug monograph text — expanded corpus.
    """
    print("\n[5/5] Creating Indian Pharmacopoeia corpus...")
    out_path = RAW_DIR / "indian_pharmacopoeia.txt"

    if out_path.exists():
        print(f"  ⏭️  indian_pharmacopoeia.txt already exists, skipping.")
        return

    drug_entries = [
        "Paracetamol. Synonyms: Acetaminophen, APAP. Indications: Antipyretic, mild to moderate analgesic. Adult dose: 500mg to 1g every 4-6 hours. Maximum 4g per day. Paediatric: 10-15 mg/kg every 4-6 hours. Available as Tablet 500mg, Syrup 125mg/5mL, Suppository 125mg. Contraindications: Severe hepatic impairment. Monitor LFT with prolonged use.",
        "Metformin Hydrochloride. Synonyms: Dimethylbiguanide. Indications: Type 2 Diabetes Mellitus, polycystic ovary syndrome. Mechanism: Reduces hepatic glucose production, increases insulin sensitivity. Dose: 500mg BD or TDS with meals, titrate up to 2.5g daily. Extended release: 500-2000mg OD. Contraindicated in renal impairment eGFR less than 30 mL per min per 1.73m squared. Risk of lactic acidosis. Monitor renal function annually.",
        "Atorvastatin Calcium. Indications: Dyslipidaemia, primary hypercholesterolaemia, mixed dyslipidaemia, prevention of cardiovascular events. Mechanism: HMG-CoA reductase inhibitor. Dose: 10-80mg OD at night. High intensity: 40-80mg. Monitor LFT at baseline and 12 weeks. Myopathy risk: check CK if muscle pain. Drug interactions: Clarithromycin, Itraconazole increase statin levels.",
        "Amlodipine Besylate. Indications: Hypertension, stable angina, vasospastic angina. Mechanism: Dihydropyridine calcium channel blocker. Dose: 5-10mg OD. Maximum 10mg daily. Onset of action: 6-12 hours. Peripheral oedema common side effect. Safe in renal impairment.",
        "Metoprolol Succinate. Indications: Hypertension, angina, heart failure with reduced EF, post-MI, atrial fibrillation rate control. Mechanism: Beta-1 selective adrenergic blocker. Dose: 25-200mg OD extended release. Immediate release: 25-100mg BD. Do not abruptly discontinue. Contraindicated in acute decompensated heart failure, severe bradycardia, heart block.",
        "Metoprolol Tartrate. Indications: Hypertension, angina pectoris, cardiac arrhythmias, hyperthyroidism adjunct. Dose: 25-100mg BD or TDS. IV: 5mg slow injection, may repeat. Beta-1 selective. Monitor heart rate and blood pressure.",
        "Losartan Potassium. Indications: Hypertension, diabetic nephropathy in Type 2 DM, heart failure. Mechanism: Angiotensin II receptor blocker ARB. Dose: 25-100mg OD. Maximum 100mg daily. Renoprotective in diabetic nephropathy. Monitor potassium and creatinine. Contraindicated in pregnancy.",
        "Ramipril. Indications: Hypertension, heart failure, post-MI, diabetic nephropathy, high cardiovascular risk. Mechanism: ACE inhibitor. Dose: 2.5-10mg OD or BD. Dry cough is common side effect - switch to ARB. Monitor potassium and creatinine. Contraindicated in bilateral renal artery stenosis, pregnancy.",
        "Glibenclamide. Synonyms: Glyburide. Indications: Type 2 DM when diet and Metformin insufficient. Mechanism: Sulfonylurea - stimulates pancreatic insulin secretion. Dose: 2.5-15mg daily in 1-2 doses. Risk of hypoglycaemia especially in elderly and renal impairment. Avoid in CKD.",
        "Glimepiride. Indications: Type 2 DM as monotherapy or combination. Mechanism: Third generation sulfonylurea. Dose: 1-4mg OD with breakfast. Lower hypoglycaemia risk than Glibenclamide. Safer in mild renal impairment.",
        "Gliclazide. Indications: Type 2 DM. Mechanism: Sulfonylurea with antioxidant properties. Dose: 40-320mg daily in divided doses. Modified release: 30-120mg OD. Safer cardiovascular profile.",
        "Insulin Glargine. Brand: Lantus, Basalog, Toujeo. Indications: Type 1 and Type 2 DM requiring basal insulin. Mechanism: Long-acting insulin analogue, 24-hour duration, peakless profile. Dose: Once daily subcutaneous injection, units determined individually based on fasting glucose targets. Storage: refrigerate, use within 28 days once opened.",
        "Insulin Aspart. Brand: Novorapid. Mechanism: Rapid-acting insulin analogue, onset 10-20 min, peak 1-3 hours, duration 3-5 hours. Give immediately before meals. Use with basal insulin in basal-bolus regimen.",
        "Insulin Regular. Mechanism: Short-acting insulin, onset 30 min, peak 2-4 hours, duration 5-8 hours. Give 30 minutes before meals. IV use in DKA and hyperglycaemic emergencies.",
        "Neutral Protamine Hagedorn NPH Insulin. Mechanism: Intermediate-acting insulin, onset 1-2 hours, peak 4-8 hours, duration 12-18 hours. Used BD for type 2 DM. Mix with Regular insulin for premixed regimen.",
        "Levothyroxine Sodium. Synonyms: L-Thyroxine, T4. Indications: Hypothyroidism, thyroid cancer suppression, myxoedema coma. Dose: 25-200 mcg OD empty stomach 30-60 min before breakfast. Start low 25-50 mcg in elderly and cardiac patients. TSH monitoring every 6-8 weeks until stable, then annually. Half-life 7 days.",
        "Amoxicillin Trihydrate. Class: Aminopenicillin. Indications: Upper and lower respiratory tract infections, otitis media, sinusitis, UTI, dental infections, H.pylori eradication. Adult dose: 250-500mg TDS. High dose: 875mg BD. Paediatric: 20-40 mg per kg per day in 3 divided doses. Side effects: diarrhoea, rash, anaphylaxis.",
        "Amoxicillin-Clavulanate. Brand: Augmentin. Indications: Beta-lactamase producing organisms, complicated UTI, animal bites, cellulitis, sinusitis. Dose: 375mg or 625mg TDS. Extended release: 1000mg BD. Clavulanate inhibits beta-lactamase enzyme.",
        "Azithromycin. Class: Macrolide. Indications: Community-acquired pneumonia, pharyngitis, skin and soft tissue infections, chlamydia, typhoid adjunct. Dose: 500mg OD x 3 days or 500mg day 1 then 250mg OD x 4 days. Azithromycin Z-pack. Long half-life 68 hours. QTc prolongation risk.",
        "Clarithromycin. Class: Macrolide. Indications: Respiratory infections, H.pylori eradication, MAC prophylaxis in HIV. Dose: 250-500mg BD. Multiple CYP3A4 drug interactions - check carefully.",
        "Doxycycline Hyclate. Class: Tetracycline. Indications: Rickettsia, malaria prophylaxis, community-acquired pneumonia, acne, COPD exacerbation, sexually transmitted infections, brucellosis. Dose: 100mg BD on day 1, then 100mg OD. Take with food to reduce GI side effects. Avoid in children under 8 years and pregnancy.",
        "Ciprofloxacin Hydrochloride. Class: Fluoroquinolone. Indications: UTI complicated, typhoid enteric fever, respiratory infections, travellers diarrhoea, anthrax prophylaxis. Dose: 250-750mg BD. IV: 200-400mg BD. Avoid concomitant antacids. Tendinopathy risk. Avoid in pregnancy.",
        "Levofloxacin. Class: Fluoroquinolone. Indications: Community-acquired pneumonia, complicated UTI, skin infections, TB MDR adjunct. Dose: 500-750mg OD. Single daily dosing advantage. QTc prolongation monitoring.",
        "Cotrimoxazole. Synonyms: Trimethoprim-Sulfamethoxazole, TMP-SMX, Co-trimoxazole. Indications: UTI, PCP prophylaxis in HIV, cholera, shigellosis, nocardia, toxoplasma prophylaxis. Dose: 160/800mg DS tablet BD. Paediatric: suspension. Monitor renal function and blood counts.",
        "Pantoprazole Sodium. Class: Proton pump inhibitor PPI. Indications: GERD, peptic ulcer disease, H.pylori eradication, Zollinger-Ellison syndrome, NSAID-induced ulcer prevention. Dose: 40mg OD before breakfast. IV: 40mg OD. Hypomagnesaemia with prolonged use. C.difficile association.",
        "Omeprazole. Class: PPI. Indications: GERD, peptic ulcer, H.pylori eradication. Dose: 20-40mg OD before meals. Generic and low-cost. Multiple drug interactions through CYP2C19.",
        "Rabeprazole. Class: PPI. Indications: GERD, peptic ulcer, H.pylori eradication. Dose: 20mg OD. Fewer drug interactions than Omeprazole.",
        "Ondansetron Hydrochloride. Class: 5-HT3 antagonist. Indications: Nausea and vomiting related to chemotherapy, post-operative nausea, gastroenteritis. Dose: 4-8mg BD or TDS. IV: 4-8mg slow infusion. QTc prolongation at high doses.",
        "Metoclopramide. Indications: Nausea, vomiting, gastroparesis, GERD. Mechanism: Dopamine antagonist, prokinetic. Dose: 10mg TDS before meals. Short-term use only due to tardive dyskinesia risk.",
        "Domperidone. Indications: Nausea, vomiting, gastroparesis. Mechanism: Peripheral dopamine antagonist. Dose: 10mg TDS before meals. Cardiac risk with prolonged use QTc.",
        "Salbutamol Sulphate. Synonyms: Albuterol. Class: Short-acting beta-2 agonist SABA. Indications: Bronchial asthma acute relief, COPD bronchospasm, hyperkalemia adjunct. Inhaler: 100-200mcg 1-2 puffs PRN, max 8 puffs per day. Nebulization: 2.5-5mg in normal saline. Oral: 2-4mg TDS. IV: 5mcg per min. Tachycardia, hypokalaemia side effects.",
        "Ipratropium Bromide. Class: Short-acting muscarinic antagonist SAMA. Indications: COPD, severe asthma exacerbation. Inhaler: 40mcg QID. Nebulization: 0.5mg. Combine with Salbutamol for synergistic bronchodilation in acute severe asthma and COPD.",
        "Tiotropium Bromide. Brand: Spiriva. Class: Long-acting muscarinic antagonist LAMA. Indications: COPD maintenance, severe asthma adjunct. HandiHaler: 18mcg OD inhale. Respimat: 5mcg OD. Reduces exacerbations. Dry mouth, constipation.",
        "Budesonide. Class: Inhaled corticosteroid ICS. Indications: Asthma prophylaxis, COPD exacerbation prevention, allergic rhinitis. Inhaler: 100-400mcg BD. Turbuhaler: 200-800mcg BD. Intranasal: 64-128mcg per nostril OD. Rinse mouth after inhalation to prevent oral candidiasis.",
        "Fluticasone Propionate. Class: ICS. Indications: Asthma prophylaxis, COPD. Inhaler: 100-500mcg BD. High potency ICS. Combine with Salmeterol as Seretide.",
        "Salmeterol. Class: Long-acting beta-2 agonist LABA. Indications: Asthma and COPD maintenance, exercise-induced asthma prevention. Do NOT use as rescue medication. Always combine with ICS in asthma.",
        "Formoterol. Class: LABA. Indications: COPD and asthma maintenance. Onset faster than Salmeterol. Can be used as rescue in SMART therapy with Budesonide.",
        "Dexamethasone. Class: High potency glucocorticoid. Indications: Inflammatory conditions, cerebral oedema, anaphylaxis, croup, COVID-19, dexamethasone suppression test, pre-term labour lung maturation. Dose: 0.5-24mg daily depending on indication. 0.1mg per kg in croup. 6mg OD in COVID-19 requiring oxygen. Anti-inflammatory: 25x potency of Hydrocortisone.",
        "Prednisolone. Class: Intermediate potency glucocorticoid. Indications: Inflammatory and autoimmune conditions, nephrotic syndrome, pemphigus, SLE, IBD, haematological conditions. Dose: 5-60mg daily. Taper gradually to avoid adrenal insufficiency. Cushing syndrome, osteoporosis, hyperglycaemia with prolonged use.",
        "Methylprednisolone. Indications: IV pulse therapy for severe inflammation, spinal cord injury, severe asthma. IV: 500-1000mg OD pulse. Oral: 4-64mg daily.",
        "Hydrocortisone. Class: Natural glucocorticoid. Indications: Adrenal insufficiency replacement, anaphylaxis, status asthmaticus, septic shock adjunct. IM/IV: 100-200mg every 4-6 hours in emergency. Oral: 10-20mg morning, 5-10mg afternoon for replacement.",
        "Ceftriaxone Sodium. Class: Third-generation cephalosporin. Indications: Severe bacterial infections, meningitis, typhoid enteric fever, gonorrhoea, pyelonephritis, intra-abdominal infections. IM/IV: 1-2g OD or BD. Meningitis: 2g BD. Neonatal: 50mg per kg. Biliary sludging with prolonged use.",
        "Cefuroxime. Class: Second-generation cephalosporin. Indications: Respiratory tract infections, otitis media, sinusitis, skin infections, UTI. Oral: 250-500mg BD. IV: 750mg-1.5g TDS.",
        "Cefixime. Class: Third-generation oral cephalosporin. Indications: RTI, UTI, typhoid. Dose: 200-400mg OD or BD. Paediatric suspension 100mg/5mL.",
        "Cefpodoxime. Class: Third-generation oral cephalosporin. Indications: Respiratory and urinary tract infections. Dose: 100-200mg BD with food.",
        "Diclofenac Sodium. Class: NSAID, non-selective COX inhibitor. Indications: Pain, inflammation, fever, dysmenorrhoea, osteoarthritis, rheumatoid arthritis. Dose: 50mg BD or TDS with food. SR: 75-100mg OD or BD. Topical gel. Avoid in peptic ulcer, renal impairment, heart failure. COX-2 selectivity: low.",
        "Ibuprofen. Class: NSAID. Indications: Mild to moderate pain, fever, inflammation, dysmenorrhoea. Dose: 200-400mg TDS with food. Paediatric: 5-10 mg per kg per dose QID. Safer GI profile than Aspirin.",
        "Naproxen. Class: NSAID. Indications: Pain, inflammation, gout, dysmenorrhoea. Dose: 250-500mg BD. Long half-life allows twice daily dosing.",
        "Etoricoxib. Class: COX-2 selective inhibitor. Indications: Osteoarthritis, rheumatoid arthritis, gout, ankylosing spondylitis. Dose: 60-120mg OD. Better GI tolerability but increased CV risk.",
        "Tramadol Hydrochloride. Class: Opioid analgesic, weak mu-agonist plus SNRI. Indications: Moderate to severe pain. Dose: 50-100mg every 4-6 hours. Maximum 400mg daily. Extended release: 100-400mg OD. Serotonin syndrome risk with SSRIs. Seizure risk. Dependence potential.",
        "Morphine Sulphate. Class: Strong opioid. Indications: Severe pain, palliative care, acute MI pain, dyspnoea in terminal illness. Dose: 5-20mg every 4 hours oral, titrate. IV: 2-5mg slow. Paediatric: 0.1mg per kg. Monitor respiratory rate. Naloxone antidote.",
        "Fentanyl. Class: Strong synthetic opioid. Indications: Procedural pain, breakthrough cancer pain, anaesthesia adjunct. Transdermal patch: 12-100 mcg per hour. Oral transmucosal. 100x potency of morphine.",
        "Aspirin. Indications: Low dose 75-150mg OD antiplatelet for secondary prevention of MI, stroke, ACS. Higher dose 300-600mg analgesic antipyretic. Enteric coated for GI protection. Avoid in peptic ulcer, bleeding disorders. Reye syndrome in children - avoid in viral fevers.",
        "Clopidogrel. Indications: ACS, post-stent, stroke prevention. Mechanism: P2Y12 ADP receptor antagonist, irreversible platelet inhibition. Dose: 75mg OD maintenance. Loading: 300-600mg. Dual antiplatelet with Aspirin for 12 months post-ACS or stent.",
        "Ticagrelor. Indications: ACS. Mechanism: Reversible P2Y12 antagonist. Dose: 90mg BD. Loading 180mg. Preferred over Clopidogrel in high-risk ACS. Dyspnoea side effect.",
        "Warfarin Sodium. Indications: AF, VTE treatment and prophylaxis, mechanical heart valves, hypercoagulable states. Mechanism: Vitamin K antagonist. Dose: Individual, guided by INR. Target INR 2-3 standard, 2.5-3.5 for mechanical mitral valve. Weekly INR monitoring initially. Multiple drug and food interactions. Reversal: Vitamin K, FFP, PCC.",
        "Rivaroxaban. Class: DOAC, Factor Xa inhibitor. Indications: AF stroke prevention, VTE treatment, post-hip/knee arthroplasty prophylaxis. Dose: AF 20mg OD with evening meal. VTE treatment 15mg BD x21 days then 20mg OD. Reversal: Andexanet alfa.",
        "Apixaban. Class: DOAC, Factor Xa inhibitor. Indications: AF, VTE, post-arthroplasty. Dose: AF 5mg BD or 2.5mg BD in elderly or low weight. VTE 10mg BD x7 days then 5mg BD.",
        "Dabigatran. Class: DOAC, direct thrombin inhibitor. Indications: AF, VTE. Dose: AF 150mg BD or 110mg BD elderly. Reversal: Idarucizumab.",
        "Heparin Sodium. Class: Unfractionated heparin UFH. Indications: VTE treatment, ACS, arterial thrombosis, during cardiac surgery. Mechanism: Antithrombin III activator. IV: Load 80 units per kg then 18 units per kg per hour infusion, adjust by APTT. SubQ: 5000 units BD or TDS prophylaxis. Monitor APTT. Reversal: Protamine sulphate.",
        "Enoxaparin Sodium. Brand: Clexane, Inhixa. Class: LMWH. Indications: VTE prophylaxis and treatment, ACS. Dose: Prophylaxis 40mg OD SubQ. Treatment 1mg per kg BD SubQ. Dose adjust in renal impairment.",
        "Ranitidine Hydrochloride. Note: WITHDRAWN from global market including India as of 2020 due to NDMA contamination. Replace with Pantoprazole, Famotidine, or Esomeprazole. Do not prescribe.",
        "Digoxin. Indications: Heart failure with reduced EF, atrial fibrillation rate control. Dose: 0.125-0.25mg OD. Narrow therapeutic index TDM required. Target level 0.5-0.9 ng per mL. Toxicity: nausea, visual disturbance, arrhythmias. Hypokalaemia increases toxicity.",
        "Hydrochlorothiazide. Class: Thiazide diuretic. Indications: Hypertension, oedema, nephrolithiasis calcium stones. Dose: 12.5-25mg OD. Metabolic effects: hypokalaemia, hyperglycaemia, hyperuricaemia, dyslipidaemia.",
        "Chlorthalidone. Class: Thiazide-like diuretic. Longer acting than HCTZ. Dose: 12.5-25mg OD. Preferred over HCTZ in hypertension for cardiovascular outcomes.",
        "Furosemide. Class: Loop diuretic. Indications: Oedema in heart failure, cirrhosis, nephrotic syndrome, hypertension resistant, acute pulmonary oedema. Dose: 20-80mg OD or BD. IV: 40-80mg. Rapid acting 30-60 min. Hypokalaemia, hyponatraemia, ototoxicity with high doses.",
        "Torsemide. Class: Loop diuretic. Dose: 5-20mg OD. Oral bioavailability better than Furosemide. Preferred in heart failure.",
        "Spironolactone. Class: Potassium-sparing aldosterone antagonist. Indications: Heart failure with reduced EF, hyperaldosteronism, cirrhosis with ascites, resistant hypertension. Dose: 25-200mg daily. Hyperkalaemia risk especially with ACEi or ARB. Gynaecomastia.",
        "Eplerenone. Class: Selective aldosterone antagonist. Indications: Heart failure post-MI, hypertension. Dose: 25-50mg OD or BD. Fewer hormonal side effects than Spironolactone.",
        "Carbamazepine. Indications: Epilepsy focal and generalised, trigeminal neuralgia, bipolar disorder. Dose: 100-1200mg daily in 2-4 divided doses. TDM target: 4-12 mcg per mL. Strong enzyme inducer - multiple drug interactions. SJS risk - HLA-B 1502 screening in Asian patients. CBC monitoring.",
        "Phenytoin Sodium. Indications: Epilepsy except absence seizures, status epilepticus IV. Dose: 200-400mg OD or BD. TDM target: 10-20 mcg per mL. Non-linear pharmacokinetics - small dose changes cause large level changes. Enzyme inducer. Gingival hyperplasia, hirsutism, folate deficiency.",
        "Phenobarbitone. Synonyms: Phenobarbital. Indications: Epilepsy all types except absence, status epilepticus. Dose: 60-180mg at night. TDM target: 15-40 mcg per mL. Sedation, cognitive impairment. Strong enzyme inducer.",
        "Valproate Sodium. Synonyms: Sodium Valproate, Divalproex. Indications: Epilepsy all types especially generalised, bipolar disorder, migraine prophylaxis. Dose: 200-2000mg daily in 2-3 doses. TDM target: 50-100 mcg per mL. TERATOGENIC - neural tube defects, avoid in women of childbearing potential unless essential. Hepatotoxicity, thrombocytopaenia.",
        "Levetiracetam. Indications: Focal epilepsy, generalised epilepsy adjunct. Dose: 250-1500mg BD. Well tolerated, few drug interactions. Mood and behavioural side effects.",
        "Lamotrigine. Indications: Focal and generalised epilepsy, bipolar depression. Dose: 25-400mg daily, slow titration. SJS risk - titrate slowly, especially with Valproate which doubles Lamotrigine levels.",
        "Haloperidol. Class: Typical antipsychotic. Indications: Schizophrenia, acute psychosis, delirium, Tourette syndrome, palliative care agitation. Dose: 0.5-10mg BD or TDS oral. IM depot: Haloperidol Decanoate 50-200mg monthly. Extrapyramidal side effects, tardive dyskinesia.",
        "Chlorpromazine. Class: Typical antipsychotic. Indications: Schizophrenia, mania, intractable hiccups. Dose: 25-300mg daily. Sedating. Photosensitivity. Extrapyramidal effects.",
        "Olanzapine. Class: Atypical antipsychotic. Indications: Schizophrenia, acute mania, bipolar maintenance. Dose: 5-20mg OD. Metabolic syndrome - weight gain, diabetes, dyslipidaemia. Monitor BMI, glucose, lipids.",
        "Risperidone. Class: Atypical antipsychotic. Indications: Schizophrenia, bipolar mania, autism irritability. Dose: 1-8mg OD or BD. Dose-dependent extrapyramidal effects. Prolactin elevation.",
        "Quetiapine. Class: Atypical antipsychotic. Indications: Schizophrenia, bipolar disorder, adjunct depression. Dose: 150-750mg daily. Sedating at low doses. Metabolic effects.",
        "Escitalopram. Class: SSRI. Indications: Depression, generalised anxiety disorder, panic disorder, OCD, social anxiety. Dose: 10-20mg OD. Well tolerated. QTc prolongation at high doses. Serotonin syndrome with other serotonergic agents.",
        "Sertraline. Class: SSRI. Indications: Depression, PTSD, OCD, panic disorder, social anxiety, PMDD. Dose: 50-200mg OD. Multiple indications, safe in cardiac disease.",
        "Fluoxetine. Class: SSRI. Indications: Depression, OCD, bulimia nervosa, panic disorder. Dose: 20-60mg OD. Long half-life 4-6 days. CYP2D6 inhibitor - multiple interactions.",
        "Amitriptyline. Class: Tricyclic antidepressant TCA. Indications: Depression, neuropathic pain, migraine prophylaxis, fibromyalgia, bedwetting. Dose: Depression 75-150mg nocte. Neuropathic pain 10-75mg nocte. Anticholinergic, sedating, cardiac arrhythmias, dangerous in overdose.",
        "Pregabalin. Class: Calcium channel alpha-2-delta ligand. Indications: Neuropathic pain diabetic peripheral, post-herpetic neuralgia, fibromyalgia, generalised anxiety disorder, focal epilepsy adjunct. Dose: 75-300mg BD. Dizziness, somnolence, weight gain, peripheral oedema.",
        "Gabapentin. Class: Same mechanism as Pregabalin. Indications: Neuropathic pain, focal epilepsy adjunct. Dose: 300-1200mg TDS. Non-linear absorption. Gabapentin enacarbil extended release.",
        "Iron Sucrose. Indications: Iron deficiency anaemia when oral iron not tolerated or insufficient. IV: 200mg over 30 minutes, may give 3 times per week. Total dose calculated by Ganzoni formula. Monitor ferritin, Hb monthly.",
        "Ferrous Sulphate. Indications: Iron deficiency anaemia. Dose: 200mg TDS between meals. GI side effects common - constipation, nausea. Stool blackening expected. Take with Vitamin C to improve absorption.",
        "Folic Acid. Indications: Megaloblastic anaemia from folate deficiency, pregnancy pre-conception and first trimester, Methotrexate supplementation, haemolytic anaemia. Dose: 5mg OD for deficiency. 0.4-5mg OD for pregnancy. 5mg weekly for MTX supplementation.",
        "Cyanocobalamin. Synonyms: Vitamin B12. Indications: Vitamin B12 deficiency, pernicious anaemia, vegan diet supplementation. Dose: 1000mcg IM weekly x 4 weeks, then monthly maintenance. Oral: 1000mcg OD if dietary deficiency.",
        "Hydroxocobalamin. Indications: Vitamin B12 deficiency, cyanide poisoning antidote. IM: 1mg three times weekly x 2 weeks, then monthly. Preferred over Cyanocobalamin as binds cyanide.",
        "Calcium Carbonate. Indications: Hypocalcaemia, osteoporosis, renal osteodystrophy, antacid. Dose: 500-2000mg elemental calcium daily in divided doses. Take with food to improve absorption. Constipation.",
        "Calcium Citrate. Indications: Hypocalcaemia, osteoporosis. Better absorbed than Carbonate, take without food. Preferred in achlorhydria and PPI users.",
        "Vitamin D3. Synonyms: Cholecalciferol. Indications: Vitamin D deficiency, rickets, osteomalacia, osteoporosis adjunct. Dose: 60,000 IU sachet weekly x 8-12 weeks for deficiency, then monthly maintenance. Daily: 1000-2000 IU. Check 25-OH Vitamin D levels. Hypercalcaemia with excessive doses.",
        "Calcitriol. Synonyms: Active Vitamin D, 1,25-dihydroxycholecalciferol. Indications: Renal osteodystrophy, hypoparathyroidism. Dose: 0.25-1 mcg OD. Does not require renal activation - use in CKD.",
        "Hydroxychloroquine Sulphate. Indications: Malaria prophylaxis and treatment, rheumatoid arthritis, SLE, discoid lupus. Dose: Malaria: 400mg weekly prophylaxis, 800mg loading then 400mg at 6h, 24h, 48h for treatment. RA/SLE: 200-400mg OD. Maximum 5mg per kg per day to prevent retinopathy. Ophthalmology review every 6-12 months.",
        "Chloroquine. Indications: Malaria P.vivax treatment and prophylaxis, amoebiasis liver. Dose: Malaria: 600mg base then 300mg at 6h, 24h, 48h. Prophylaxis 300mg weekly. Resistance common in falciparum malaria.",
        "Artemether-Lumefantrine. Brand: Coartem. Indications: Uncomplicated falciparum malaria. Dose: Weight-based, 6 doses over 3 days. Take with fatty food for absorption. First-line for falciparum in endemic areas.",
        "Doxycycline malaria prophylaxis: 100mg OD starting 2 days before travel, during, and 28 days after return. Photosensitivity - use sunscreen.",
        "Primaquine Phosphate. Indications: P.vivax and P.ovale radical cure to eliminate liver hypnozoites, P.falciparum gametocytocide. Dose: 15mg OD x 14 days for vivax radical cure. G6PD testing mandatory before use - haemolysis in G6PD deficiency.",
        "Cotrimoxazole HIV prophylaxis: TMP-SMX DS 960mg OD for PCP prophylaxis when CD4 below 200. Continue until CD4 above 200 for 3 months on ART.",
        "Tenofovir Disoproxil Fumarate. Class: NRTI, nucleoside reverse transcriptase inhibitor. Indications: HIV infection ART, Hepatitis B. Dose: 300mg OD. Renal toxicity monitor creatinine and phosphorus. Bone density monitoring.",
        "Efavirenz. Class: NNRTI. Indications: HIV ART first line. Dose: 600mg OD at bedtime. Neuropsychiatric side effects - vivid dreams, dizziness. Teratogenic.",
        "Dolutegravir. Class: Integrase strand transfer inhibitor INSTI. Indications: HIV ART preferred. Dose: 50mg OD. High barrier to resistance. Neural tube defect risk in early pregnancy.",
        "Zidovudine. Class: NRTI. Indications: HIV, PMTCT prevention of mother to child transmission. Dose: 300mg BD. Bone marrow suppression - anaemia, neutropenia. Monitor CBC.",
        "Oseltamivir. Brand: Tamiflu. Indications: Influenza treatment and prophylaxis. Dose: 75mg BD x 5 days for treatment. 75mg OD x 10 days prophylaxis. Start within 48 hours of symptom onset.",
        "Acyclovir. Indications: Herpes simplex HSV, varicella-zoster VZV. Dose: HSV: 200-400mg 5 times daily. Zoster: 800mg 5 times daily x 7 days. IV: 5-10mg per kg every 8 hours for encephalitis. Adequate hydration to prevent nephrotoxicity.",
        "Methotrexate. Indications: Rheumatoid arthritis, psoriasis, psoriatic arthritis, certain malignancies. RA dose: 7.5-25mg weekly. Folic acid 5mg weekly except MTX day. LFT monitoring monthly. Teratogenic. Bone marrow suppression, interstitial lung disease.",
        "Hydroxychloroquine RA dose: 200-400mg OD. Disease modifying antirheumatic drug DMARD. Safe in pregnancy.",
        "Sulfasalazine. Indications: Rheumatoid arthritis, inflammatory bowel disease ulcerative colitis, Crohn's. RA dose: 500mg OD increasing to 1000mg BD. IBD: 1-4g daily. Folate supplementation. G6PD check.",
        "Allopurinol. Indications: Gout chronic, tumour lysis syndrome prevention, uric acid nephrolithiasis. Dose: Start 100mg OD, increase monthly to target urate below 360 micromol/L or 6mg/dL. Maximum 900mg daily. HLA-B 5801 screening in Han Chinese and Thai patients for SJS risk.",
        "Colchicine. Indications: Acute gout attack, gout prophylaxis, familial Mediterranean fever, pericarditis. Dose: Acute gout 0.5mg BD for 3-5 days. Prophylaxis 0.5mg OD. GI toxicity dose-limiting. Drug interactions: CYP3A4 and P-glycoprotein inhibitors increase toxicity.",
        "Alendronate. Class: Bisphosphonate. Indications: Osteoporosis, Paget disease. Dose: 70mg weekly. Take on empty stomach with full glass water, remain upright 30 minutes after. Oesophageal ulceration. Osteonecrosis of jaw rare.",
        "Zoledronic Acid. Class: IV bisphosphonate. Indications: Osteoporosis, hypercalcaemia of malignancy, bone metastases, Paget disease. Dose: Osteoporosis 5mg IV annually. Hypercalcaemia 4mg IV over 15 minutes. Flu-like reaction after first dose.",
        "Tamoxifen. Class: Selective oestrogen receptor modulator SERM. Indications: ER positive breast cancer adjuvant, risk reduction. Dose: 20mg OD x 5-10 years. Endometrial cancer risk. Thromboembolic events. Hot flushes.",
        "Letrozole. Class: Aromatase inhibitor. Indications: Postmenopausal ER positive breast cancer. Dose: 2.5mg OD. Joint pains, osteoporosis monitoring.",
        "Imatinib. Class: Tyrosine kinase inhibitor. Indications: CML chronic myeloid leukaemia, GIST. Dose: CML 400mg OD. Oedema, nausea, myelosuppression.",
        "Rituximab. Class: Anti-CD20 monoclonal antibody. Indications: B-cell lymphomas, RA, SLE refractory, ANCA vasculitis. IV infusion. Infusion reactions. PML risk.",
        "Adalimumab. Brand: Humira. Class: Anti-TNF monoclonal antibody. Indications: Rheumatoid arthritis, psoriatic arthritis, ankylosing spondylitis, Crohn's, psoriasis. SubQ 40mg every 2 weeks. TB screening mandatory before initiation.",
        "Insulin NPH 70/30 premix. Indications: Type 2 DM twice daily regimen. Dose: Before breakfast and dinner. Convenient but less flexible than basal-bolus.",
        "Glipizide. Class: Second generation sulfonylurea. Dose: 5-20mg daily. Give 30 minutes before meals.",
        "Pioglitazone. Class: Thiazolidinedione. Indications: Type 2 DM. Mechanism: PPAR-gamma agonist, insulin sensitiser. Dose: 15-45mg OD. Fluid retention, heart failure risk, bladder cancer association. Weight gain.",
        "Sitagliptin. Class: DPP-4 inhibitor. Indications: Type 2 DM. Dose: 100mg OD. Weight neutral. Pancreatitis rare. Dose reduce in renal impairment.",
        "Empagliflozin. Class: SGLT-2 inhibitor. Indications: Type 2 DM, heart failure, CKD. Dose: 10-25mg OD. Cardiorenal protection. Genital fungal infections, UTI, DKA risk. Discontinue before surgery.",
        "Dapagliflozin. Class: SGLT-2 inhibitor. Indications: Type 2 DM, heart failure with reduced EF, CKD. Dose: 10mg OD. Cardiorenal protective.",
        "Liraglutide. Class: GLP-1 receptor agonist. Indications: Type 2 DM, obesity. Dose: SubQ 0.6-1.8mg OD. Weight loss benefit. Nausea. Cardioprotective.",
        "Semaglutide. Class: GLP-1 receptor agonist. Indications: Type 2 DM, obesity. Dose: SubQ 0.25-1mg weekly. Oral 3-14mg OD. Significant weight loss. GI side effects.",
        "Enalapril. Class: ACE inhibitor. Indications: Hypertension, heart failure, diabetic nephropathy. Dose: 5-20mg OD or BD. Dry cough side effect.",
        "Lisinopril. Class: ACE inhibitor. Indications: Hypertension, heart failure, post-MI. Dose: 2.5-40mg OD. Not hepatically metabolised - advantage in liver disease.",
        "Valsartan. Class: ARB. Indications: Hypertension, heart failure. Dose: 80-320mg OD.",
        "Telmisartan. Class: ARB. Indications: Hypertension, cardiovascular risk reduction. Dose: 20-80mg OD. Longest half-life among ARBs.",
        "Sacubitril-Valsartan. Brand: Entresto. Class: ARNI angiotensin receptor neprilysin inhibitor. Indications: Heart failure with reduced EF. Dose: 24/26mg to 97/103mg BD. Superior to Enalapril in HFrEF. Do not combine with ACEi.",
        "Bisoprolol. Class: Beta-1 selective blocker. Indications: Hypertension, heart failure, angina, AF rate control. Dose: 1.25-10mg OD. Preferred beta-blocker in heart failure.",
        "Carvedilol. Class: Non-selective beta-blocker plus alpha-1 blocker. Indications: Heart failure, hypertension, post-MI. Dose: 3.125-25mg BD. Titrate slowly in heart failure.",
        "Nebivolol. Class: Beta-1 selective blocker with NO-mediated vasodilation. Indications: Hypertension, heart failure. Dose: 2.5-10mg OD.",
        "Ivabradine. Indications: Heart failure with reduced EF and elevated resting HR despite beta-blocker, stable angina. Dose: 5-7.5mg BD. Reduces heart rate without affecting contractility. Visual side effects.",
        "Ezetimibe. Mechanism: Reduces intestinal cholesterol absorption. Indications: Hypercholesterolaemia adjunct to statin or statin intolerant. Dose: 10mg OD. Combine with statin for additive LDL lowering.",
        "Rosuvastatin. Class: High potency statin. Dose: 5-40mg OD at any time. Less drug interactions than Atorvastatin.",
        "Fenofibrate. Class: Fibrate. Indications: Hypertriglyceridaemia, mixed dyslipidaemia. Dose: 145mg OD with food. Reduces triglycerides 30-50%. Myopathy risk with statins.",
        "Gemfibrozil. Class: Fibrate. Dose: 600mg BD 30 min before meals. Avoid with statins due to myopathy risk.",
        "Evolocumab. Brand: Repatha. Class: PCSK9 inhibitor. Indications: Familial hypercholesterolaemia, high CV risk on maximum statin. SubQ 140mg every 2 weeks or 420mg monthly. Dramatic LDL lowering 50-60% additional.",
        "Alogliptin. Class: DPP-4 inhibitor. Dose: 25mg OD. Dose reduce in renal impairment.",
        "Acarbose. Class: Alpha-glucosidase inhibitor. Indications: Type 2 DM post-meal glucose control. Dose: 25-100mg TDS with first bite of meal. GI side effects - flatulence, diarrhoea.",
        "Repaglinide. Class: Meglitinide. Indications: Type 2 DM post-meal glucose. Dose: 0.5-4mg before each meal. Short acting, flexible timing.",
        "Glibenclamide Metformin fixed dose combination. Available as 2.5/500mg and 5/500mg tablets. Convenient for compliant type 2 DM patients already on both drugs.",
        "Ayurvedic medicines used alongside modern treatment: Karela Bitter gourd, Methi Fenugreek, Gudmar Gymnema for diabetes. Ashwagandha for stress. Brahmi for cognition. Triphala for constipation. Discuss with patient regarding interactions.",
        "Homeopathic and alternative medicine: Patients may use alongside conventional treatment. Ensure no harmful interactions. Document in notes.",
        "Generic medicines under Jan Aushadhi Scheme: Metformin, Atorvastatin, Amlodipine, Metoprolol, Losartan, Aspirin, Clopidogrel, Pantoprazole, Omeprazole, Amoxicillin, Ciprofloxacin, Azithromycin, Ceftriaxone available at subsidised rates.",
        "Biosimilars available in India: Trastuzumab biosimilar, Filgrastim biosimilar, Erythropoietin biosimilar, Adalimumab biosimilar, Rituximab biosimilar at lower cost than originators.",
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        for entry in drug_entries:
            f.write(entry + "\n")

    print(f"  ✅ Indian Pharmacopoeia corpus created ({len(drug_entries)} drug entries)")


if __name__ == "__main__":
    download_ai4bharat_sangraha()
    download_medmcqa_indic()
    download_hinglish_corpus()
    create_synthetic_clinical_notes()
    create_pharmacopoeia_corpus()

    print("\n" + "=" * 60)
    print("Corpus Download/Creation Complete")
    print("=" * 60)

    # Report file sizes
    for fname in ["sangraha_hi", "sangraha_ta", "sangraha_bn", "sangraha_te", "sangraha_mr",
                  "medmcqa_indic", "hinglish_conversations", "synthetic_clinical_notes", "indian_pharmacopoeia"]:
        fpath = RAW_DIR / f"{fname}.txt"
        if fpath.exists():
            size_mb = fpath.stat().st_size / (1024 * 1024)
            print(f"  {fname:35s} {size_mb:8.1f} MB")

    print(f"\nNext step: python scripts/02_prepare_weighted_corpus.py")
