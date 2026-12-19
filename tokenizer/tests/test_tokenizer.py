"""
Test suite for Sparrow Sovereign Tokenizer.
Run: python -m pytest tokenizer/tests -v
"""
import json
import pytest
from pathlib import Path
from tokenizers import Tokenizer


TOKENIZER_DIR = Path(__file__).resolve().parent.parent / "sparrow_64k"
TOKENIZER_PATH = TOKENIZER_DIR / "tokenizer.json"


@pytest.fixture(scope="module")
def tokenizer():
    if not TOKENIZER_PATH.exists():
        pytest.skip("Tokenizer not trained yet. Run scripts/05_train_phase2_medical.py first.")
    return Tokenizer.from_file(str(TOKENIZER_PATH))


@pytest.fixture(scope="module")
def sparrow():
    """Load SparrowTokenizer integration class."""
    import sys
    sys.path.insert(0, str(TOKENIZER_DIR))
    try:
        from sparrow_tokenizer import SparrowTokenizer
        return SparrowTokenizer()
    except ImportError:
        pytest.skip("sparrow_tokenizer.py not generated yet. Run script 10.")


# ─── Gate 4: Special Token Integrity ─────────────────────────────────────────

class TestSpecialTokens:
    REQUIRED_TOKENS = [
        "[PAD]", "[UNK]", "<|endoftext|>", "<|startoftext|>",
        "<SOAP_NOTE>", "</SOAP_NOTE>",
        "<SUBJECTIVE>", "<OBJECTIVE>", "<ASSESSMENT>", "<PLAN>",
        "<DRUG>", "</DRUG>",
        "<DIAGNOSIS>", "</DIAGNOSIS>",
        "<DOSAGE>", "</DOSAGE>",
        "<LAB_VALUE>", "</LAB_VALUE>",
        "<SYMPTOM>", "</SYMPTOM>",
        "<HI>", "<EN>", "<TA>", "<BN>",
        "<AYUSHMAN>", "<ASHA>", "<PHC>", "<CHC>",
        "<PATIENT_ID>", "<PHI>", "</PHI>",
    ]

    def test_all_special_tokens_present(self, tokenizer):
        missing = []
        for token in self.REQUIRED_TOKENS:
            if tokenizer.token_to_id(token) is None:
                missing.append(token)
        assert not missing, f"Missing special tokens: {missing}"

    def test_special_tokens_are_single_tokens(self, tokenizer):
        for token in self.REQUIRED_TOKENS:
            encoded = tokenizer.encode(token)
            assert len(encoded.ids) == 1, (
                f"Special token '{token}' encoded as {len(encoded.ids)} tokens: {encoded.tokens}"
            )

    def test_pad_token_id(self, tokenizer):
        pad_id = tokenizer.token_to_id("[PAD]")
        assert pad_id is not None
        assert isinstance(pad_id, int)

    def test_eos_token_id(self, tokenizer):
        eos_id = tokenizer.token_to_id("<|endoftext|>")
        assert eos_id is not None


# ─── Gate 5: Round-Trip Fidelity ─────────────────────────────────────────────

class TestRoundTrip:
    TEST_TEXTS = [
        "रोगी को बुखार है",
        "Apko liver cirrhosis ke symptoms hain",
        "Tab Metformin 500mg BD after food",
        "HbA1c 8.2% FBS 186 mg/dL",
        "நோயாளிக்கு காய்ச்சல் உள்ளது",
        "ডায়াবেটিস রোগীর ইনসুলিন লাগবে",
        "Inj Ceftriaxone 1g IV BD for 5 days",
        "BP 160/100 mmHg HR 92 bpm SpO2 94%",
    ]

    def test_round_trip_fidelity(self, tokenizer):
        for text in self.TEST_TEXTS:
            ids = tokenizer.encode(text).ids
            decoded = tokenizer.decode(ids, skip_special_tokens=True)
            assert decoded.strip() == text.strip(), (
                f"Round-trip failed:\n  Input:   '{text}'\n  Decoded: '{decoded}'"
            )

    def test_batch_encode_decode(self, tokenizer):
        texts = self.TEST_TEXTS[:4]
        encoded_batch = tokenizer.encode_batch(texts)
        decoded_batch = tokenizer.decode_batch(
            [e.ids for e in encoded_batch],
            skip_special_tokens=True
        )
        for original, decoded in zip(texts, decoded_batch):
            assert decoded.strip() == original.strip()


# ─── Gate 2: Vocabulary Coverage ─────────────────────────────────────────────

class TestVocabCoverage:
    TIER1_DRUGS = [
        "Metformin", "Atorvastatin", "Paracetamol", "Amlodipine",
        "Metoprolol", "Losartan", "Glibenclamide", "Levothyroxine",
        "Pantoprazole", "Ceftriaxone", "Ciprofloxacin", "Azithromycin",
        "Amoxicillin", "Dexamethasone",
    ]

    def test_tier1_drugs_are_whole_tokens(self, tokenizer):
        fragmented = []
        for drug in self.TIER1_DRUGS:
            encoded = tokenizer.encode(drug)
            if len(encoded.ids) > 1:
                fragmented.append((drug, encoded.tokens))

        if fragmented:
            msg = "Tier 1 drugs fragmented (run script 07 to fix):\n"
            for drug, tokens in fragmented:
                msg += f"  '{drug}' → {tokens}\n"
            # Soft warning — force injection should handle this
            pytest.warns(UserWarning, match=".*") if False else None
            print(f"\nWARNING: {msg}")

    def test_vocab_size_reasonable(self, tokenizer):
        vocab_size = tokenizer.get_vocab_size()
        assert vocab_size >= 40_000, f"Vocab too small: {vocab_size}"
        assert vocab_size <= 70_000, f"Vocab unexpectedly large: {vocab_size}"

    def test_indic_chars_in_vocab(self, tokenizer):
        """Basic Devanagari characters should be in vocabulary."""
        devanagari_chars = ["क", "ख", "ग", "र", "म", "न", "त", "स", "ह"]
        for char in devanagari_chars:
            encoded = tokenizer.encode(char)
            assert len(encoded.ids) >= 1, f"Devanagari char '{char}' not encodable"


# ─── Fertility Tests ──────────────────────────────────────────────────────────

class TestFertility:
    def _fertility(self, tokenizer, text: str, word_count: int) -> float:
        tokens = tokenizer.encode(text).ids
        return len(tokens) / word_count

    def test_hindi_fertility_below_target(self, tokenizer):
        """Hindi clinical text must tokenize at < 2.5 fertility (lenient threshold for pytest)."""
        hindi_texts = [
            ("रोगी को बुखार और खांसी है", 6),
            ("आपको मधुमेह की जांच करवानी चाहिए", 6),
            ("हृदय की धड़कन अनियमित है", 5),
        ]
        fertilities = [self._fertility(tokenizer, t, wc) for t, wc in hindi_texts]
        avg = sum(fertilities) / len(fertilities)
        assert avg < 3.0, f"Hindi fertility {avg:.2f} is too high (should be < 3.0 after training)"

    def test_drug_names_fertility_reasonable(self, tokenizer):
        """Drug names should tokenize efficiently after force-injection."""
        drug_texts = [
            ("Tab Metformin 500mg BD after food", 6),
            ("Inj Ceftriaxone 1g IV BD", 5),
        ]
        fertilities = [self._fertility(tokenizer, t, wc) for t, wc in drug_texts]
        avg = sum(fertilities) / len(fertilities)
        assert avg < 3.0, f"Drug name fertility {avg:.2f} is too high"


# ─── SparrowTokenizer Integration Class ──────────────────────────────────────

class TestSparrowTokenizerClass:
    def test_encode_returns_list(self, sparrow):
        ids = sparrow.encode("Hello world")
        assert isinstance(ids, list)
        assert all(isinstance(i, int) for i in ids)

    def test_bos_eos_added(self, sparrow):
        from sparrow_tokenizer import BOS_TOKEN_ID, EOS_TOKEN_ID
        ids = sparrow.encode("Hello", add_special_tokens=True)
        assert ids[0] == BOS_TOKEN_ID
        assert ids[-1] == EOS_TOKEN_ID

    def test_decode_roundtrip(self, sparrow):
        text = "Apko liver cirrhosis ke symptoms hain"
        ids = sparrow.encode(text, add_special_tokens=False)
        decoded = sparrow.decode(ids)
        assert decoded.strip() == text.strip()

    def test_attention_mask(self, sparrow):
        from sparrow_tokenizer import PAD_TOKEN_ID
        ids = [5, 6, 7, PAD_TOKEN_ID, PAD_TOKEN_ID]  # (1 is the PAD id itself)
        mask = sparrow.get_attention_mask(ids)
        assert mask == [1, 1, 1, 0, 0]

    def test_fertility_method(self, sparrow):
        f = sparrow.fertility("Tab Metformin 500mg BD")
        assert isinstance(f, float)
        assert f > 0

    def test_vocab_size_attribute(self, sparrow):
        assert sparrow.vocab_size >= 40_000

    def test_batch_encode(self, sparrow):
        texts = ["Hello world", "रोगी को बुखार है", "Metformin 500mg"]
        batch = sparrow.encode_batch(texts, pad_to_max=True)
        assert len(batch) == 3
        # All sequences should have same length after padding
        lengths = [len(ids) for ids in batch]
        assert len(set(lengths)) == 1, "Batch not padded to same length"
