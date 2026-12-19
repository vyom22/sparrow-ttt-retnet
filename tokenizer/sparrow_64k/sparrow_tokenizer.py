"""
SparrowTokenizer v1.0: Sparrow 64k Medical-Indic BPE tokenizer
==============================================================

A BPE tokenizer for LLM training/inference, designed for Indian healthcare text: Hindi, Tamil, Bengali, Telugu, Marathi,
Hinglish, clinical abbreviations, drug names, lab values.

Key properties
--------------
- Vocab size  : 64,175 tokens
- Pre-tokenizer: Metaspace (▁)
- Normalization: NFKC, so decode(encode(text)) is not always byte-identical
  (newlines/whitespace runs are not preserved; see tokenizer/README.md)
- Special tokens: 50 (structural + clinical + PII + language tags)
- Fertility    : 1.41-2.19 tokens/word on FLORES-200 (eng/hin/mar/ben/tam/tel),
                 vs 7.8-25 for GPT-2 and 1.65-3.17 for o200k on the Indic languages

Special token IDs
-----------------
    UNK  : 0   [UNK]
    PAD  : 1   [PAD]
    EOS  : 2   <|endoftext|>
    BOS  : 3   <|startoftext|>

Quick start
-----------
    from sparrow_tokenizer import get_tokenizer, VOCAB_SIZE, PAD_TOKEN_ID, EOS_TOKEN_ID

    tok = get_tokenizer()
    ids = tok.encode("Tab Metformin 500mg BD after food")
    text = tok.decode(ids)

    # Batch encode with padding
    batch = tok.encode_batch(["रोगी को बुखार है", "HbA1c 8.2% FBS 186 mg/dL"],
                              pad_to_max=True)

    # Attention mask
    mask = tok.get_attention_mask(batch[0])

    # HuggingFace Transformers
    from transformers import PreTrainedTokenizerFast
    hf_tok = PreTrainedTokenizerFast(tokenizer_file="tokenizer.json",
                                     bos_token="<|startoftext|>",
                                     eos_token="<|endoftext|>",
                                     unk_token="[UNK]",
                                     pad_token="[PAD]")
"""
from pathlib import Path
from tokenizers import Tokenizer
from typing import List, Optional


# ── Token IDs ────────────────────────────────────────────────────────────────
UNK_TOKEN_ID = 0
PAD_TOKEN_ID = 1
EOS_TOKEN_ID = 2
BOS_TOKEN_ID = 3

VOCAB_SIZE = 64175

# ── Clinical special token IDs (look up at runtime for safety) ───────────────
SPECIAL_TOKENS = {
    "structural":       ["[PAD]", "[UNK]", "<|endoftext|>", "<|startoftext|>"],
    "clinical":         ["<SOAP_NOTE>", "</SOAP_NOTE>", "<SUBJECTIVE>", "</SUBJECTIVE>",
                         "<OBJECTIVE>", "</OBJECTIVE>", "<ASSESSMENT>", "</ASSESSMENT>",
                         "<PLAN>", "</PLAN>", "<DISCHARGE_SUMMARY>", "</DISCHARGE_SUMMARY>",
                         "<PRESCRIPTION>", "</PRESCRIPTION>"],
    "entity_tags":      ["<DRUG>", "</DRUG>", "<DIAGNOSIS>", "</DIAGNOSIS>",
                         "<DOSAGE>", "</DOSAGE>", "<LAB_VALUE>", "</LAB_VALUE>",
                         "<SYMPTOM>", "</SYMPTOM>", "<ICD10>", "</ICD10>",
                         "<VITALS>", "</VITALS>"],
    "pii":              ["<PATIENT_ID>", "<DOB>", "<PHI>", "</PHI>"],
    "language_tags":    ["<HI>", "<EN>", "<TA>", "<BN>", "<TE>", "<MR>", "<GU>", "<PA>"],
    "healthcare_system":["<AYUSHMAN>", "<ASHA>", "<PHC>", "<CHC>", "<PMJAY>", "<ABHA>"],
}


class SparrowTokenizer:
    """
    Sparrow 64k Medical-Indic BPE tokenizer.

    Supports:
    - encode / encode_batch
    - decode / decode_batch
    - get_attention_mask
    - fertility ratio
    - HuggingFace compatibility via PreTrainedTokenizerFast
    """

    def __init__(self, tokenizer_path: Optional[str] = None):
        if tokenizer_path is None:
            tokenizer_path = str(Path(__file__).parent / "tokenizer.json")
        self._tok = Tokenizer.from_file(tokenizer_path)
        self.vocab_size = self._tok.get_vocab_size()
        self._tok.enable_padding(pad_id=PAD_TOKEN_ID, pad_token="[PAD]")

    # ── Encoding ──────────────────────────────────────────────────────────────

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        max_length: Optional[int] = None,
    ) -> List[int]:
        """
        Encode a single string to a list of integer token IDs.

        Args:
            text               : Input string.
            add_special_tokens : Prepend BOS and append EOS.
            max_length         : Truncate to this length (EOS preserved at end).

        Returns:
            List[int] of token IDs.
        """
        ids = self._tok.encode(text).ids
        if add_special_tokens:
            ids = [BOS_TOKEN_ID] + ids + [EOS_TOKEN_ID]
        if max_length and len(ids) > max_length:
            ids = ids[:max_length - 1] + [EOS_TOKEN_ID]
        return ids

    def encode_batch(
        self,
        texts: List[str],
        add_special_tokens: bool = False,
        max_length: Optional[int] = None,
        pad_to_max: bool = True,
    ) -> List[List[int]]:
        """
        Batch encode a list of strings with optional padding.

        All sequences are padded to the length of the longest in the batch
        when pad_to_max=True (required for stacking into a tensor).
        """
        all_ids = []
        for enc in self._tok.encode_batch(texts):
            ids = enc.ids
            if add_special_tokens:
                ids = [BOS_TOKEN_ID] + ids + [EOS_TOKEN_ID]
            if max_length and len(ids) > max_length:
                ids = ids[:max_length - 1] + [EOS_TOKEN_ID]
            all_ids.append(ids)

        if pad_to_max and all_ids:
            max_len = max(len(ids) for ids in all_ids)
            all_ids = [ids + [PAD_TOKEN_ID] * (max_len - len(ids)) for ids in all_ids]

        return all_ids

    # ── Decoding ──────────────────────────────────────────────────────────────

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode a list of token IDs back to a string."""
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def decode_batch(
        self,
        batch_ids: List[List[int]],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        """Decode a batch of token ID lists."""
        return self._tok.decode_batch(batch_ids, skip_special_tokens=skip_special_tokens)

    # ── Vocabulary helpers ────────────────────────────────────────────────────

    def token_to_id(self, token: str) -> Optional[int]:
        """Return the integer ID for a token string, or None if not in vocab."""
        return self._tok.token_to_id(token)

    def id_to_token(self, id: int) -> Optional[str]:
        """Return the token string for an integer ID."""
        return self._tok.id_to_token(id)

    def get_vocab(self) -> dict:
        """Return the full vocabulary as {token_str: int_id}."""
        return self._tok.get_vocab()

    # ── LLM training utilities ────────────────────────────────────────────────

    def get_attention_mask(self, ids: List[int]) -> List[int]:
        """
        Return a binary attention mask for a padded sequence.
        1 = real token, 0 = PAD.
        """
        return [0 if i == PAD_TOKEN_ID else 1 for i in ids]

    def fertility(self, text: str) -> float:
        """
        Fertility ratio = token_count / whitespace_word_count.
        Lower is better. Target: ≤1.8 Hindi, ≤2.0 overall.
        """
        tokens = self.encode(text, add_special_tokens=False)
        words = len(text.split())
        return len(tokens) / words if words > 0 else 0.0

    def tokenize(self, text: str) -> List[str]:
        """Return the list of token strings (useful for debugging)."""
        return self._tok.encode(text).tokens

    # ── PyTorch / tensor helpers ──────────────────────────────────────────────

    def batch_to_tensors(self, texts: List[str], add_special_tokens: bool = True,
                         max_length: Optional[int] = None):
        """
        Convenience: returns (input_ids, attention_mask) as torch.Tensors.
        Requires torch to be installed.

        Example:
            input_ids, attention_mask = tok.batch_to_tensors(texts, max_length=512)
            output = model(input_ids=input_ids, attention_mask=attention_mask)
        """
        try:
            import torch
        except ImportError:
            raise ImportError("torch is required for batch_to_tensors(). "
                              "Use encode_batch() + get_attention_mask() instead.")
        batch_ids = self.encode_batch(texts, add_special_tokens=add_special_tokens,
                                      max_length=max_length, pad_to_max=True)
        input_ids = torch.tensor(batch_ids, dtype=torch.long)
        attention_mask = torch.tensor(
            [[0 if t == PAD_TOKEN_ID else 1 for t in row] for row in batch_ids],
            dtype=torch.long,
        )
        return input_ids, attention_mask

    def __repr__(self):
        return (f"SparrowTokenizer(vocab_size={self.vocab_size:,}, "
                f"pad={PAD_TOKEN_ID}, eos={EOS_TOKEN_ID}, bos={BOS_TOKEN_ID})")


# ── Singleton ─────────────────────────────────────────────────────────────────

_default: Optional[SparrowTokenizer] = None


def get_tokenizer(tokenizer_path: Optional[str] = None) -> SparrowTokenizer:
    """
    Return the process-level singleton SparrowTokenizer.
    Thread-safe for inference; for multi-process training create one per worker.
    """
    global _default
    if _default is None:
        _default = SparrowTokenizer(tokenizer_path)
    return _default
