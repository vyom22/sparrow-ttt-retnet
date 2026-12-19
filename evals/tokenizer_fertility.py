"""
Tokenizer efficiency on FLORES-200 devtest (1,012 parallel sentences per language).

    curl -LO https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz   # 25.6 MB
    tar xzf flores200_dataset.tar.gz -C data/
    python evals/tokenizer_fertility.py --flores data/flores200_dataset/devtest \
        --out results/tokenizer_fertility_flores200.json

Per language: total tokens, tokens per whitespace word (fertility), and the fraction of
sentences that decode back to exactly the original text (lossless round trip). FLORES is
parallel (the same sentences translated into every language), so token totals are
comparable across languages too. Also checks an exact round trip on a Python source file.

Compared: Sparrow-64k (this repo), GPT-2 / cl100k_base / o200k_base (tiktoken),
Sarvam-1 and Qwen2.5 (Hugging Face).
"""
import argparse
import json
import os

import tiktoken
from tokenizers import Tokenizer

from common import REPO

LANGS = ["eng_Latn", "hin_Deva", "mar_Deva", "ben_Beng", "tam_Taml", "tel_Telu"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flores", required=True, help="path to flores200_dataset/devtest")
    ap.add_argument("--tokenizer", default=os.path.join(REPO, "tokenizer", "sparrow_64k", "tokenizer.json"))
    ap.add_argument("--code_file", default=os.path.join(REPO, "sparrow", "retention.py"))
    ap.add_argument("--skip_hf", action="store_true", help="skip Sarvam-1 / Qwen2.5 (needs transformers + download)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    sp = Tokenizer.from_file(args.tokenizer)
    toks = {"Sparrow-64k": (lambda s: sp.encode(s, add_special_tokens=False).ids,
                            lambda ids: sp.decode(ids))}
    for name in ["gpt2", "cl100k_base", "o200k_base"]:
        e = tiktoken.get_encoding(name)
        toks[name] = (lambda s, e=e: e.encode(s, disallowed_special=()), lambda ids, e=e: e.decode(ids))
    if not args.skip_hf:
        from transformers import AutoTokenizer
        for rid, name in [("sarvamai/sarvam-1", "Sarvam-1"), ("Qwen/Qwen2.5-0.5B", "Qwen2.5")]:
            t = AutoTokenizer.from_pretrained(rid)
            toks[name] = (lambda s, t=t: t.encode(s, add_special_tokens=False),
                          lambda ids, t=t: t.decode(ids, skip_special_tokens=True))

    data = {lang: open(os.path.join(args.flores, f"{lang}.devtest"), encoding="utf-8").read().splitlines()
            for lang in LANGS}
    code = open(args.code_file, encoding="utf-8").read()
    res = {}
    for tname, (enc, dec) in toks.items():
        res[tname] = {}
        for lang, sents in data.items():
            n_tok = sum(len(enc(s)) for s in sents)
            n_words = sum(len(s.split()) for s in sents)
            lossless = sum(dec(enc(s)) == s for s in sents) / len(sents)
            res[tname][lang] = {"tokens": n_tok, "fertility": round(n_tok / n_words, 3),
                                "lossless": round(lossless, 4)}
        res[tname]["code_roundtrip_exact"] = dec(enc(code)) == code
        res[tname]["code_tokens"] = len(enc(code))

    print("Tokens per word on FLORES-200 devtest (lower = more efficient); [lossless round-trip %]")
    print(f"{'tokenizer':12s} " + " ".join(f"{lang:>15s}" for lang in LANGS) + "   code exact?")
    for tname, r in res.items():
        cells = " ".join(f"{r[lang]['fertility']:7.2f} [{r[lang]['lossless'] * 100:5.1f}]" for lang in LANGS)
        print(f"{tname:12s} {cells}   {r['code_roundtrip_exact']} ({r['code_tokens']} tok)")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
