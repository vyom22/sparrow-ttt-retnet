"""Shared helpers for the evaluation scripts."""
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DEFAULT_WEIGHTS = os.path.join(REPO, "weights", "sparrow-154m-base.safetensors")


def wikitext103_test_text(cache_path: str = os.path.join(REPO, "data", "wikitext103_test.txt")) -> str:
    """WikiText-103 (raw) test split joined into one string, cached locally."""
    if os.path.exists(cache_path):
        return open(cache_path, encoding="utf-8").read()
    from datasets import load_dataset
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    except Exception:
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
    text = "".join(ds["text"])
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(text)
    return text
