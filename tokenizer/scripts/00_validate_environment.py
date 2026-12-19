"""
Step 0: Validate that all dependencies are installed and CUDA/MPS is available.
Run this first. If it passes, proceed to Step 1.
"""
import sys
import importlib

REQUIRED = [
    ("tokenizers", "0.19.0"),
    ("transformers", "4.40.0"),
    ("tiktoken", "0.6.0"),
    ("datasets", "2.19.0"),
    ("numpy", "1.26.0"),
    ("tqdm", "4.66.0"),
    ("pandas", "2.2.0"),
]

print("=" * 60)
print("Sparrow Tokenizer — Environment Validation")
print("=" * 60)

all_ok = True
for package, min_version in REQUIRED:
    try:
        mod = importlib.import_module(package)
        version = getattr(mod, "__version__", "unknown")
        print(f"  ✅ {package:20s} {version}")
    except ImportError:
        print(f"  ❌ {package:20s} NOT INSTALLED")
        all_ok = False

# Verify UnicodeScripts is available (added in tokenizers 0.13+)
try:
    from tokenizers.pre_tokenizers import UnicodeScripts
    print(f"  ✅ {'UnicodeScripts':20s} available")
except ImportError:
    print(f"  ❌ {'UnicodeScripts':20s} NOT available — upgrade tokenizers library")
    all_ok = False

# Check for GPU acceleration
print()
print("Hardware acceleration:")
try:
    import torch
    if torch.cuda.is_available():
        print(f"  ✅ CUDA available: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print(f"  ✅ Apple MPS available (M1/M2/M3 GPU acceleration)")
    else:
        print(f"  ℹ️  No GPU — training will use CPU (slower but functional)")
except ImportError:
    print(f"  ℹ️  torch not installed — tokenizers uses Rust backend (no GPU needed for BPE)")

print()
if all_ok:
    print("✅ Environment is ready. Proceed to Step 1.")
else:
    print("❌ Fix the above issues before proceeding.")
    print("   Run: pip install -r requirements.txt")
    sys.exit(1)
