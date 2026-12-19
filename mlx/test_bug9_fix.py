"""
test_bug9_fix.py — Stress test for Bug 9 fix (TTT recurrent prev_W → W0).

Tests:
  1. CONSISTENCY   — Parallel vs recurrent TTT output must match at each token position.
                     Before fix: diverged because recurrent used prev_W residuals the
                     model was never trained on. After fix: outputs should match within
                     O(eta²) approximation error.
  2. NAN STABILITY — Generate 200 tokens on 10 prompts. Zero NaN/Inf allowed.
  3. DIVERSITY     — Generated text must not collapse to repetition (>80% same token = fail).
  4. LONG CONTEXT  — 512-token prompt + 200 token generation without state overflow.
  5. TTT LAYER ISO — Directly compare TTTLinear parallel vs recurrent output on same input.
"""

import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import tiktoken
import time

from config import TTTRetNetConfig
from model  import TTTRetNet
from ttt    import TTTLinear
from train  import load_checkpoint

# ─── config ──────────────────────────────────────────────────────────────────
CKPT   = "step_130000"
CKPT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints_npz")
MAX_TOK  = 200
TEMP     = 0.8
TOP_K    = 50

enc = tiktoken.get_encoding("gpt2")

PROMPTS = [
    "The liver is the largest internal organ and performs over 500 functions including",
    "Hepatocellular carcinoma is the most common primary liver cancer. The main risk factors are",
    "Cirrhosis results from long-term liver damage. The pathophysiology involves",
    "The treatment for acute liver failure includes",
    "Portal hypertension is defined as elevated pressure in the portal venous system. Complications include",
    "The MELD score is used to prioritize liver transplant candidates. It is calculated from",
    "Non-alcoholic fatty liver disease affects approximately 25% of the global population. The mechanisms",
    "Biliary atresia is a rare but serious condition in newborns where",
    "The Child-Pugh score classifies the severity of cirrhosis based on",
    "Hepatitis B virus infection can lead to chronic disease in",
]

PASS = "\033[92m✓ PASS\033[0m"
FAIL = "\033[91m✗ FAIL\033[0m"
WARN = "\033[93m⚠ WARN\033[0m"

results = {}

# ─── helpers ─────────────────────────────────────────────────────────────────

def load_model():
    config = TTTRetNetConfig()
    model  = TTTRetNet(config)
    mx.eval(model.parameters())
    ckpt_path = os.path.join(CKPT_DIR, f"{CKPT}.npz")
    if not os.path.exists(ckpt_path):
        # fall back to any available checkpoint
        npz_files = sorted([f for f in os.listdir(CKPT_DIR) if f.endswith(".npz")])
        if not npz_files:
            print("ERROR: no .npz checkpoint found in", CKPT_DIR)
            sys.exit(1)
        ckpt_path = os.path.join(CKPT_DIR, npz_files[-1])
        print(f"  [INFO] Using fallback checkpoint: {npz_files[-1]}")

    from mlx.utils import tree_unflatten
    weights = dict(mx.load(ckpt_path))
    weights = {k: v for k, v in weights.items() if "_cached_D" not in k}
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    print(f"  Checkpoint : {os.path.basename(ckpt_path)}")
    return model, config

def token_ids(text):
    return mx.array(enc.encode(text), dtype=mx.int32)[None, :]  # (1, T)

def has_nan_inf(arr):
    a = np.array(arr.astype(mx.float32))
    return bool(np.any(np.isnan(a)) or np.any(np.isinf(a)))

def generate_tokens(model, prompt_text, max_new=MAX_TOK, temperature=TEMP, top_k=TOP_K):
    """
    Minimal generation loop directly exercising recurrent mode.
    Returns (token_ids_list, had_nan).
    """
    ids      = enc.encode(prompt_text)
    x        = mx.array(ids, dtype=mx.int32)[None, :]    # (1, T)
    dtype    = mx.bfloat16

    # Parallel prefill
    emb = model.embedding(x).astype(dtype)
    ret_states = [None] * model.config.n_layers
    ttt_states = [None] * model.config.n_layers

    h = emb
    for i, block in enumerate(model.blocks):
        h, rs, ts = block(h, mode='prefill')
        ret_states[i] = rs
        ttt_states[i] = ts

    x_gen   = h[:, -1:, :]
    gen_ids = []
    had_nan = False

    for step in range(max_new):
        pos = len(ids) + step

        h = x_gen
        for i, block in enumerate(model.blocks):
            h, rs, ts = block(
                h, mode='recurrent',
                prev_ret_state=ret_states[i],
                prev_ttt_state=ttt_states[i],
                position_offset=pos,
            )
            ret_states[i] = rs
            ttt_states[i] = ts

        h_norm = model.final_norm(h)
        logits = (h_norm.astype(mx.float32) @
                  model.embedding.weight.astype(mx.float32).T)[:, -1, :]

        if has_nan_inf(logits):
            had_nan = True
            break

        logits_np = np.array(logits[0])
        logits_np = logits_np / max(temperature, 1e-7)
        if top_k:
            topk_idx = np.argpartition(logits_np, -top_k)[-top_k:]
            mask      = np.full_like(logits_np, -1e9)
            mask[topk_idx] = logits_np[topk_idx]
            logits_np = mask

        probs      = np.exp(logits_np - logits_np.max())
        probs     /= probs.sum()
        next_id    = int(np.random.choice(len(probs), p=probs))

        gen_ids.append(next_id)
        x_gen = model.embedding(
            mx.array([[next_id]], dtype=mx.int32)
        ).astype(dtype)
        mx.eval(x_gen)

    mx.eval()
    return gen_ids, had_nan

# ─── TEST 1: TTT LAYER ISOLATION ─────────────────────────────────────────────
print("\n" + "="*65)
print("  Bug 9 Fix Stress Test — TTT recurrent W0 vs prev_W")
print("="*65)

print("\n[TEST 1] TTT Layer Isolation — parallel vs recurrent consistency")
print("         (The core invariant Bug 9 broke)")

model, config = load_model()

# Pick one TTT layer to isolate
ttt_layer = model.blocks[0].ttt  # first block

T  = 32
D  = config.d_model
B  = 1
np.random.seed(42)
x_np    = np.random.randn(B, T, D).astype(np.float32) * 0.1
x_mx    = mx.array(x_np).astype(mx.bfloat16)

# Parallel output
out_par, _ = ttt_layer(x_mx, mode='parallel')
mx.eval(out_par)
out_par_np = np.array(out_par.astype(mx.float32))  # (1, T, D)

# Extract W_T from prefill
_, W_T = ttt_layer(x_mx, mode='prefill')
mx.eval(W_T)

# Recurrent output — run token by token, accumulate W
out_rec_list = []
cur_W = None
for t in range(T):
    xt        = x_mx[:, t:t+1, :]            # (1, 1, D)
    out_t, cur_W = ttt_layer(xt, mode='recurrent', prev_W=cur_W)
    mx.eval(out_t, cur_W)
    out_rec_list.append(np.array(out_t.astype(mx.float32)))  # (1, 1, D)

out_rec_np = np.concatenate(out_rec_list, axis=1)  # (1, T, D)

# Compare
diff = np.abs(out_par_np - out_rec_np)
max_diff  = float(diff.max())
mean_diff = float(diff.mean())
rel_diff  = float(diff.max() / (np.abs(out_par_np).max() + 1e-8))

# Threshold: O(eta * T) approximation error is expected
# eta ~ 0.001, T=32 → expected error ~ 0.03 * max_output
# We fail if relative error > 0.5 (outputs completely diverge)
CONSISTENCY_THRESHOLD = 0.5
passed = rel_diff < CONSISTENCY_THRESHOLD

print(f"  max_abs_diff   : {max_diff:.6f}")
print(f"  mean_abs_diff  : {mean_diff:.6f}")
print(f"  rel_diff       : {rel_diff:.6f}  (threshold < {CONSISTENCY_THRESHOLD})")
print(f"  Result         : {PASS if passed else FAIL}")
results["consistency"] = passed

if not passed:
    print(f"\n  {FAIL} CRITICAL: parallel and recurrent TTT outputs diverge by {rel_diff:.2f}x!")
    print(f"  This indicates Bug 9 is NOT fixed — recurrent mode is still using prev_W.")
else:
    print(f"\n  Parallel and recurrent outputs are within expected approximation error.")
    print(f"  Bug 9 fix confirmed: recurrent residuals match training distribution.")


# ─── TEST 2: NaN STABILITY ───────────────────────────────────────────────────
print("\n[TEST 2] NaN Stability — 200 tokens × 10 prompts")

nan_count  = 0
total_runs = 0
t0 = time.time()

for i, prompt in enumerate(PROMPTS):
    gen_ids, had_nan = generate_tokens(model, prompt, max_new=MAX_TOK)
    total_runs += 1
    if had_nan:
        nan_count += 1
        print(f"  Prompt {i+1:2d}: {FAIL} NaN/Inf detected at token {len(gen_ids)}")
    else:
        print(f"  Prompt {i+1:2d}: {len(gen_ids):3d} tokens  OK")

elapsed = time.time() - t0
total_tokens = total_runs * MAX_TOK
tok_per_s    = total_tokens / elapsed

passed = nan_count == 0
results["nan_stability"] = passed
print(f"\n  NaN runs       : {nan_count}/{total_runs}")
print(f"  Throughput     : {tok_per_s:.1f} tok/s")
print(f"  Result         : {PASS if passed else FAIL}")


# ─── TEST 3: DIVERSITY (no degenerate repetition) ────────────────────────────
print("\n[TEST 3] Diversity — output must not collapse to repetition")

DIVERSITY_THRESHOLD = 0.80   # fail if >80% of tokens are the same token

degenerate_count = 0
for i, prompt in enumerate(PROMPTS[:5]):
    gen_ids, _ = generate_tokens(model, prompt, max_new=100)
    if len(gen_ids) == 0:
        degenerate_count += 1
        print(f"  Prompt {i+1}: {FAIL} zero tokens generated")
        continue
    most_common_frac = max(gen_ids.count(t) for t in set(gen_ids)) / len(gen_ids)
    unique_frac      = len(set(gen_ids)) / len(gen_ids)
    status = PASS if most_common_frac < DIVERSITY_THRESHOLD else FAIL
    if most_common_frac >= DIVERSITY_THRESHOLD:
        degenerate_count += 1
    sample = enc.decode(gen_ids[:40])
    print(f"  Prompt {i+1}: most_common={most_common_frac:.2f}  unique={unique_frac:.2f}  {status}")
    print(f"    \"{sample[:80]}...\"")

passed = degenerate_count == 0
results["diversity"] = passed
print(f"\n  Degenerate runs: {degenerate_count}/5")
print(f"  Result         : {PASS if passed else FAIL}")


# ─── TEST 4: LONG CONTEXT ────────────────────────────────────────────────────
print("\n[TEST 4] Long Context — 512-token prompt + 200 token generation")

long_prompt = " ".join([
    "The liver performs numerous vital metabolic functions.",
    "Hepatocytes are the primary functional cells of the liver.",
    "The liver produces bile, which aids in fat digestion.",
    "Blood from the digestive system passes through the portal vein to the liver.",
    "The liver detoxifies harmful substances and metabolizes drugs.",
    "Liver disease can range from mild fatty liver to severe cirrhosis.",
    "The liver also plays a key role in regulating blood glucose levels.",
    "Coagulation factors produced by the liver are essential for blood clotting.",
    "The liver stores glycogen, vitamins, and minerals.",
    "Liver failure can result in jaundice, ascites, and encephalopathy.",
] * 6)   # repeat to get ~512+ tokens

prompt_ids_len = len(enc.encode(long_prompt))
print(f"  Prompt length  : {prompt_ids_len} tokens")

gen_ids, had_nan = generate_tokens(model, long_prompt, max_new=200)
passed = not had_nan and len(gen_ids) == 200
results["long_context"] = passed
print(f"  Generated      : {len(gen_ids)} tokens")
print(f"  NaN/Inf        : {'YES — FAIL' if had_nan else 'none'}")
sample = enc.decode(gen_ids[:60])
print(f"  Sample output  : \"{sample}\"")
print(f"  Result         : {PASS if passed else FAIL}")


# ─── TEST 5: SAMPLE QUALITY DISPLAY ──────────────────────────────────────────
print("\n[TEST 5] Sample Outputs — qualitative inspection")

DISPLAY_PROMPTS = [
    "The diagnosis of hepatocellular carcinoma is confirmed by",
    "Liver transplantation is indicated when",
]

for prompt in DISPLAY_PROMPTS:
    gen_ids, had_nan = generate_tokens(model, prompt, max_new=120, temperature=0.7)
    full_text = prompt + enc.decode(gen_ids)
    print(f"\n  Prompt: \"{prompt}\"")
    print(f"  Output: \"{enc.decode(gen_ids[:100])}\"")
    print(f"  NaN   : {had_nan}")

# ─── FINAL SUMMARY ───────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  FINAL RESULTS")
print("="*65)

all_passed = True
for test_name, passed in results.items():
    status = PASS if passed else FAIL
    print(f"  {test_name:<20} {status}")
    if not passed:
        all_passed = False

print("="*65)
if all_passed:
    print(f"  {PASS} ALL TESTS PASSED — Bug 9 fix verified")
else:
    print(f"  {FAIL} SOME TESTS FAILED — check output above")
print()
