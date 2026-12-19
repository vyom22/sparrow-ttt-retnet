"""
One-time script: converts checkpoint_1000.npz (old format, saved by running train.py)
to checkpoints/latest.npz + checkpoints/best.npz (new format).
Run AFTER the running process saves checkpoint_1000.npz at step 1000.
"""
import mlx.core as mx
import os, json, shutil

OLD_FILE = "checkpoint_1000.npz"
CKPT_DIR = "checkpoints"

if not os.path.exists(OLD_FILE):
    print(f"ERROR: {OLD_FILE} not found yet — wait for step 1000 to complete")
    exit(1)

os.makedirs(CKPT_DIR, exist_ok=True)

# Copy to both latest and best
for tag in ("latest", "best"):
    dest = os.path.join(CKPT_DIR, f"{tag}.npz")
    shutil.copy2(OLD_FILE, dest)
    meta = {"step": 1000, "val_loss": 999.0}  # val_loss unknown from old format
    with open(os.path.join(CKPT_DIR, f"{tag}.json"), "w") as f:
        json.dump(meta, f)
    print(f"  Written {dest}")

print("Done. Now run:  python train.py --resume")
print("Note: val_loss in meta is placeholder (999.0). Best checkpoint will update correctly from step 1000 onward.")
