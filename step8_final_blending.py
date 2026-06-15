# =========================================================
# STEP 8 — FINAL ELITE BLENDING
# =========================================================

# =========================
# IMPORTS
# =========================
import pandas as pd
import numpy as np

print("=" * 60)
print("LOADING SUBMISSIONS")
print("=" * 60)

# =========================================================
# LOAD SUBMISSIONS
# =========================================================

step5 = pd.read_csv(
    "submissions/submission_step5_weighted_blend.csv"
)

step6 = pd.read_csv(
    "submissions/submission_step6_true_oof.csv"
)

step7 = pd.read_csv(
    "submissions/submission_step7_optuna.csv"
)

print("Loaded:")
print("Step5:", step5.shape)
print("Step6:", step6.shape)
print("Step7:", step7.shape)

# =========================================================
# BLEND CONFIGS
# =========================================================

blend_configs = {

    # Stable OOF-heavy
    "blend_a": (
        0.2,
        0.6,
        0.2
    ),

    # Strongest Step6-focused
    "blend_b": (
        0.1,
        0.8,
        0.1
    ),

    # Balanced
    "blend_c": (
        0.33,
        0.34,
        0.33
    ),

    # Conservative
    "blend_d": (
        0.15,
        0.7,
        0.15
    )
}

# =========================================================
# CREATE ALL BLENDS
# =========================================================
print("\nCreating blended submissions...")

for blend_name, weights in blend_configs.items():

    w1, w2, w3 = weights

    blended_preds = (
        w1 * step5["demand"]
        + w2 * step6["demand"]
        + w3 * step7["demand"]
    )

    blended_preds = np.clip(
        blended_preds,
        0,
        None
    )

    submission = pd.DataFrame({
        "Index": step6["Index"],
        "demand": blended_preds
    })

    save_path = (
        f"submissions/{blend_name}.csv"
    )

    submission.to_csv(
        save_path,
        index=False
    )

    print(f"\nSaved: {save_path}")
    print(f"Weights: {weights}")

print("\n" + "=" * 60)
print("STEP 8 COMPLETE")
print("=" * 60)

print("""
NOW SUBMIT THESE FILES ONE-BY-ONE:

1. submissions/blend_a.csv
2. submissions/blend_b.csv
3. submissions/blend_c.csv
4. submissions/blend_d.csv

Track which performs best.
""")