# =========================================================
# STEP 10 — ELITE RANK AVERAGING SYSTEM
# =========================================================

# =========================
# IMPORTS
# =========================
import pandas as pd
import numpy as np

from scipy.stats import rankdata

print("=" * 60)
print("LOADING SUBMISSIONS")
print("=" * 60)

# =========================================================
# LOAD SUBMISSIONS
# =========================================================

step6 = pd.read_csv(
    "submissions/submission_step6_true_oof.csv"
)

step7 = pd.read_csv(
    "submissions/submission_step7_optuna.csv"
)

step9 = pd.read_csv(
    "submissions/submission_step9_elite_oof.csv"
)

print("Loaded:")
print("Step6:", step6.shape)
print("Step7:", step7.shape)
print("Step9:", step9.shape)

# =========================================================
# CREATE RANKS
# =========================================================

step6_rank = rankdata(
    step6["demand"]
)

step7_rank = rankdata(
    step7["demand"]
)

step9_rank = rankdata(
    step9["demand"]
)

# =========================================================
# NORMALIZE RANKS
# =========================================================

step6_rank = step6_rank / step6_rank.max()
step7_rank = step7_rank / step7_rank.max()
step9_rank = step9_rank / step9_rank.max()

# =========================================================
# BLEND CONFIGURATIONS
# =========================================================

blend_configs = {

    # Heavy Step9
    "rank_blend_a": (
        0.2,
        0.1,
        0.7
    ),

    # Balanced
    "rank_blend_b": (
        0.25,
        0.15,
        0.60
    ),

    # Conservative
    "rank_blend_c": (
        0.33,
        0.17,
        0.50
    ),

    # Very strong Step9
    "rank_blend_d": (
        0.1,
        0.05,
        0.85
    )
}

# =========================================================
# GENERATE BLENDS
# =========================================================

print("\nGenerating elite rank blends...")

for blend_name, weights in blend_configs.items():

    w6, w7, w9 = weights

    blended_rank = (
        w6 * step6_rank
        + w7 * step7_rank
        + w9 * step9_rank
    )

    # =====================================================
    # CONVERT BACK TO PREDICTION SCALE
    # =====================================================

    # Use Step9 scale as anchor
    sorted_step9 = np.sort(
        step9["demand"]
    )

    blended_order = np.argsort(
        blended_rank
    )

    final_preds = np.zeros(
        len(blended_rank)
    )

    final_preds[blended_order] = sorted_step9

    # =====================================================
    # CREATE SUBMISSION
    # =====================================================

    submission = pd.DataFrame({
        "Index": step9["Index"],
        "demand": final_preds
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
print("STEP 10 COMPLETE")
print("=" * 60)

print("""
SUBMIT THESE IN ORDER:

1. submissions/rank_blend_d.csv
2. submissions/rank_blend_a.csv
3. submissions/rank_blend_b.csv
4. submissions/rank_blend_c.csv

Track all leaderboard scores carefully.
""")