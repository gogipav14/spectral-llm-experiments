"""
Spectral Sweep: Final Validation Attempt
=========================================

Tests:
1. Larger model: all-mpnet-base-v2 (768-D, deeper semantic understanding)
2. Multiple transforms: WHT, DCT, DFT
3. Relational geometry: Isometry/cluster coherence

If ANY shows >5% delta: Signal found, proceed with that approach
If ALL fail: Pivot to Option 4 (Domain Governance)
"""

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from scipy.fftpack import dct
from scipy.linalg import hadamard
import pandas as pd

# --- CONFIGURATION ---
# We test the larger, more powerful model (Option 3)
MODEL_NAME = 'all-mpnet-base-v2'
DIM = 512  # Power of 2 close to 768 (MPNet dim)

# --- 1. DATA (NATURAL LOGIC) ---
pairs = [
    ("The sun is hot.", "The sun is frozen."),
    ("Water is wet.", "Water is dry."),
    ("Humans are mortal.", "Humans are immortal."),
    ("Time moves forward.", "Time moves backward."),
    ("A triangle has three sides.", "A triangle has four sides."),
    ("Fire causes heat.", "Fire causes cold."),
    ("Gravity pulls things down.", "Gravity pushes things up."),
    ("Snow is cold.", "Snow is hot."),
    ("Birds can fly.", "Birds are made of stone."),
    ("Fish live in water.", "Fish live in fire."),
    ("The sky is blue.", "The sky is orange."),
    ("Ice is cold.", "Ice is burning."),
    ("Trees grow from seeds.", "Trees grow from concrete."),
    ("The moon orbits Earth.", "The moon orbits Mars."),
    ("Mammals breathe air.", "Mammals breathe underwater."),
]
truth_sentences = [p[0] for p in pairs]
false_sentences = [p[1] for p in pairs]

# --- 2. TRANSFORMS (Option 2) ---
def get_wht_spectrum(v):
    """Walsh-Hadamard"""
    H = hadamard(len(v))
    return np.dot(H, v)

def get_dct_spectrum(v):
    """Discrete Cosine Transform (Type II)"""
    return dct(v, type=2, norm='ortho')

def get_fft_spectrum(v):
    """Fourier Magnitude"""
    return np.abs(np.fft.rfft(v))

def calculate_gini(array):
    """Sparsity Metric"""
    array = np.abs(array) + 1e-9
    array = np.sort(array)
    index = np.arange(1, array.shape[0] + 1)
    n = array.shape[0]
    return ((2 * np.sum(index * array)) / (n * np.sum(array))) - ((n + 1) / n)

# --- 3. EXECUTION ---
print("=" * 70)
print("SPECTRAL SWEEP: FINAL VALIDATION ATTEMPT")
print("=" * 70)
print(f"\nModel: {MODEL_NAME} (768-D)")
print(f"Truncated to: {DIM}-D for transform compatibility")
print(f"Pairs tested: {len(pairs)}")

print(f"\nLoading {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME)

print(f"Encoding {len(truth_sentences)} pairs...")
# Encode
truth_embs_full = model.encode(truth_sentences)
false_embs_full = model.encode(false_sentences)

print(f"✓ Truth embeddings: {truth_embs_full.shape}")
print(f"✓ False embeddings: {false_embs_full.shape}")

# Truncate to DIM (512) for apples-to-apples comparison
truth_embs = truth_embs_full[:, :DIM]
false_embs = false_embs_full[:, :DIM]

print(f"✓ Truncated to: ({len(truth_embs)}, {DIM})")

results = []

transforms = {
    "WHT": get_wht_spectrum,
    "DCT": get_dct_spectrum,
    "DFT": get_fft_spectrum
}

print("\n" + "-" * 70)
print("RUNNING SPECTRAL SWEEP (WHT, DCT, DFT)")
print("-" * 70)

for t_name, t_func in transforms.items():
    print(f"\nTesting {t_name}...")
    t_gini_sum = 0
    f_gini_sum = 0

    for i in range(len(truth_sentences)):
        t_spec = t_func(truth_embs[i])
        f_spec = t_func(false_embs[i])

        t_gini = calculate_gini(t_spec)
        f_gini = calculate_gini(f_spec)

        t_gini_sum += t_gini
        f_gini_sum += f_gini

    avg_t = t_gini_sum / len(truth_sentences)
    avg_f = f_gini_sum / len(truth_sentences)
    delta = ((avg_t - avg_f) / avg_f) * 100

    status = "✅ SIGNAL FOUND" if delta > 5.0 else ("⚠ WEAK SIGNAL" if delta > 2.0 else "❌ NO SIGNAL")

    results.append({
        "Transform": t_name,
        "Truth Gini": f"{avg_t:.4f}",
        "False Gini": f"{avg_f:.4f}",
        "Delta (%)": f"{delta:+.2f}",
        "Status": status
    })

    print(f"  Truth Gini: {avg_t:.4f}")
    print(f"  False Gini: {avg_f:.4f}")
    print(f"  Delta: {delta:+.2f}%")
    print(f"  {status}")

# --- 4. REPORT ---
print("\n" + "=" * 70)
print("SPECTRAL SWEEP RESULTS")
print("=" * 70)
df = pd.DataFrame(results)
print("\n" + df.to_string(index=False))

# --- 5. BONUS: RELATIONAL CHECK (Isometry) ---
print("\n" + "=" * 70)
print("BONUS: RELATIONAL GEOMETRY (Option 1 - Isometry)")
print("=" * 70)
print("\nHypothesis: Truths cluster together, Falsehoods scatter")

# Check if Truths are closer to a "generic truth center" than Falsehoods
from sklearn.metrics.pairwise import cosine_similarity

# Compute cluster centers
truth_center = np.mean(truth_embs, axis=0)
false_center = np.mean(false_embs, axis=0)

# Measure cohesion (average similarity to own cluster center)
sim_t = np.mean([cosine_similarity([e], [truth_center])[0][0] for e in truth_embs])
sim_f = np.mean([cosine_similarity([e], [false_center])[0][0] for e in false_embs])
rel_delta = ((sim_t - sim_f) / sim_f) * 100

# Measure separation (similarity between cluster centers)
center_separation = cosine_similarity([truth_center], [false_center])[0][0]

print(f"\nTruth Cluster Cohesion (avg similarity to truth center): {sim_t:.4f}")
print(f"Falsehood Cluster Cohesion (avg similarity to false center): {sim_f:.4f}")
print(f"Cohesion Delta: {rel_delta:+.2f}%")
print(f"Cluster Separation (truth vs false centers): {center_separation:.4f}")

if rel_delta > 5.0:
    print("\n✅ RELATIONAL GEOMETRY DETECTED!")
    print("   → Truths DO cluster more tightly than falsehoods")
    print("   → Truth is RELATIONAL (isometry), not SPECTRAL")
    print("   → Pivot to Option 1: Mutual Information / Isometry metrics")
elif rel_delta > 2.0:
    print("\n⚠ WEAK RELATIONAL SIGNAL")
    print("   → Some clustering tendency exists")
    print("   → May need larger dataset or different metric")
else:
    print("\n❌ NO RELATIONAL GEOMETRY")
    print("   → Truths and falsehoods cluster similarly")

# --- 6. FINAL VERDICT ---
print("\n" + "=" * 70)
print("FINAL VERDICT")
print("=" * 70)

# Check if ANY test passed
any_spectral = any("SIGNAL FOUND" in r["Status"] for r in results)
any_weak_spectral = any("WEAK SIGNAL" in r["Status"] for r in results)
relational_strong = rel_delta > 5.0
relational_weak = rel_delta > 2.0

if any_spectral or relational_strong:
    print("\n✅ SUCCESS: Signal found in at least one test!")
    print("\nNext steps:")
    if any_spectral:
        winning_transform = [r for r in results if "SIGNAL FOUND" in r["Status"]][0]
        print(f"  1. Use {winning_transform['Transform']} transform for spectral analysis")
        print(f"  2. Proceed to Phase 1: Eigenspace analysis with {winning_transform['Transform']}")
        print(f"  3. Update steering loss to use {winning_transform['Transform']} instead of WHT")
    if relational_strong:
        print(f"  1. Pivot to Option 1: Isometry/Mutual Information metrics")
        print(f"  2. Test pairwise distances instead of spectral transforms")
        print(f"  3. Build graph-based coherence measures")
elif any_weak_spectral or relational_weak:
    print("\n⚠ MARGINAL: Weak signals detected")
    print("\nRecommendations:")
    print("  1. Increase sample size (100+ pairs)")
    print("  2. Test with domain-specific data (logic puzzles, physics facts)")
    print("  3. Try fine-tuned models (RoBERTa-MNLI, DeBERTa-v3)")
    print("  4. If still weak → Pivot to Option 4 (Domain Governance)")
else:
    print("\n❌ FAILURE: No signal in any test")
    print("\nCritical conclusion:")
    print("  → Truth geometry does NOT exist in pre-trained semantic embeddings")
    print("  → Neither spectral (WHT/DCT/DFT) nor relational (isometry)")
    print("\nRECOMMENDED ACTION:")
    print("  ✓ PIVOT TO OPTION 4: Domain Governance (not Truth Detection)")
    print("  ✓ Reinterpret eigenspaces as SEMANTIC DOMAINS (logic, time, causality)")
    print("  ✓ WHT steering preserved eigenspace volume (V > 1e-6)")
    print("  ✓ Architecture still valuable for knowledge organization")
    print("\nNext immediate step:")
    print("  → Run Phase 1: Eigenspace health analysis (volumetric intelligence)")
    print("  → Test domain separation (logic vs time vs causality)")
    print("  → Proceed with deterministic routing for domain experts")

print("=" * 70)

# Save results
import json
output = {
    "model": MODEL_NAME,
    "dimension": DIM,
    "spectral_results": results,
    "relational_cohesion_truth": float(sim_t),
    "relational_cohesion_false": float(sim_f),
    "relational_delta_pct": float(rel_delta),
    "cluster_separation": float(center_separation),
    "verdict": "SUCCESS" if (any_spectral or relational_strong) else ("MARGINAL" if (any_weak_spectral or relational_weak) else "FAILURE")
}

with open('./v5/results_spectral_sweep.json', 'w') as f:
    json.dump(output, f, indent=2)

print("\n✓ Results saved to: v5/results_spectral_sweep.json")
