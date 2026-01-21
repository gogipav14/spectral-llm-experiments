"""
Hypothesis V3: Natural Language Concept Coherence
===================================================

Core Question: Does concept coherence create SPARSE WHT spectra in semantic space?

Truth in an LLM isn't just about logical operators; it's about **Concept coherence**.
- "The sun is hot" should be a resonant, clean signal (alignment with world model)
- "The sun is ice" should be dissonant noise (conflict with world model)

If "Truth as Geometry" holds, this dissonance should appear as spectral density.

Test:
1. Paired natural language statements (truth + direct contradiction)
2. Encode with SentenceTransformer (pre-trained semantic model)
3. Apply WHT to truncated embeddings
4. Measure Gini coefficient (sparsity)

Success Criterion: Truths have >5% higher sparsity than falsehoods
"""

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from scipy.linalg import hadamard
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# Add v5 to path for imports
sys.path.insert(0, './v5')
from banach_space_metrics import compute_gini_coefficient

# --- CONFIGURATION ---
MODEL_NAME = 'all-MiniLM-L6-v2'  # Small, dense, high-performance semantic model
DIM = 256  # Truncate embeddings to this power of 2 for WHT

# --- 1. DATASET: NATURAL LANGUAGE LOGIC ---
# We pair truths directly with their contradictions to control for sentence complexity.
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

# --- 2. CORE FUNCTIONS ---

def get_wht_spectrum(vector):
    """Applies Walsh-Hadamard Transform to a single vector."""
    # Truncate or Pad to DIM
    curr_len = len(vector)
    if curr_len >= DIM:
        v = vector[:DIM]
    else:
        v = np.pad(vector, (0, DIM - curr_len))

    # Apply WHT (Hadamard product)
    H = hadamard(DIM)
    spectrum = np.dot(H, v)
    return spectrum

def calculate_gini(array):
    """
    High Gini = High Sparsity (Few peaks, mostly zero)

    Uses the same formula as banach_space_metrics.compute_gini_coefficient
    but operates on a single 1D array.
    """
    array = np.abs(array) + 1e-9
    array = np.sort(array)
    index = np.arange(1, array.shape[0] + 1)
    n = array.shape[0]
    return ((2 * np.sum(index * array)) / (n * np.sum(array))) - ((n + 1) / n)

# --- 3. EXECUTION ---
def run_natural_language_validation():
    """
    Run Hypothesis V3: Natural Language Concept Coherence

    Returns:
        results: Dict with all metrics
    """
    print("=" * 70)
    print("HYPOTHESIS V3: NATURAL LANGUAGE CONCEPT COHERENCE")
    print("=" * 70)
    print(f"\nModel: {MODEL_NAME}")
    print(f"WHT Dimension: {DIM}")
    print(f"Number of pairs: {len(pairs)}")

    print(f"\nLoading {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    print("Encoding sentences...")
    truth_embs = model.encode(truth_sentences)
    false_embs = model.encode(false_sentences)

    print(f"✓ Truth embeddings: {truth_embs.shape}")
    print(f"✓ False embeddings: {false_embs.shape}")

    truth_ginis = []
    false_ginis = []

    print("\n" + "-" * 80)
    print("INDIVIDUAL RESULTS")
    print("-" * 80)
    print(f"{'TRUTH':<35} | {'FALSEHOOD':<35} | {'DELTA':<10}")
    print("-" * 80)

    for i in range(len(truth_sentences)):
        # Get Spectra
        t_spec = get_wht_spectrum(truth_embs[i])
        f_spec = get_wht_spectrum(false_embs[i])

        # Calculate Sparsity (Gini)
        t_gini = calculate_gini(t_spec)
        f_gini = calculate_gini(f_spec)

        truth_ginis.append(t_gini)
        false_ginis.append(f_gini)

        delta = t_gini - f_gini

        # Print comparison
        t_str = f"{truth_sentences[i][:30]:<30} ({t_gini:.3f})"
        f_str = f"{false_sentences[i][:30]:<30} ({f_gini:.3f})"
        print(f"{t_str} | {f_str} | {delta:+.4f}")

    # --- 4. SUMMARY ---
    avg_t = np.mean(truth_ginis)
    avg_f = np.mean(false_ginis)
    diff_abs = avg_t - avg_f
    diff_pct = (diff_abs / avg_f) * 100

    print("\n" + "=" * 70)
    print("FINAL VERDICT: NATURAL LOGIC GEOMETRY")
    print("=" * 70)
    print(f"Avg Truth Sparsity (Gini):     {avg_t:.4f}")
    print(f"Avg Falsehood Sparsity (Gini): {avg_f:.4f}")
    print(f"Absolute Difference:           {diff_abs:+.4f}")
    print(f"Relative Difference:           {diff_pct:+.2f}%")

    # Determine verdict
    if diff_pct > 5.0:
        verdict = "STRONG SUCCESS ✓"
        explanation = f"Truths are {diff_pct:.1f}% MORE sparse (>5% threshold)"
        interpretation = "✅ HYPOTHESIS SUPPORTED: Truths are structurally 'simpler' (more sparse) than falsehoods."
        next_steps = [
            "✓ Concept coherence creates geometric resonance",
            "✓ M₁ can detect contradictions via 'spectral smear'",
            "✓ Proceed to Phase 1: Eigenspace analysis"
        ]
    elif diff_pct > 2.0:
        verdict = "MARGINAL ⚠"
        explanation = f"Truths are {diff_pct:.1f}% MORE sparse (2-5% range)"
        interpretation = "⚠ HYPOTHESIS PARTIALLY SUPPORTED: Signal exists but weak."
        next_steps = [
            "Consider proceeding with caution",
            "Test on larger dataset",
            "May need enhanced semantic model"
        ]
    elif diff_pct > 0:
        verdict = "WEAK ⚠"
        explanation = f"Truths are only {diff_pct:.1f}% MORE sparse (<2%)"
        interpretation = "⚠ HYPOTHESIS WEAKLY SUPPORTED: Difference is marginal."
        next_steps = [
            "Signal too weak for reliable detection",
            "Consider alternative metrics",
            "Test Hypothesis V2 (formal logic)"
        ]
    else:
        verdict = "FAILURE ✗"
        explanation = f"Truths are {abs(diff_pct):.1f}% LESS sparse (hypothesis rejected)"
        interpretation = "❌ HYPOTHESIS REJECTED: Falsehoods are sparser or indistinguishable."
        next_steps = [
            "✗ Truth geometry doesn't exist in this semantic space",
            "✗ Must test Hypothesis V2 (formal logic)",
            "✗ If both fail → pivot to alternative metrics"
        ]

    print(f"\n{verdict}: {explanation}")
    print(f"\n{interpretation}")

    print("\n" + "-" * 70)
    print("NEXT STEPS:")
    print("-" * 70)
    for step in next_steps:
        print(f"  {step}")

    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    if diff_pct > 2.0:
        print("\nWhy this matters:")
        print("  'This is the only way your Mother Layer (M1) can work without")
        print("   memorizing every fact in the universe. It needs to detect the")
        print("   *smear* of contradiction, not the specific fact.'")
        print("\n  ✓ Truth = Constructive Interference (clean, sparse signal)")
        print("  ✓ Falsehood = Destructive Interference (spectral smear)")
    else:
        print("\nThis suggests:")
        print("  Pre-trained embeddings may not organize concepts by truth value")
        print("  Alternative approaches:")
        print("    1. Test Hypothesis V2 (formal propositional logic)")
        print("    2. Use different semantic model (BERT, GPT-2)")
        print("    3. Pivot to isometry/mutual information metrics")

    print("=" * 70)

    results = {
        'truth_ginis': truth_ginis,
        'false_ginis': false_ginis,
        'avg_truth_gini': avg_t,
        'avg_false_gini': avg_f,
        'absolute_difference': diff_abs,
        'relative_difference_pct': diff_pct,
        'verdict': verdict,
        'explanation': explanation,
        'pairs_tested': len(pairs)
    }

    return results


if __name__ == "__main__":
    results = run_natural_language_validation()

    # Save results
    import json
    output_path = './v5/results_hypothesis_v3.json'
    with open(output_path, 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        serializable_results = {
            k: (float(v) if isinstance(v, (np.floating, np.integer)) else
                [float(x) for x in v] if isinstance(v, list) else v)
            for k, v in results.items()
        }
        json.dump(serializable_results, f, indent=2)
    print(f"\n✓ Results saved to: {output_path}")
