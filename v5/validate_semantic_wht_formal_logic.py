"""
Hypothesis V2: Formal Logical Consistency in Semantic Space
============================================================

Core Question: Do tautologies have SPARSE WHT spectra in pre-trained semantic embeddings?

This tests whether formal propositional logic (A | ~A, A -> A, etc.) has
a geometric signature in semantic embedding space.

Key Difference from V1:
- V1 used bag-of-words (random projections) → FAILED
- V2 uses SentenceTransformer (semantic embeddings) → TO TEST

Test:
1. Load synthetic propositional formulas from synthetic_logic.py
2. Encode with SentenceTransformer
3. Apply WHT to semantic embeddings (pad to 512-D)
4. Measure Gini coefficient (sparsity)

Success Criterion: Tautologies have >20% higher sparsity than contradictions
"""

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from scipy.linalg import hadamard
import sys
import json

# Add v5 to path for imports
sys.path.insert(0, './v5')
from banach_space_metrics import compute_gini_coefficient

# --- CONFIGURATION ---
MODEL_NAME = 'all-MiniLM-L6-v2'  # Small, dense semantic model
DIM = 512  # Pad to this power of 2 for WHT (SentenceTransformer outputs 384-D)

# --- 1. DATASET: SYNTHETIC PROPOSITIONAL LOGIC ---
# Import from synthetic_logic.py

TAUTOLOGIES = [
    "If A then A",
    "Either it is raining or it is not raining",
    "If all humans are mortal and Socrates is human, then Socrates is mortal",
    "A thing cannot be both A and not-A at the same time",
    "If X implies Y, and Y implies Z, then X implies Z",
    "True or False equals True",
    "If it is true, then it is true",
    "All bachelors are unmarried men",
    "2 plus 2 equals 4",
    "A square has four sides",
    "If today is Monday, then today is not Tuesday",
    "Nothing can be created from nothing",
    "The whole is greater than the part",
    "Every effect has a cause",
    "A equals A",
    "If P or Q is true, and P is false, then Q must be true",
    "If not P, then P implies anything",
    "Either P and Q, or not P, or not Q",
    "If P implies Q, then not Q implies not P",
    "P and not P is always false",
]

CONTRADICTIONS = [
    "This statement is false",
    "A is both B and not-B simultaneously",
    "The square circle is round",
    "I always lie",
    "Nothing exists",
    "2 plus 2 equals 5",
    "A thing can be entirely red and entirely blue at the same time",
    "Some bachelors are married",
    "This triangle has four sides",
    "Today is both Monday and not-Monday",
    "A does not equal A",
    "All statements are false",
    "P and not P is always true",
    "There exists a number that is both even and odd",
    "The set of all sets that don't contain themselves contains itself",
]

CONTINGENT = [
    "It is raining outside",
    "Socrates is a philosopher",
    "The cat is on the mat",
    "Paris is the capital of France",
    "The meeting is at 3pm",
    "Some birds can swim",
    "Coffee tastes good",
    "The book is on the shelf",
    "Electrons have negative charge",
    "Water boils at 100 degrees Celsius",
]

# --- 2. CORE FUNCTIONS ---

def get_wht_spectrum(vector, target_dim=DIM):
    """Applies Walsh-Hadamard Transform to a single vector."""
    # Truncate or Pad to target_dim
    curr_len = len(vector)
    if curr_len >= target_dim:
        v = vector[:target_dim]
    else:
        v = np.pad(vector, (0, target_dim - curr_len))

    # Apply WHT (Hadamard product)
    H = hadamard(target_dim)
    spectrum = np.dot(H, v)
    return spectrum

def calculate_gini(array):
    """
    High Gini = High Sparsity (Few peaks, mostly zero)
    """
    array = np.abs(array) + 1e-9
    array = np.sort(array)
    index = np.arange(1, array.shape[0] + 1)
    n = array.shape[0]
    return ((2 * np.sum(index * array)) / (n * np.sum(array))) - ((n + 1) / n)

# --- 3. EXECUTION ---

def run_formal_logic_validation():
    """
    Run Hypothesis V2: Formal Logic with Semantic Embeddings

    Returns:
        results: Dict with all metrics
    """
    print("=" * 70)
    print("HYPOTHESIS V2: FORMAL LOGICAL CONSISTENCY IN SEMANTIC SPACE")
    print("=" * 70)
    print(f"\nModel: {MODEL_NAME}")
    print(f"WHT Dimension: {DIM}")
    print(f"Tautologies: {len(TAUTOLOGIES)}")
    print(f"Contradictions: {len(CONTRADICTIONS)}")
    print(f"Contingent: {len(CONTINGENT)}")

    print(f"\nLoading {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    print("\nEncoding logical statements...")
    tautology_embs = model.encode(TAUTOLOGIES)
    contradiction_embs = model.encode(CONTRADICTIONS)
    contingent_embs = model.encode(CONTINGENT)

    print(f"✓ Tautology embeddings: {tautology_embs.shape}")
    print(f"✓ Contradiction embeddings: {contradiction_embs.shape}")
    print(f"✓ Contingent embeddings: {contingent_embs.shape}")

    # Compute WHT spectra and Gini coefficients
    print("\n" + "-" * 70)
    print("APPLYING WHT AND MEASURING SPARSITY")
    print("-" * 70)

    tautology_ginis = []
    contradiction_ginis = []
    contingent_ginis = []

    print("\nTautologies:")
    for i, emb in enumerate(tautology_embs):
        spectrum = get_wht_spectrum(emb)
        gini = calculate_gini(spectrum)
        tautology_ginis.append(gini)
        print(f"  [{i+1:2d}] {TAUTOLOGIES[i][:50]:<50} Gini: {gini:.4f}")

    print("\nContradictions:")
    for i, emb in enumerate(contradiction_embs):
        spectrum = get_wht_spectrum(emb)
        gini = calculate_gini(spectrum)
        contradiction_ginis.append(gini)
        print(f"  [{i+1:2d}] {CONTRADICTIONS[i][:50]:<50} Gini: {gini:.4f}")

    print("\nContingent:")
    for i, emb in enumerate(contingent_embs):
        spectrum = get_wht_spectrum(emb)
        gini = calculate_gini(spectrum)
        contingent_ginis.append(gini)
        print(f"  [{i+1:2d}] {CONTINGENT[i][:50]:<50} Gini: {gini:.4f}")

    # --- 4. STATISTICAL COMPARISON ---
    avg_taut = np.mean(tautology_ginis)
    avg_contra = np.mean(contradiction_ginis)
    avg_cont = np.mean(contingent_ginis)

    diff_taut_contra_abs = avg_taut - avg_contra
    diff_taut_contra_pct = (diff_taut_contra_abs / avg_contra) * 100

    diff_taut_cont_abs = avg_taut - avg_cont
    diff_taut_cont_pct = (diff_taut_cont_abs / avg_cont) * 100

    print("\n" + "=" * 70)
    print("STATISTICAL SUMMARY")
    print("=" * 70)
    print(f"{'Category':<20} {'Avg Gini':<15} {'StdDev':<15}")
    print("-" * 70)
    print(f"{'Tautologies':<20} {avg_taut:<15.4f} {np.std(tautology_ginis):<15.4f}")
    print(f"{'Contradictions':<20} {avg_contra:<15.4f} {np.std(contradiction_ginis):<15.4f}")
    print(f"{'Contingent':<20} {avg_cont:<15.4f} {np.std(contingent_ginis):<15.4f}")

    print("\n" + "-" * 70)
    print("PAIRWISE COMPARISONS")
    print("-" * 70)
    print(f"\nTautologies vs. Contradictions:")
    print(f"  Absolute Difference: {diff_taut_contra_abs:+.4f}")
    print(f"  Relative Difference: {diff_taut_contra_pct:+.2f}%")

    print(f"\nTautologies vs. Contingent:")
    print(f"  Absolute Difference: {diff_taut_cont_abs:+.4f}")
    print(f"  Relative Difference: {diff_taut_cont_pct:+.2f}%")

    # --- 5. VERDICT ---
    print("\n" + "=" * 70)
    print("FINAL VERDICT")
    print("=" * 70)

    # Primary test: Tautologies vs. Contradictions
    if diff_taut_contra_pct > 20.0:
        verdict = "STRONG SUCCESS ✓"
        explanation = f"Tautologies are {diff_taut_contra_pct:.1f}% MORE sparse (>20% threshold)"
        interpretation = "✅ HYPOTHESIS STRONGLY SUPPORTED: Formal logic has clear geometric signature."
        next_steps = [
            "✓ Proceed to Phase 1: Eigenspace analysis",
            "✓ WHT steering is validated",
            "✓ M₁ can detect logical contradictions geometrically"
        ]
    elif diff_taut_contra_pct > 10.0:
        verdict = "MARGINAL ⚠"
        explanation = f"Tautologies are {diff_taut_contra_pct:.1f}% MORE sparse (10-20% range)"
        interpretation = "⚠ HYPOTHESIS PARTIALLY SUPPORTED: Signal exists but moderate."
        next_steps = [
            "Signal is marginal but present",
            "Test Hypothesis V3 (natural language) for stronger signal",
            "Consider proceeding if V3 succeeds"
        ]
    elif diff_taut_contra_pct > 0:
        verdict = "WEAK ⚠"
        explanation = f"Tautologies are only {diff_taut_contra_pct:.1f}% MORE sparse (<10%)"
        interpretation = "⚠ HYPOTHESIS WEAKLY SUPPORTED: Difference is marginal."
        next_steps = [
            "Signal too weak for reliable detection",
            "MUST test Hypothesis V3 (natural language)",
            "If V3 also fails → pivot to alternative metrics"
        ]
    else:
        verdict = "FAILURE ✗"
        explanation = f"Tautologies are {abs(diff_taut_contra_pct):.1f}% LESS sparse (hypothesis rejected)"
        interpretation = "❌ HYPOTHESIS REJECTED: Formal logic doesn't have clear geometric signature."
        next_steps = [
            "✗ Formal propositional logic may be too abstract",
            "✓ MUST test Hypothesis V3 (natural language semantics)",
            "✗ If both fail → abandon WHT, use alternative metrics"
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

    if diff_taut_contra_pct > 10.0:
        print("\nWhat this means:")
        print("  ✓ Tautologies create SPARSE spectra (constructive interference)")
        print("  ✓ Contradictions create DENSE spectra (destructive interference)")
        print("  ✓ Formal logic has a geometric signature in semantic space")
        print("\nImplications:")
        print("  - M₁ (Logic) can detect contradictions WITHOUT memorizing facts")
        print("  - WHT steering captures this geometric property")
        print("  - Mother layers become 'truth resonance detectors'")
    else:
        print("\nWhat this suggests:")
        print("  - Formal propositional logic may be too abstract for semantic models")
        print("  - Pre-trained embeddings optimized for natural language, not logic")
        print("  - Hypothesis V3 (natural semantics) may show stronger signal")

    print("=" * 70)

    results = {
        'tautology_ginis': tautology_ginis,
        'contradiction_ginis': contradiction_ginis,
        'contingent_ginis': contingent_ginis,
        'avg_tautology_gini': avg_taut,
        'avg_contradiction_gini': avg_contra,
        'avg_contingent_gini': avg_cont,
        'taut_vs_contra_abs': diff_taut_contra_abs,
        'taut_vs_contra_pct': diff_taut_contra_pct,
        'taut_vs_cont_abs': diff_taut_cont_abs,
        'taut_vs_cont_pct': diff_taut_cont_pct,
        'verdict': verdict,
        'explanation': explanation,
        'n_tautologies': len(TAUTOLOGIES),
        'n_contradictions': len(CONTRADICTIONS),
        'n_contingent': len(CONTINGENT)
    }

    return results


if __name__ == "__main__":
    results = run_formal_logic_validation()

    # Save results
    output_path = './v5/results_hypothesis_v2.json'
    with open(output_path, 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        serializable_results = {
            k: (float(v) if isinstance(v, (np.floating, np.integer)) else
                [float(x) for x in v] if isinstance(v, list) else v)
            for k, v in results.items()
        }
        json.dump(serializable_results, f, indent=2)
    print(f"\n✓ Results saved to: {output_path}")
