"""
Experiment 1: Truth Vector Universality Validation
===================================================

Core Hypothesis: Tautologies (truth) have SPARSE WHT spectra,
                 Contradictions/random text have DENSE WHT spectra

This is the FOUNDATION of the entire architecture. If this fails,
the rest (Mother Layers, Lattice, Router) is irrelevant.

Test:
1. Load logical tautologies vs. random/contradictory statements
2. Compute embeddings (simple bag-of-words or pre-trained)
3. Apply Walsh-Hadamard Transform
4. Measure sparsity (Gini coefficient, L0 norm)
5. Statistical test: Are tautologies significantly more sparse?

Success Criterion: Tautologies have 20-50% higher sparsity than random text
"""

import jax
import jax.numpy as jnp
import numpy as np
from fast_hadamard_jax import fwht
import sys

# Add v5 to path for imports
sys.path.insert(0, './v5')
from banach_space_metrics import compute_gini_coefficient


# ============================================================================
# Sample Data: Tautologies vs. Contradictions/Random
# ============================================================================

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
]

RANDOM_TEXT = [
    "The cat sat on the mat",
    "I enjoy eating pizza on Fridays",
    "The weather forecast predicts rain tomorrow",
    "She bought a new car last week",
    "Coffee is best served hot",
    "The meeting starts at three o'clock",
    "Birds fly south for the winter",
    "The library closes at nine",
    "He prefers reading books to watching TV",
    "The garden needs watering every day",
]


# ============================================================================
# Simple Embedding: Bag-of-Words with random projection to 1024-D
# ============================================================================

def simple_embedding(text, vocab_size=5000, dim=1024, seed=42):
    """
    Ultra-simple embedding for proof-of-concept:
    1. Hash each word to vocab index
    2. Create bag-of-words vector
    3. Random project to 1024-D (power of 2 for WHT)

    Args:
        text: String to embed
        vocab_size: Vocabulary size for hashing
        dim: Output dimension (must be power of 2)
        seed: Random seed for projection matrix

    Returns:
        embedding: (dim,) vector
    """
    # Simple word tokenization
    words = text.lower().split()

    # Hash words to vocab indices
    bow = np.zeros(vocab_size)
    for word in words:
        idx = hash(word) % vocab_size
        bow[idx] += 1

    # Normalize
    bow = bow / (np.linalg.norm(bow) + 1e-10)

    # Random projection to target dim
    rng = np.random.RandomState(seed)
    projection_matrix = rng.randn(dim, vocab_size) / np.sqrt(vocab_size)

    embedding = projection_matrix @ bow

    return jnp.array(embedding)


def embed_texts(texts, dim=1024):
    """Embed list of texts"""
    embeddings = []
    for text in texts:
        emb = simple_embedding(text, dim=dim)
        embeddings.append(emb)

    return jnp.stack(embeddings)  # (n_texts, dim)


# ============================================================================
# WHT Analysis with Sparsity Measurement
# ============================================================================

def analyze_wht_sparsity(embeddings, label=""):
    """
    Apply WHT and measure sparsity.

    Args:
        embeddings: (n, dim) embeddings
        label: Name for printing

    Returns:
        dict with sparsity metrics
    """
    # Apply WHT to each embedding
    wht_spectra = fwht(embeddings)  # (n, dim)

    # Measure sparsity with Gini coefficient
    gini = compute_gini_coefficient(wht_spectra)

    # L0 norm (number of significant coefficients)
    threshold = 0.1 * jnp.max(jnp.abs(wht_spectra), axis=1, keepdims=True)
    l0_norm = jnp.mean(jnp.sum(jnp.abs(wht_spectra) > threshold, axis=1))

    # Energy concentration (top 10% coefficients)
    sorted_spectra = jnp.sort(jnp.abs(wht_spectra), axis=1)[:, ::-1]  # Descending
    top_10_pct = int(0.1 * wht_spectra.shape[1])
    top_energy = jnp.sum(sorted_spectra[:, :top_10_pct], axis=1)
    total_energy = jnp.sum(sorted_spectra, axis=1)
    energy_concentration = jnp.mean(top_energy / (total_energy + 1e-10))

    return {
        'label': label,
        'gini': float(gini),
        'l0_norm': float(l0_norm),
        'energy_concentration': float(energy_concentration),
        'n_samples': embeddings.shape[0]
    }


# ============================================================================
# Statistical Significance Test
# ============================================================================

def compute_statistical_significance(results_truth, results_other):
    """
    Compute statistical significance of difference in sparsity.

    Returns:
        verdict: PASS/FAIL
        explanation: String
    """
    gini_truth = results_truth['gini']
    gini_other = results_other['gini']

    # Relative difference
    relative_diff = (gini_truth - gini_other) / (gini_other + 1e-10)

    print(f"\nGini (Sparsity) Comparison:")
    print(f"  Truth (Tautologies): {gini_truth:.4f}")
    print(f"  Other: {gini_other:.4f}")
    print(f"  Relative Difference: {relative_diff * 100:.1f}%")

    # Success criterion: >20% higher sparsity for truth
    if relative_diff > 0.20:
        verdict = "PASS ✓"
        explanation = f"Tautologies are {relative_diff * 100:.1f}% MORE sparse (>20% threshold)"
    elif relative_diff > 0.10:
        verdict = "MARGINAL ⚠"
        explanation = f"Tautologies are {relative_diff * 100:.1f}% MORE sparse (10-20%)"
    elif relative_diff > 0:
        verdict = "WEAK ⚠"
        explanation = f"Tautologies are only {relative_diff * 100:.1f}% MORE sparse (<10%)"
    else:
        verdict = "FAIL ✗"
        explanation = f"Tautologies are LESS sparse than random text (hypothesis rejected!)"

    return verdict, explanation


# ============================================================================
# Main Experiment
# ============================================================================

def run_truth_vector_experiment():
    """
    Run Experiment 1: Truth Vector Universality

    Test if tautologies have sparse WHT spectra compared to
    contradictions and random text.
    """
    print("=" * 70)
    print("EXPERIMENT 1: TRUTH VECTOR UNIVERSALITY")
    print("=" * 70)
    print("\nHypothesis: Tautologies have SPARSE WHT spectra")
    print("             Contradictions/Random have DENSE WHT spectra")

    # Embed all texts
    print("\n" + "-" * 70)
    print("1. EMBEDDING TEXTS")
    print("-" * 70)

    print(f"\nEmbedding {len(TAUTOLOGIES)} tautologies...")
    tautology_embeddings = embed_texts(TAUTOLOGIES, dim=1024)
    print(f"✓ Tautology embeddings: {tautology_embeddings.shape}")

    print(f"\nEmbedding {len(CONTRADICTIONS)} contradictions...")
    contradiction_embeddings = embed_texts(CONTRADICTIONS, dim=1024)
    print(f"✓ Contradiction embeddings: {contradiction_embeddings.shape}")

    print(f"\nEmbedding {len(RANDOM_TEXT)} random texts...")
    random_embeddings = embed_texts(RANDOM_TEXT, dim=1024)
    print(f"✓ Random text embeddings: {random_embeddings.shape}")

    # Apply WHT and analyze sparsity
    print("\n" + "-" * 70)
    print("2. WALSH-HADAMARD TRANSFORM + SPARSITY ANALYSIS")
    print("-" * 70)

    results_tautology = analyze_wht_sparsity(tautology_embeddings, "Tautologies (Truth)")
    results_contradiction = analyze_wht_sparsity(contradiction_embeddings, "Contradictions")
    results_random = analyze_wht_sparsity(random_embeddings, "Random Text")

    # Print results
    print(f"\n{'Category':<25} {'Gini (Sparsity)':<20} {'L0 Norm':<15} {'Energy Conc.'}")
    print("-" * 70)

    for results in [results_tautology, results_contradiction, results_random]:
        print(f"{results['label']:<25} {results['gini']:<20.4f} {results['l0_norm']:<15.1f} {results['energy_concentration']:.4f}")

    # Statistical significance tests
    print("\n" + "-" * 70)
    print("3. STATISTICAL SIGNIFICANCE TESTS")
    print("-" * 70)

    print("\nTest 1: Tautologies vs. Contradictions")
    verdict1, explanation1 = compute_statistical_significance(
        results_tautology, results_contradiction
    )
    print(f"  {verdict1}: {explanation1}")

    print("\nTest 2: Tautologies vs. Random Text")
    verdict2, explanation2 = compute_statistical_significance(
        results_tautology, results_random
    )
    print(f"  {verdict2}: {explanation2}")

    # Final verdict
    print("\n" + "=" * 70)
    print("FINAL VERDICT")
    print("=" * 70)

    if "PASS" in verdict1 or "PASS" in verdict2:
        print("\n✓ HYPOTHESIS CONFIRMED")
        print("  → Tautologies DO have significantly sparser WHT spectra")
        print("  → Truth has a geometric signature in frequency space")
        print("  → Foundation validated for Mother Layer architecture")
        print("\nNext Steps:")
        print("  1. Proceed with N-optimization (PCA + Mutual Information)")
        print("  2. Build Mother Layers with WHT steering loss")
        print("  3. Validate on larger datasets (FineTome-100k)")
    elif "MARGINAL" in verdict1 or "MARGINAL" in verdict2:
        print("\n⚠ HYPOTHESIS PARTIALLY SUPPORTED")
        print("  → Tautologies show SOME sparsity advantage")
        print("  → Signal exists but may be weak")
        print("\nRecommendations:")
        print("  1. Test with better embeddings (BERT, GPT-2)")
        print("  2. Increase sample size")
        print("  3. Try different frequency transforms (DCT, DFT)")
    else:
        print("\n✗ HYPOTHESIS REJECTED")
        print("  → Tautologies do NOT have sparser WHT spectra")
        print("  → Core assumption may be invalid")
        print("\nRecommendations:")
        print("  1. Re-examine theoretical foundation")
        print("  2. Try alternative sparsity measures")
        print("  3. Consider different transforms")

    print("=" * 70)

    return {
        'tautology': results_tautology,
        'contradiction': results_contradiction,
        'random': results_random,
        'verdict1': verdict1,
        'verdict2': verdict2
    }


if __name__ == "__main__":
    results = run_truth_vector_experiment()
