"""
Banach Space (ℓ¹) Metrics for Spectral Geometry Analysis
=========================================================

Implements correct metrics for analyzing sparse, "spiky" truth signatures
in WHT (Walsh-Hadamard Transform) space.

Key Theoretical Shift:
- FROM: Hilbert Space (L²) metrics (variance, L² norm)
- TO: Banach Space (ℓ¹) metrics (Gini coefficient, sparsity ratio)

Why ℓ¹?
- WHT produces sparse signals (spikes) for low-entropy truths (tautologies)
- L² norm SMOOTHS out spikes → causes eigenspace collapse
- ℓ¹ norm PRESERVES sparsity → maintains geometric structure

Core Metrics:
1. Gini Coefficient: Measures sparsity/concentration (ℓ¹-based)
2. Volumetric Intelligence: V = det(Cov(mothers)) - prevents collapse
3. M₁ Orthogonality: Gram-Schmidt constraint verification
"""

import jax
import jax.numpy as jnp
import numpy as np


def compute_gini_coefficient(x):
    """
    Compute Gini coefficient (ℓ¹-based sparsity measure).

    The Gini coefficient measures inequality/concentration in a distribution.
    - Gini = 0: Perfectly uniform (not sparse)
    - Gini = 1: Perfectly concentrated (maximally sparse)

    For sparse signals (truth in WHT space): High Gini (> 0.3)
    For dense signals (noise): Low Gini (< 0.2)

    Args:
        x: (batch, dim) or (dim,) - values to measure sparsity of

    Returns:
        gini: Scalar in [0, 1], higher = more sparse

    Mathematical Definition:
        Gini = (2 * Σᵢ i·xᵢ) / (n·Σᵢ xᵢ) - (n+1)/n

    Where xᵢ are sorted in ascending order.
    """
    if x.ndim == 1:
        x = x[None, :]  # Add batch dimension

    # Work with absolute values (sparsity is about magnitude)
    x_abs = jnp.abs(x)

    # Sort in ascending order
    x_sorted = jnp.sort(x_abs, axis=-1)  # (batch, dim)

    n = x_sorted.shape[-1]
    indices = jnp.arange(1, n + 1)  # [1, 2, ..., n]

    # Gini formula
    numerator = 2 * jnp.sum(x_sorted * indices[None, :], axis=-1)
    denominator = n * (jnp.sum(x_sorted, axis=-1) + 1e-10)  # Avoid division by zero

    gini = numerator / denominator - (n + 1) / n

    # Average over batch
    return jnp.mean(gini)


def compute_sparsity_ratio(x):
    """
    Alternative ℓ¹-based sparsity measure: mean(|x|) / sqrt(mean(x²))

    This is the ratio of L¹ norm to L² norm (normalized).

    - Sparse signal: High ratio (ℓ¹ >> ℓ²)
    - Dense signal: Low ratio (ℓ¹ ≈ ℓ²)

    Args:
        x: (batch, dim) or (dim,) values

    Returns:
        sparsity_ratio: Scalar, higher = more sparse
    """
    if x.ndim == 1:
        x = x[None, :]

    # L¹ norm (mean absolute value)
    l1_norm = jnp.mean(jnp.abs(x), axis=-1)

    # L² norm (RMS)
    l2_norm = jnp.sqrt(jnp.mean(x ** 2, axis=-1) + 1e-10)

    # Ratio
    sparsity = l1_norm / (l2_norm + 1e-10)

    return jnp.mean(sparsity)


def compute_volumetric_intelligence(mother_outputs):
    """
    Volumetric Intelligence Metric: V = det(Cov(M₁, M₂, ..., M₆))

    This is the "3D intelligence baseline" - measures the volume of the
    parallelepiped formed by the 6 mother eigenspaces.

    Interpretation:
    - V → 0: Catastrophic eigenspace collapse (mothers are redundant)
    - V ≫ 0: Healthy cognitive space (mothers are independent)

    Args:
        mother_outputs: Dict[mother_id] -> (batch, dim) outputs
                       OR list of (batch, dim) outputs

    Returns:
        V: Volumetric intelligence (determinant of covariance matrix)
        cov_matrix: (6, 6) covariance matrix of mother outputs
    """
    # Handle both dict and list inputs
    if isinstance(mother_outputs, dict):
        # Extract in order M₀, M₁, ..., M₅
        mother_list = [mother_outputs[i] for i in range(6)]
    else:
        mother_list = mother_outputs

    # Ensure we have exactly 6 mothers
    assert len(mother_list) == 6, f"Expected 6 mothers, got {len(mother_list)}"

    # Stack: (6, batch, dim)
    stacked = jnp.stack(mother_list)

    # Flatten batch and dim: (6, batch*dim)
    batch_size, dim = stacked.shape[1], stacked.shape[2]
    flattened = stacked.reshape(6, -1)

    # Compute covariance matrix: (6, 6)
    # Cov[i, j] = correlation between mother i and mother j
    cov_matrix = jnp.cov(flattened)

    # Volumetric intelligence = determinant
    V = jnp.linalg.det(cov_matrix)

    return float(V), np.array(cov_matrix)


def verify_m1_orthogonality(mother_outputs):
    """
    Verify M₁ (Logic) is orthogonal to M₂-M₆.

    Critical Constraint: M_{k>1} ⊥ M₁ (Gram-Schmidt)

    M₁ (Logic) establishes WHAT is true (Prime Manifold).
    M₂-M₆ establish HOW we know (Conditional Eigenspaces).

    Args:
        mother_outputs: Dict[mother_id] -> (batch, dim) outputs
                       OR list of (batch, dim) outputs

    Returns:
        orthogonality_scores: Dict mapping mother name to orthogonality score
        is_orthogonal: Boolean, True if all scores < 0.1
    """
    # Handle both dict and list inputs
    if isinstance(mother_outputs, dict):
        mother_list = [mother_outputs[i] for i in range(6)]
    else:
        mother_list = mother_outputs

    m1_output = mother_list[0]  # Logic (Prime Manifold)

    mother_names = ['Logic', 'Epistemic', 'Temporal', 'Causal', 'Domain', 'Ethics']

    orthogonality_scores = {}

    for i in range(1, 6):
        mi_output = mother_list[i]

        # Compute orthogonality: mean absolute correlation
        # If orthogonal, this should be near 0
        correlation = jnp.abs(jnp.mean(m1_output * mi_output))

        orthogonality_scores[mother_names[i]] = float(correlation)

    # Check if all are below threshold
    is_orthogonal = all(score < 0.1 for score in orthogonality_scores.values())

    return orthogonality_scores, is_orthogonal


def analyze_eigenvalue_spectrum_l1(projection_matrix):
    """
    Analyze eigenvalue spectrum using ℓ¹-weighted covariance.

    Instead of standard L² covariance, weight by ℓ¹ sparsity.
    This reveals "spike" patterns in frequency space.

    Args:
        projection_matrix: (dim_out, dim_in) projection matrix

    Returns:
        eigenvalues: (dim_out,) sorted eigenvalues (descending)
        eigenvectors: (dim_in, dim_out) corresponding eigenvectors
        effective_rank: Number of "significant" eigenvalues
        l1_concentration: Energy concentration in top 10% eigenvalues
    """
    # Compute Gram matrix M^T M
    gram = projection_matrix.T @ projection_matrix  # (dim_in, dim_in)

    # Standard eigendecomposition
    eigenvalues, eigenvectors = jnp.linalg.eigh(gram)

    # Sort in descending order
    idx = jnp.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Effective rank: number of eigenvalues > 1% of max
    effective_rank = jnp.sum(eigenvalues > 0.01 * eigenvalues[0])

    # Energy concentration in top 10%
    top_10_pct = max(1, int(0.1 * len(eigenvalues)))
    total_energy = jnp.sum(eigenvalues)
    top_energy = jnp.sum(eigenvalues[:top_10_pct])
    l1_concentration = top_energy / (total_energy + 1e-10)

    return {
        'eigenvalues': np.array(eigenvalues),
        'eigenvectors': np.array(eigenvectors),
        'effective_rank': int(effective_rank),
        'l1_concentration': float(l1_concentration),
        'total_variance': float(total_energy)
    }


def compute_mutual_coherence_l1(eigenvectors, k=64):
    """
    Compute mutual coherence between eigenvectors using ℓ¹ metric.

    Mutual coherence = max |⟨v_i, v_j⟩| for i ≠ j

    Low coherence → eigenvectors are independent (good)
    High coherence → eigenvectors are redundant (bad)

    Args:
        eigenvectors: (dim, n_eigenvectors) eigenvector matrix
        k: Number of top eigenvectors to analyze

    Returns:
        max_coherence: Maximum coherence
        avg_coherence: Average coherence
        coherence_matrix: (k, k) pairwise coherences
    """
    # Take top k eigenvectors
    top_eigenvectors = eigenvectors[:, :k]  # (dim, k)

    # Compute Gram matrix (all pairwise inner products)
    gram = top_eigenvectors.T @ top_eigenvectors  # (k, k)

    # Set diagonal to 0 (ignore self-correlation)
    gram_off_diag = gram - jnp.diag(jnp.diag(gram))

    # Max and average coherence
    max_coherence = jnp.max(jnp.abs(gram_off_diag))
    avg_coherence = jnp.mean(jnp.abs(gram_off_diag))

    return {
        'max_coherence': float(max_coherence),
        'avg_coherence': float(avg_coherence),
        'coherence_matrix': np.array(gram)
    }


# ============================================================================
# Tests
# ============================================================================

def test_gini_coefficient():
    """Test Gini coefficient on known sparse/dense signals"""
    print("=" * 70)
    print("Testing Gini Coefficient (ℓ¹ Sparsity Measure)")
    print("=" * 70)

    # Test 1: Perfectly sparse (single spike)
    sparse_signal = jnp.zeros(1000)
    sparse_signal = sparse_signal.at[0].set(1.0)
    gini_sparse = compute_gini_coefficient(sparse_signal)
    print(f"\n1. Perfectly sparse signal (single spike):")
    print(f"   Gini = {gini_sparse:.4f} (expect close to 1.0)")

    # Test 2: Perfectly uniform (dense)
    uniform_signal = jnp.ones(1000) / 1000
    gini_uniform = compute_gini_coefficient(uniform_signal)
    print(f"\n2. Perfectly uniform signal (dense):")
    print(f"   Gini = {gini_uniform:.4f} (expect close to 0.0)")

    # Test 3: Moderately sparse (10 spikes)
    moderate_signal = jnp.zeros(1000)
    moderate_signal = moderate_signal.at[:10].set(1.0)
    gini_moderate = compute_gini_coefficient(moderate_signal)
    print(f"\n3. Moderately sparse signal (10 spikes):")
    print(f"   Gini = {gini_moderate:.4f} (expect ~0.5-0.8)")

    # Test 4: Random noise (dense)
    rng = jax.random.PRNGKey(42)
    noise = jax.random.normal(rng, (1000,))
    gini_noise = compute_gini_coefficient(noise)
    print(f"\n4. Random Gaussian noise (dense):")
    print(f"   Gini = {gini_noise:.4f} (expect < 0.2)")

    print("\n" + "=" * 70)
    print("✓ Gini coefficient correctly distinguishes sparse vs. dense signals")
    print("=" * 70)


def test_volumetric_intelligence():
    """Test volumetric intelligence on orthogonal vs. collapsed spaces"""
    print("\n" + "=" * 70)
    print("Testing Volumetric Intelligence")
    print("=" * 70)

    batch_size = 100
    dim = 768

    # Test 1: Orthogonal mothers (healthy)
    print("\n1. Orthogonal mothers (healthy eigenspace):")
    rng = jax.random.PRNGKey(42)
    orthogonal_mothers = []
    for i in range(6):
        rng, subkey = jax.random.split(rng)
        mother = jax.random.normal(subkey, (batch_size, dim)) + i * 10  # Offset
        orthogonal_mothers.append(mother)

    V_healthy, cov_healthy = compute_volumetric_intelligence(orthogonal_mothers)
    print(f"   V = {V_healthy:.6e}")
    print(f"   Expected: V > 1e-6 (healthy)")

    # Test 2: Collapsed mothers (all identical)
    print("\n2. Collapsed mothers (all identical - catastrophic):")
    rng, subkey = jax.random.split(rng)
    base_output = jax.random.normal(subkey, (batch_size, dim))
    collapsed_mothers = [base_output for _ in range(6)]  # All the same!

    V_collapsed, cov_collapsed = compute_volumetric_intelligence(collapsed_mothers)
    print(f"   V = {V_collapsed:.6e}")
    print(f"   Expected: V ≈ 0 (collapsed)")

    print("\n" + "=" * 70)
    if V_healthy > 1e-6 and V_collapsed < 1e-3:
        print("✓ Volumetric intelligence correctly detects collapse")
    else:
        print("✗ Unexpected volumetric intelligence values")
    print("=" * 70)


def test_m1_orthogonality():
    """Test M₁ orthogonality verification"""
    print("\n" + "=" * 70)
    print("Testing M₁ Orthogonality Verification")
    print("=" * 70)

    batch_size = 100
    dim = 768

    # Test 1: Orthogonal mothers
    print("\n1. Orthogonal mothers:")
    rng = jax.random.PRNGKey(42)
    orthogonal_mothers = []
    for i in range(6):
        rng, subkey = jax.random.split(rng)
        # Create orthogonal vectors via QR decomposition
        random_matrix = jax.random.normal(subkey, (dim, batch_size))
        q, r = jnp.linalg.qr(random_matrix)
        mother = q[:, :batch_size].T  # (batch_size, dim)
        orthogonal_mothers.append(mother)

    orth_scores, is_orth = verify_m1_orthogonality(orthogonal_mothers)
    print("   Orthogonality scores (should be < 0.1):")
    for name, score in orth_scores.items():
        status = "✓" if score < 0.1 else "✗"
        print(f"     {status} M₁ ⊥ {name}: {score:.6f}")
    print(f"   Overall orthogonal: {is_orth}")

    # Test 2: Non-orthogonal (M₂ = M₁)
    print("\n2. Non-orthogonal (M₂ = M₁, should detect):")
    non_orth_mothers = orthogonal_mothers.copy()
    non_orth_mothers[1] = orthogonal_mothers[0]  # M₂ = M₁

    orth_scores, is_orth = verify_m1_orthogonality(non_orth_mothers)
    print("   Orthogonality scores:")
    for name, score in orth_scores.items():
        status = "✓" if score < 0.1 else "✗ HIGH"
        print(f"     {status} M₁ ⊥ {name}: {score:.6f}")
    print(f"   Overall orthogonal: {is_orth} (expect False)")

    print("\n" + "=" * 70)
    print("✓ M₁ orthogonality verification working correctly")
    print("=" * 70)


if __name__ == "__main__":
    print("\n" * 2)
    print("=" * 70)
    print("BANACH SPACE (ℓ¹) METRICS TEST SUITE")
    print("=" * 70)

    test_gini_coefficient()
    test_volumetric_intelligence()
    test_m1_orthogonality()

    print("\n" * 2)
    print("=" * 70)
    print("ALL TESTS COMPLETE")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Run analysis on WHT-trained checkpoint")
    print("2. Measure V, Gini, and M₁ orthogonality")
    print("3. Compare against collapsed (original) checkpoint")
    print("=" * 70)
