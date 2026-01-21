#!/usr/bin/env python3
"""
Walsh-Hadamard Transform Operations for Spectral-LLM

Extends the existing wht_utils.py with batch processing and gradient support.
All operations are in JAX for GPU acceleration via XLA compilation.

Key Features:
- Fast Walsh-Hadamard Transform (FWHT) with O(N log N) complexity
- Batch processing via jax.vmap for parallel computation
- Gradient support for training (inverse WHT auto-computed)
- Power-of-2 padding utilities for arbitrary dimensions
- Spectral analysis functions (sparsity, sequency bands)

Based on: /home/gogip/messing_around/wht_utils.py
"""

import jax
import jax.numpy as jnp
from jax import random
from typing import Tuple, Optional
import numpy as np


# ============================================================================
# CORE WHT OPERATIONS
# ============================================================================

@jax.jit
def fwht(a: jnp.ndarray) -> jnp.ndarray:
    """
    Fast Walsh-Hadamard Transform with ISOMETRIC normalization.

    Works on input size N = power of 2.
    Uses iterative butterfly implementation for O(N log N) complexity.

    CRITICAL: Uses 1/√2 normalization per butterfly stage to preserve energy.
    This ensures the transform is UNITARY (preserves Parseval's theorem).

    Args:
        a: Input array (JAX array) of length 2^k

    Returns:
        Transformed array with energy-conserving normalization

    Mathematical Properties:
        - Unitary: ||WHT(x)||² = ||x||² (energy conservation / Parseval's theorem)
        - Self-inverse: fwht(fwht(x)) = x (true isometry)
        - Preserves dot products: <WHT(x), WHT(y)> = <x, y>

    Example:
        >>> x = jnp.array([1.0, 2.0, 3.0, 4.0])
        >>> x_wht = fwht(x)
        >>> # Energy is conserved
        >>> jnp.allclose(jnp.sum(x**2), jnp.sum(x_wht**2))
        True
        >>> # Self-inverse property
        >>> x_recovered = fwht(x_wht)
        >>> jnp.allclose(x, x_recovered)
        True
    """
    h = 1
    a = jnp.array(a, dtype=jnp.float32)  # Ensure float for calculation
    n = a.shape[-1]

    # Iterative butterfly implementation (O(N log N))
    # CRITICAL FIX: Normalize by 1/√2 at EACH STAGE (not 1/N at end)
    # This ensures energy conservation: ||WHT(x)||² = ||x||²
    while h < n:
        # Reshape to group pairs
        a = a.reshape(-1, h * 2)

        # The butterfly: (x+y, x-y)
        x = a[:, :h]
        y = a[:, h:]

        a = jnp.concatenate((x + y, x - y), axis=1)

        # KEY FIX: Normalize by 1/√2 per stage for isometry
        # This makes WHT unitary (eigenvalues λ = ±1)
        a = a / jnp.sqrt(2.0)

        h *= 2

    return a.flatten()  # No final normalization needed


@jax.jit
def ifwht(a: jnp.ndarray, n: Optional[int] = None) -> jnp.ndarray:
    """
    Inverse Fast Walsh-Hadamard Transform.

    With proper isometric normalization (1/√2 per stage), the WHT is
    SELF-INVERSE. The inverse transform is IDENTICAL to the forward transform.

    Mathematical Proof:
        - WHT matrix with 1/√2 normalization: H = (1/√2)^(log₂N) * H_unnormalized
        - H is unitary: H @ H^T = I
        - Since H is symmetric: H @ H = I
        - Therefore: H^(-1) = H (self-inverse)

    Args:
        a: WHT-transformed array
        n: Original array length (auto-detected if None, kept for API compatibility)

    Returns:
        Reconstructed spatial-domain array
    """
    # With isometric normalization, inverse is identical to forward
    return fwht(a)


# ============================================================================
# BATCHED WHT OPERATIONS (for neural networks)
# ============================================================================

@jax.jit
def fwht_batched(x: jnp.ndarray) -> jnp.ndarray:
    """
    Apply FWHT to batched inputs using vmap.

    Args:
        x: Input of shape (batch, seq_len, dim) or (batch, dim)

    Returns:
        WHT-transformed tensor of same shape

    Example:
        >>> x = jnp.ones((4, 8, 512))  # batch=4, seq=8, dim=512
        >>> x_wht = fwht_batched(x)
        >>> x_wht.shape
        (4, 8, 512)
    """
    # Determine number of batch dimensions
    if x.ndim == 2:
        # (batch, dim)
        return jax.vmap(fwht)(x)
    elif x.ndim == 3:
        # (batch, seq_len, dim)
        return jax.vmap(jax.vmap(fwht))(x)
    else:
        raise ValueError(f"fwht_batched expects 2D or 3D input, got shape {x.shape}")


@jax.jit
def ifwht_batched(x: jnp.ndarray) -> jnp.ndarray:
    """
    Apply inverse FWHT to batched inputs using vmap.

    Args:
        x: WHT-transformed input of shape (batch, seq_len, dim) or (batch, dim)

    Returns:
        Spatial-domain tensor of same shape
    """
    n = x.shape[-1]

    if x.ndim == 2:
        return jax.vmap(lambda a: ifwht(a, n))(x)
    elif x.ndim == 3:
        return jax.vmap(jax.vmap(lambda a: ifwht(a, n)))(x)
    else:
        raise ValueError(f"ifwht_batched expects 2D or 3D input, got shape {x.shape}")


# ============================================================================
# POWER-OF-2 UTILITIES
# ============================================================================

def check_power_of_two(n: int) -> bool:
    """
    Check if a number is a power of 2.

    WHT requires input dimensions to be powers of 2.

    Args:
        n: Integer to check

    Returns:
        bool: True if n is a power of 2
    """
    return n > 0 and (n & (n - 1)) == 0


def nearest_power_of_two(n: int, direction: str = 'up') -> int:
    """
    Find nearest power of 2 to a given number.

    Args:
        n: Input number
        direction: 'up' (round up) or 'down' (round down)

    Returns:
        Nearest power of 2
    """
    if n <= 0:
        return 1

    if check_power_of_two(n):
        return n

    if direction == 'up':
        return 2 ** (n - 1).bit_length()
    else:  # down
        return 2 ** ((n - 1).bit_length() - 1)


@jax.jit
def pad_to_power_of_two(vec: jnp.ndarray) -> jnp.ndarray:
    """
    Pad vector to nearest power of 2 for WHT compatibility.

    Pads with zeros on the right side.

    Args:
        vec: Input vector (JAX array)

    Returns:
        Padded vector with length = power of 2
    """
    n = len(vec)

    if check_power_of_two(n):
        return vec

    target_n = nearest_power_of_two(n, direction='up')
    padding = target_n - n

    return jnp.pad(vec, (0, padding), mode='constant', constant_values=0)


@jax.jit
def unpad_from_power_of_two(vec: jnp.ndarray, original_length: int) -> jnp.ndarray:
    """
    Remove padding added by pad_to_power_of_two.

    Args:
        vec: Padded vector
        original_length: Length before padding

    Returns:
        Unpadded vector of original length
    """
    return vec[:original_length]


# ============================================================================
# SPARSITY ANALYSIS
# ============================================================================

@jax.jit
def hoyers_sparsity(vec: jnp.ndarray) -> jnp.ndarray:
    """
    Hoyer's sparsity measure.

    Sparsity ranges from 0 (dense) to 1 (maximally sparse).
    A sparse vector has most of its mass concentrated in few components.

    Formula: (√n - L1/L2) / (√n - 1)
    where n = dimensionality, L1 = sum of abs values, L2 = euclidean norm

    Args:
        vec: Input vector (JAX array)

    Returns:
        Sparsity score in [0, 1] (as JAX scalar)
    """
    vec = jnp.array(vec)
    n = len(vec)
    l1 = jnp.sum(jnp.abs(vec))
    l2 = jnp.linalg.norm(vec)

    # Handle edge case where l2 is zero
    l2 = jnp.maximum(l2, 1e-10)

    sparsity = (jnp.sqrt(n) - (l1 / l2)) / (jnp.sqrt(n) - 1)
    return sparsity


@jax.jit
def compute_wht_sparsity(activations: jnp.ndarray) -> float:
    """
    Compute average Hoyer's sparsity across batch of WHT-transformed activations.

    Used in training loss to encourage sparse spectral representations.

    Args:
        activations: WHT-domain activations, shape (batch, seq_len, dim) or (batch, dim)

    Returns:
        Average sparsity across batch
    """
    # Flatten batch dimensions
    if activations.ndim == 3:
        activations = activations.reshape(-1, activations.shape[-1])

    # Compute sparsity for each sample
    sparsities = jax.vmap(hoyers_sparsity)(activations)

    return jnp.mean(sparsities)  # Return JAX array, not Python float


# ============================================================================
# SEQUENCY ANALYSIS
# ============================================================================

def compute_sequency_bands(wht_spectrum: jnp.ndarray, num_bands: int = 4) -> dict:
    """
    Divide WHT spectrum into sequency bands.

    Sequency = switching rate (analogous to frequency in FFT).
    Low sequency = stable signals
    High sequency = rapidly switching signals

    Args:
        wht_spectrum: WHT-transformed vector
        num_bands: Number of bands to divide spectrum into

    Returns:
        dict: Energy in each band
            {
                'band_0': energy_low,
                'band_1': energy_mid_low,
                ...
            }
    """
    wht_spectrum = jnp.array(wht_spectrum)
    n = len(wht_spectrum)
    band_size = n // num_bands

    bands = {}
    for i in range(num_bands):
        start = i * band_size
        end = (i + 1) * band_size if i < num_bands - 1 else n

        band_energy = jnp.sum(wht_spectrum[start:end] ** 2)
        bands[f'band_{i}'] = float(band_energy)

    return bands


def analyze_wht_distribution(wht_spectrum: jnp.ndarray) -> dict:
    """
    Comprehensive analysis of WHT spectrum.

    Returns various statistics about the spectral distribution.

    Args:
        wht_spectrum: WHT-transformed vector

    Returns:
        dict: Analysis results
            {
                'sparsity': Hoyer's sparsity score,
                'energy_concentration': % of energy in top 10% components,
                'sequency_bands': Energy distribution across bands,
                'peak_sequency': Index of maximum component,
                'mean_magnitude': Average absolute magnitude,
                'std_magnitude': Standard deviation of magnitudes
            }
    """
    wht_spectrum = jnp.array(wht_spectrum)
    n = len(wht_spectrum)

    # Sparsity
    sparsity = float(hoyers_sparsity(wht_spectrum))

    # Energy concentration (what % of energy is in top 10% of components)
    sorted_energies = jnp.sort(wht_spectrum ** 2)[::-1]
    top_k = max(1, n // 10)  # Top 10%
    total_energy = jnp.sum(sorted_energies)
    top_energy = jnp.sum(sorted_energies[:top_k])
    energy_concentration = float(top_energy / total_energy) if total_energy > 0 else 0.0

    # Sequency bands
    sequency_bands = compute_sequency_bands(wht_spectrum)

    # Peak sequency (index of maximum magnitude component)
    peak_sequency = int(jnp.argmax(jnp.abs(wht_spectrum)))

    # Statistics
    mean_magnitude = float(jnp.mean(jnp.abs(wht_spectrum)))
    std_magnitude = float(jnp.std(jnp.abs(wht_spectrum)))

    return {
        'sparsity': float(sparsity),
        'energy_concentration': energy_concentration,
        'sequency_bands': sequency_bands,
        'peak_sequency': peak_sequency,
        'mean_magnitude': mean_magnitude,
        'std_magnitude': std_magnitude,
        'total_energy': float(total_energy)
    }


# ============================================================================
# VALIDATION UTILITIES
# ============================================================================

def validate_wht_inverse(vec: jnp.ndarray, tolerance: float = 1e-5) -> bool:
    """
    Validate that WHT is self-inverse (true isometry).

    With proper 1/√2 per-stage normalization:
    fwht(fwht(x)) = x  (exactly, no scaling needed)

    This verifies the UNITARY property of the transform.

    Args:
        vec: Test vector (should have power-of-2 length)
        tolerance: Numerical tolerance for comparison

    Returns:
        bool: True if inverse property holds
    """
    vec = jnp.array(vec)

    if not check_power_of_two(len(vec)):
        vec = pad_to_power_of_two(vec)

    # Apply WHT twice - should recover original exactly
    transformed = fwht(vec)
    reconstructed = fwht(transformed)

    # With isometric normalization, fwht(fwht(x)) = x (NO scaling needed)
    max_error = jnp.max(jnp.abs(reconstructed - vec))

    return float(max_error) < tolerance


# ============================================================================
# HYPERVECTOR GENERATION (for testing)
# ============================================================================

def generate_hypervector(key: jax.random.PRNGKey, dim: int) -> jnp.ndarray:
    """
    Generate a bipolar hypervector (-1, +1) for logic experiments.

    In hyperdimensional computing, bipolar vectors are used to represent
    binary states. -1 represents False, +1 represents True.

    Args:
        key: JAX random key
        dim: Dimensionality (should be power of 2 for FWHT)

    Returns:
        Bipolar hypervector of shape (dim,) with values in {-1, +1}
    """
    return random.choice(key, jnp.array([-1.0, 1.0]), shape=(dim,))


# ============================================================================
# TESTING & VALIDATION
# ============================================================================

def test_wht_utils():
    """
    Test suite for WHT utilities.

    Validates:
    1. FWHT inverse property
    2. Sparsity measure on known vectors
    3. Power-of-2 utilities
    4. Sequency analysis
    5. Batched operations
    """
    print("="*80)
    print(" WHT UTILITIES TEST SUITE (JAX)")
    print("="*80)

    # Test 1: FWHT inverse property
    print("\n[Test 1] FWHT Inverse Property")
    key = random.PRNGKey(42)
    test_vec = generate_hypervector(key, 1024)

    is_valid = validate_wht_inverse(test_vec)
    print(f"  WHT is self-inverse: {is_valid}")
    assert is_valid, "FWHT inverse property failed!"

    # Test 2: Sparsity measure
    print("\n[Test 2] Hoyer's Sparsity Measure")
    dense_vec = jnp.ones(1024)  # All ones = maximally dense
    sparse_vec = jnp.zeros(1024).at[0].set(1.0)  # Single spike = maximally sparse

    sparsity_dense = float(hoyers_sparsity(dense_vec))
    sparsity_sparse = float(hoyers_sparsity(sparse_vec))

    print(f"  Dense vector (all ones) sparsity: {sparsity_dense:.6f}")
    print(f"  Sparse vector (single spike) sparsity: {sparsity_sparse:.6f}")
    assert sparsity_sparse > sparsity_dense, "Sparsity measure inverted!"

    # Test 3: Power-of-2 utilities
    print("\n[Test 3] Power-of-2 Utilities")
    test_cases = [1024, 1000, 2048, 2050]
    for n in test_cases:
        is_pow2 = check_power_of_two(n)
        nearest_up = nearest_power_of_two(n, 'up')
        nearest_down = nearest_power_of_two(n, 'down')
        print(f"  n={n}: power_of_2={is_pow2}, nearest_up={nearest_up}, nearest_down={nearest_down}")

    # Test 4: Sequency analysis
    print("\n[Test 4] Sequency Analysis")
    test_vec = generate_hypervector(random.PRNGKey(123), 2048)
    wht_test = fwht(test_vec)

    analysis = analyze_wht_distribution(wht_test)
    print(f"  Sparsity: {analysis['sparsity']:.4f}")
    print(f"  Energy concentration (top 10%): {analysis['energy_concentration']:.4f}")
    print(f"  Peak sequency index: {analysis['peak_sequency']}")
    print(f"  Sequency bands:")
    for band, energy in analysis['sequency_bands'].items():
        print(f"    {band}: {energy:.6f}")

    # Test 5: Batched operations
    print("\n[Test 5] Batched Operations (vmap)")
    batch_2d = jnp.ones((4, 512))  # (batch, dim)
    batch_3d = jnp.ones((4, 8, 512))  # (batch, seq, dim)

    wht_2d = fwht_batched(batch_2d)
    wht_3d = fwht_batched(batch_3d)

    print(f"  2D batch: {batch_2d.shape} → {wht_2d.shape}")
    print(f"  3D batch: {batch_3d.shape} → {wht_3d.shape}")

    # Verify inverse
    reconstructed_2d = ifwht_batched(wht_2d)
    reconstructed_3d = ifwht_batched(wht_3d)

    error_2d = jnp.max(jnp.abs(reconstructed_2d - batch_2d))
    error_3d = jnp.max(jnp.abs(reconstructed_3d - batch_3d))

    print(f"  2D reconstruction error: {error_2d:.2e}")
    print(f"  3D reconstruction error: {error_3d:.2e}")

    assert error_2d < 1e-5, "2D batch reconstruction failed!"
    assert error_3d < 1e-5, "3D batch reconstruction failed!"

    print("\n" + "="*80)
    print(" ALL TESTS PASSED ✓")
    print("="*80)


if __name__ == "__main__":
    test_wht_utils()
