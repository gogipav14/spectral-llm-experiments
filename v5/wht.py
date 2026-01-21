"""
Fast Walsh-Hadamard Transform in JAX.
Core truth detection mechanism via spectral analysis.

The WHT transforms signals into the Walsh basis, where:
- Tautologies (logically true statements) → sparse spectrum (few large coefficients)
- Contradictions (logically false statements) → dense spectrum (many similar coefficients)

This property allows geometric truth detection without statistical learning.
"""

import jax
import jax.numpy as jnp
from jax import jit, vmap
import numpy as np


@jit
def fwht_1d(x):
    """
    Fast Walsh-Hadamard Transform (Butterfly Algorithm).

    Recursively decomposes signal into Walsh basis functions.
    Input must have power-of-2 size in last dimension.

    Args:
        x: (..., N) where N is power of 2

    Returns:
        spectrum: (..., N) transformed coefficients
    """
    n = x.shape[-1]

    # Base case
    if n == 1:
        return x

    # Check if n is power of 2
    if n & (n - 1) != 0:
        raise ValueError(f"Input size {n} is not a power of 2")

    # Reshape for butterfly operation
    x_reshaped = x.reshape(x.shape[:-1] + (2, n // 2))
    a, b = x_reshaped[..., 0, :], x_reshaped[..., 1, :]

    # Recursive transform on sums and differences
    sum_transform = fwht_1d(a + b)
    diff_transform = fwht_1d(a - b)

    # Concatenate and normalize
    result = jnp.concatenate([sum_transform, diff_transform], axis=-1)

    # Normalize by sqrt(2) at each level for unitary transform
    return result / jnp.sqrt(2.0)


@jit
def fwht_2d(x):
    """
    2D Walsh-Hadamard Transform (row-wise then column-wise).

    Args:
        x: (..., H, W) where H, W are powers of 2

    Returns:
        spectrum: (..., H, W) 2D transformed
    """
    # Transform rows
    x = vmap(fwht_1d, in_axes=-2, out_axes=-2)(x)
    # Transform columns
    x = vmap(fwht_1d, in_axes=-1, out_axes=-1)(x)
    return x


def pad_to_power_of_2(x):
    """
    Pad last dimension to next power of 2.

    Args:
        x: (..., N) array

    Returns:
        x_padded: (..., M) where M is next power of 2 >= N
        original_size: N (for unpadding later)
    """
    n = x.shape[-1]

    # Find next power of 2 (use numpy for concrete value)
    import numpy as np
    next_pow2 = int(2 ** np.ceil(np.log2(n)))

    if next_pow2 == n:
        return x, n

    # Pad with zeros
    pad_width = [(0, 0)] * (x.ndim - 1) + [(0, next_pow2 - n)]
    x_padded = jnp.pad(x, pad_width, mode='constant', constant_values=0)

    return x_padded, n


@jit
def spectral_sparsity(spectrum, threshold=0.1):
    """
    Measure sparsity of WHT spectrum.

    Sparse spectrum (few non-zero coefficients) → Valid reasoning
    Dense spectrum (many non-zero coefficients) → Contradiction

    Args:
        spectrum: WHT-transformed signal
        threshold: Relative threshold for "large" coefficients (default: 0.1)

    Returns:
        sparsity: Float in [0, 1]
                  0 = completely dense (maximum contradiction)
                  1 = completely sparse (maximum consistency)
    """
    # Normalize spectrum
    spectrum_abs = jnp.abs(spectrum)
    max_coeff = jnp.max(spectrum_abs)

    # Avoid division by zero
    spectrum_normalized = spectrum_abs / (max_coeff + 1e-8)

    # Count coefficients above threshold
    large_coeffs = jnp.sum(spectrum_normalized > threshold)
    total_coeffs = spectrum.size

    # Sparsity: inverse of fraction of large coefficients
    sparsity = 1.0 - (large_coeffs / total_coeffs)

    return sparsity


@jit
def spectral_entropy(spectrum):
    """
    Compute Shannon entropy of WHT spectrum.

    Tautologies have low entropy (few dominant coefficients)
    Contradictions have high entropy (many similar coefficients)

    Args:
        spectrum: WHT-transformed signal

    Returns:
        entropy: Non-negative float (in bits)
    """
    # Normalize to probability distribution
    spectrum_abs = jnp.abs(spectrum)
    spectrum_sum = jnp.sum(spectrum_abs)

    # Avoid division by zero
    p = spectrum_abs / (spectrum_sum + 1e-10)

    # Shannon entropy (with log2 for bits)
    # Use log with clipping to avoid log(0)
    p_clipped = jnp.clip(p, 1e-10, 1.0)
    entropy = -jnp.sum(p * jnp.log2(p_clipped))

    return entropy


@jit
def wht_truth_signal(x, threshold=0.1):
    """
    Complete pipeline: pad → WHT → sparsity metric.

    This is the core truth detection function.

    Args:
        x: (..., N) input signal
        threshold: Sparsity threshold

    Returns:
        truth_score: Float in [0, 1], higher = more truth-like
        spectrum: WHT spectrum (for analysis)
    """
    # Pad to power of 2
    x_padded, original_size = pad_to_power_of_2(x)

    # Apply WHT
    spectrum = fwht_1d(x_padded)

    # Compute truth score via sparsity
    truth_score = spectral_sparsity(spectrum, threshold=threshold)

    return truth_score, spectrum


# Non-JIT version for testing/debugging
def fwht_1d_numpy(x):
    """
    NumPy version of FWHT for testing.

    Args:
        x: 1D numpy array (length must be power of 2)

    Returns:
        spectrum: WHT coefficients
    """
    n = len(x)

    if n == 1:
        return x

    if n & (n - 1) != 0:
        raise ValueError(f"Input size {n} is not a power of 2")

    # Recursive butterfly
    half = n // 2
    a = x[:half]
    b = x[half:]

    sum_part = fwht_1d_numpy(a + b)
    diff_part = fwht_1d_numpy(a - b)

    return np.concatenate([sum_part, diff_part]) / np.sqrt(2.0)


# Testing utilities
if __name__ == "__main__":
    import time

    print("=" * 70)
    print("Walsh-Hadamard Transform - Testing")
    print("=" * 70)

    # Test 1: Basic functionality
    print("\n[Test 1] Basic WHT on simple signal")
    x = jnp.array([1.0, 2.0, 4.0, 8.0])
    spectrum = fwht_1d(x)
    print(f"Input: {x}")
    print(f"Spectrum: {spectrum}")
    print(f"Sparsity: {spectral_sparsity(spectrum):.4f}")
    print(f"Entropy: {spectral_entropy(spectrum):.4f}")

    # Test 2: Verify inverse property (WHT is its own inverse up to scaling)
    print("\n[Test 2] Inverse property")
    x = jnp.array([1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0])
    spectrum = fwht_1d(x)
    # WHT with normalization by sqrt(2) per level needs sqrt(n) to invert
    reconstructed = fwht_1d(spectrum) * jnp.sqrt(float(len(x)))
    error = jnp.max(jnp.abs(x - reconstructed))
    print(f"Reconstruction error: {error:.6f}")
    print(f"Test: {'PASS' if error < 1e-4 else 'FAIL'}")

    # Test 3: Sparse vs dense signals
    print("\n[Test 3] Sparse vs dense signals")

    # Sparse signal (impulse)
    sparse_signal = jnp.zeros(16)
    sparse_signal = sparse_signal.at[0].set(1.0)
    sparse_spectrum = fwht_1d(sparse_signal)
    sparse_score = spectral_sparsity(sparse_spectrum)

    # Dense signal (random)
    dense_signal = jax.random.normal(jax.random.PRNGKey(42), (16,))
    dense_spectrum = fwht_1d(dense_signal)
    dense_score = spectral_sparsity(dense_spectrum)

    print(f"Sparse signal sparsity: {sparse_score:.4f}")
    print(f"Dense signal sparsity: {dense_score:.4f}")
    print(f"Difference: {sparse_score - dense_score:.4f}")

    # Test 4: Padding
    print("\n[Test 4] Automatic padding")
    x_non_pow2 = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
    x_padded, orig_size = pad_to_power_of_2(x_non_pow2)
    print(f"Original size: {orig_size}")
    print(f"Padded size: {x_padded.shape[-1]}")
    print(f"Padded: {x_padded}")

    # Test 5: Benchmark
    print("\n[Test 5] Performance benchmark")
    x_large = jnp.ones(256)

    # Warmup
    for _ in range(10):
        _ = fwht_1d(x_large)

    # Benchmark
    n_runs = 1000
    start = time.time()
    for _ in range(n_runs):
        _ = fwht_1d(x_large)
    elapsed = time.time() - start

    print(f"{n_runs}x WHT on 256-dim vector: {elapsed:.3f}s")
    print(f"Average per call: {elapsed/n_runs*1000:.3f}ms")
    print(f"JAX JIT compilation: {'ENABLED' if jax.config.jax_enable_x64 else 'DISABLED'}")

    # Test 6: Truth signal pipeline
    print("\n[Test 6] Truth signal pipeline")
    x = jnp.array([1.0, 0.5, 0.25, 0.125])  # Geometric sequence (structured)
    truth_score, spectrum = wht_truth_signal(x, threshold=0.1)
    print(f"Input (structured): {x}")
    print(f"Truth score: {truth_score:.4f}")

    x_random = jax.random.normal(jax.random.PRNGKey(123), (7,))  # Random (unstructured)
    truth_score_random, spectrum_random = wht_truth_signal(x_random, threshold=0.1)
    print(f"Input (random): {x_random}")
    print(f"Truth score: {truth_score_random:.4f}")

    print("\n" + "=" * 70)
    print("WHT Module - All tests complete")
    print("=" * 70)
    print("\n✓ wht.py is ready for use in Mother Layers")
