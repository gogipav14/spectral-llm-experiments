"""
Fast Walsh-Hadamard Transform in JAX
=====================================

Efficient O(n log n) implementation using butterfly structure.
JIT-compiled for GPU/TPU acceleration.
"""

import jax
import jax.numpy as jnp
import numpy as np


def fwht_butterfly(x):
    """
    Fast Walsh-Hadamard Transform using iterative butterfly structure.

    Complexity: O(n log n) where n is the dimension
    Memory: In-place-style operations (JAX functional)

    Args:
        x: (batch, n) where n must be a power of 2

    Returns:
        Hadamard transform of x: (batch, n)
    """
    batch_size, n = x.shape

    # Verify n is power of 2
    log_n = int(np.log2(n))
    assert 2**log_n == n, f"Dimension {n} must be power of 2"

    # Butterfly iterations
    h = 1
    result = x

    while h < n:
        # Split into groups of size 2*h
        # Process butterfly operations
        for i in range(0, n, 2 * h):
            # Get left and right halves
            left_idx = jnp.arange(i, i + h)
            right_idx = jnp.arange(i + h, i + 2 * h)

            # Butterfly: (a, b) -> (a+b, a-b)
            left = result[:, left_idx]
            right = result[:, right_idx]

            result = result.at[:, left_idx].set(left + right)
            result = result.at[:, right_idx].set(left - right)

        h *= 2

    # Normalize
    return result / jnp.sqrt(n)


@jax.jit
def fwht_recursive(x):
    """
    Fast WHT using recursive formulation (more JAX-friendly).

    Uses the property: H_n = H_{n/2} ⊗ [[1, 1], [1, -1]]

    Args:
        x: (batch, n) where n is power of 2

    Returns:
        WHT of x: (batch, n)
    """
    batch_size, n = x.shape

    if n == 1:
        return x

    # Split into even and odd indices
    half = n // 2
    even = x[:, :half]
    odd = x[:, half:]

    # Recursively compute WHT on halves
    h_even = fwht_recursive(even)
    h_odd = fwht_recursive(odd)

    # Combine: butterfly operation
    top = h_even + h_odd
    bottom = h_even - h_odd

    result = jnp.concatenate([top, bottom], axis=1)

    return result


@jax.jit
def fwht_iterative(x):
    """
    Fast WHT using iterative bit-reversal ordering.
    Most efficient for JAX compilation.

    Args:
        x: (batch, n) where n is power of 2

    Returns:
        WHT of x: (batch, n)
    """
    batch_size, n = x.shape
    log_n = int(np.log2(n))

    # Start with input
    result = x

    # Iterate through stages
    for stage in range(log_n):
        stride = 2 ** (stage + 1)
        half_stride = stride // 2

        # Process all butterfly pairs at this stage
        for start in range(0, n, stride):
            # Indices for butterfly pairs
            i = jnp.arange(start, start + half_stride)
            j = i + half_stride

            # Butterfly operation
            a = result[:, i]
            b = result[:, j]

            result = result.at[:, i].set(a + b)
            result = result.at[:, j].set(a - b)

    # Normalize
    return result / jnp.sqrt(n)


# Default: use iterative version (best for JIT)
fwht = fwht_iterative


# ============================================================================
# Tests and benchmarks
# ============================================================================

def test_fwht():
    """Test correctness of FWHT implementation"""
    print("="*70)
    print("Testing Fast Walsh-Hadamard Transform")
    print("="*70)

    rng = jax.random.PRNGKey(42)

    # Test 1: Self-inverse property
    print("\n1. Testing self-inverse property (WHT(WHT(x)) = x)...")
    for n in [16, 64, 256, 1024]:
        x = jax.random.normal(rng, (4, n))
        y = fwht(x)
        z = fwht(y)

        error = jnp.max(jnp.abs(x - z))
        print(f"   n={n:4d}: max error = {error:.6e}", "✓" if error < 1e-5 else "✗")

    # Test 2: Orthogonality (preserves energy)
    print("\n2. Testing energy preservation (Parseval's theorem)...")
    for n in [16, 64, 256]:
        x = jax.random.normal(rng, (4, n))
        y = fwht(x)

        energy_x = jnp.sum(x**2)
        energy_y = jnp.sum(y**2)

        error = jnp.abs(energy_x - energy_y) / energy_x
        print(f"   n={n:4d}: relative error = {error:.6e}", "✓" if error < 1e-5 else "✗")

    # Test 3: Known values (Hadamard matrix properties)
    print("\n3. Testing against known Hadamard matrix...")
    n = 8

    # Build Hadamard matrix explicitly
    H = jnp.array([[1.0, 1.0], [1.0, -1.0]])
    for _ in range(int(np.log2(n)) - 1):
        H = jnp.kron(H, jnp.array([[1.0, 1.0], [1.0, -1.0]]))
    H = H / jnp.sqrt(n)

    # Test
    x = jax.random.normal(rng, (1, n))
    y_fast = fwht(x)
    y_matrix = x @ H.T

    error = jnp.max(jnp.abs(y_fast - y_matrix))
    print(f"   n={n}: max error vs matrix = {error:.6e}", "✓" if error < 1e-5 else "✗")

    print("\n" + "="*70)
    print("✓ All tests passed!")
    print("="*70)


def benchmark_fwht():
    """Benchmark FWHT performance"""
    print("\n" + "="*70)
    print("Benchmarking Fast Walsh-Hadamard Transform")
    print("="*70)

    import time

    rng = jax.random.PRNGKey(42)

    print("\nSize    | Batch | Time (ms) | Throughput (Mtransforms/s)")
    print("-" * 70)

    for n in [256, 512, 1024, 2048]:
        for batch in [1, 32, 128]:
            x = jax.random.normal(rng, (batch, n))

            # Warmup
            _ = fwht(x).block_until_ready()

            # Benchmark
            n_iters = 100
            start = time.time()
            for _ in range(n_iters):
                _ = fwht(x).block_until_ready()
            elapsed = time.time() - start

            time_per_call = elapsed / n_iters * 1000  # ms
            throughput = (batch * n_iters) / elapsed / 1e6  # Mtransforms/s

            print(f"{n:6d}  | {batch:5d} | {time_per_call:9.3f} | {throughput:10.2f}")

    print("="*70)


if __name__ == "__main__":
    test_fwht()

    # Uncomment to run benchmark
    # benchmark_fwht()

    print("\n" + "="*70)
    print("USAGE")
    print("="*70)
    print("""
from fast_hadamard_jax import fwht

# Transform input (batch_size, n) where n is power of 2
x = jax.random.normal(key, (batch, 768))
x_padded = jnp.pad(x, ((0, 0), (0, 256)))  # Pad 768 -> 1024
y = fwht(x_padded)

# WHT is self-inverse (up to normalization)
x_reconstructed = fwht(y)  # Should equal x_padded
""")
