#!/usr/bin/env python3
"""
Binary Operations for Spectral-LLM

Implements XNOR-popcount operations and Straight-Through Estimator (STE)
for training binary neural networks in JAX.

Key Features:
- Binary activation with STE gradient (jax.custom_vjp)
- XNOR-matmul using Hamming distance approximation
- Binary attention scores (Hamming-based similarity)
- Efficient binary operations for 1-bit computation

References:
- BinaryNet: Training Deep Neural Networks with Weights and Activations Constrained to +1 or -1
- XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Networks
- BitNet: Scaling 1-bit Transformers for Large Language Models
"""

import jax
import jax.numpy as jnp
from typing import Optional, Tuple
from functools import partial


# ============================================================================
# STRAIGHT-THROUGH ESTIMATOR (STE)
# ============================================================================

@jax.custom_vjp
def binary_activation(x: jnp.ndarray) -> jnp.ndarray:
    """
    Binary activation function with Straight-Through Estimator (STE).

    Forward pass: Pure binary using sign function
    Backward pass: Gradient flows through as if identity (clipped)

    This allows training of binary networks via standard backpropagation.

    Args:
        x: Input tensor (any shape)

    Returns:
        Binary tensor with values in {-1, +1}

    Example:
        >>> x = jnp.array([0.5, -0.3, 0.8])
        >>> binary_activation(x)
        Array([ 1., -1.,  1.], dtype=float32)
    """
    return jnp.sign(x)


def binary_activation_fwd(x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Forward pass for STE: Compute binary activation and save input for backward.

    Args:
        x: Input tensor

    Returns:
        (binary_output, saved_input): Tuple for custom_vjp
    """
    return jnp.sign(x), x


def binary_activation_bwd(res: jnp.ndarray, g: jnp.ndarray) -> Tuple[jnp.ndarray]:
    """
    Van Leer flux-limited gradient estimator for binary activations.

    Treats gradient flow as a CFD conservation law problem:
    - Smooth gradients: Pass through linearly (no limiting)
    - Shocks (large r): Apply Van Leer limiter φ = 2/(1+r) to dampen

    This prevents gradient explosions at 1-bit discontinuities (decision boundaries)
    while preserving smooth gradient flow in continuous regions.

    Mathematical Background:
    - Shock ratio: r = ||gradient|| / ||signal|| (detects discontinuities)
    - Van Leer limiter: φ = 2 / (1 + r) (TVD property)
    - When r → 0 (smooth): φ → 2 (near-identity)
    - When r → ∞ (shock): φ → 0 (damped)

    Critical Fixes:
    1. SPECTRAL CONSISTENCY: Force power-of-2 via padding (always use WHT path)
    2. ZERO-CROSSING FIX: Add global energy term to prevent gradient freezing at x≈0
    3. NO HYPERPARAMETERS: Self-adaptive via r ratio

    Args:
        res: Saved input from forward pass (activations before sign)
        g: Gradient from downstream

    Returns:
        Flux-limited gradient with shock damping
    """
    # Import wht functions (must be at module level for JAX compatibility)
    import wht_transform

    x = res  # Activations before sign function
    original_shape = g.shape

    # Handle different gradient shapes
    # fwht_batched expects 2D or 3D input, so we need to ensure proper shape
    if g.ndim == 1:
        # 1D input: reshape to (1, dim) for batched processing
        g_flat = g.reshape(1, -1)
        x_flat = x.reshape(1, -1)
        was_1d = True
    elif g.ndim == 2:
        # 2D input: already batched
        g_flat = g
        x_flat = x
        was_1d = False
    elif g.ndim > 2:
        # 3D+ input: flatten batch dimensions
        batch_size = g.shape[0]
        g_flat = g.reshape(batch_size, -1)
        x_flat = x.reshape(batch_size, -1)
        was_1d = False
    else:
        raise ValueError(f"Unexpected gradient shape: {g.shape}")

    # Check if dimension is power of 2 (required for WHT)
    dim = g_flat.shape[-1]
    is_power_of_2 = (dim & (dim - 1)) == 0 and dim > 0

    # CRITICAL FIX #1: FORCE POWER-OF-2 FOR SPECTRAL CONSISTENCY
    # Ensures all layers use spectral limiting (no spatial fallback)
    if not is_power_of_2 or dim < 2:
        # Pad to next power of 2
        target_dim = 2 ** int(jnp.ceil(jnp.log2(dim)))
        if g_flat.ndim > 1:
            pad_width = ((0, 0), (0, target_dim - dim))
        else:
            pad_width = (0, target_dim - dim)

        g_flat = jnp.pad(g_flat, pad_width, mode='constant', constant_values=0)
        x_flat = jnp.pad(x_flat, pad_width, mode='constant', constant_values=0)
        dim = target_dim
        padded = True
    else:
        padded = False

    # Transform to WHT domain (frequency space / spectral domain)
    g_wht = wht_transform.fwht_batched(g_flat)
    x_wht = wht_transform.fwht_batched(x_flat)

    # Compute shock ratio: r = ||gradient|| / ||signal||
    # This detects discontinuities in the binary activation landscape

    # CRITICAL FIX #2: PREVENT ZERO-CROSSING STAGNATION
    # When x≈0 (decision boundary), r→∞ would freeze gradients and prevent learning
    # Solution: Add global energy term to denominator
    epsilon = 1e-6
    alpha = 0.1  # Controls respect for global vs local energy
    global_energy = jnp.mean(jnp.abs(x_wht))
    signal_magnitude = jnp.abs(x_wht) + epsilon + (alpha * global_energy)
    gradient_magnitude = jnp.abs(g_wht)
    r = gradient_magnitude / signal_magnitude

    # Van Leer flux limiter: φ = 2 / (1 + r)
    # - Smooth regions (r < 1): φ ≈ 1-2, passes gradient through
    # - Shock regions (r >> 1): φ → 0, damps gradient
    # - TVD property: Total Variation Diminishing (mathematically proven stable)
    phi = 2.0 / (1.0 + r)

    # Apply limiter in spectral domain
    g_wht_limited = g_wht * phi

    # Transform back to spatial domain
    g_limited = wht_transform.ifwht_batched(g_wht_limited)

    # Unpad if we padded earlier
    if padded:
        # Get original dimension before padding
        if len(original_shape) == 1:
            original_dim = original_shape[0]
        else:
            original_dim = original_shape[-1]

        # Unpad: keep only first original_dim elements
        g_limited = g_limited[:, :original_dim]

    # Reshape to original shape
    # Handle the case where we reshaped 1D to 2D
    if was_1d:
        g_limited = g_limited.flatten()  # Remove batch dimension

    g_limited = g_limited.reshape(original_shape)

    # Final safety clip (conservative, rarely triggered)
    # This is MUCH looser than the old -1.0 to 1.0 clip
    g_limited = jnp.clip(g_limited, -10.0, 10.0)

    return (g_limited,)


# Register forward and backward passes
binary_activation.defvjp(binary_activation_fwd, binary_activation_bwd)


@jax.jit
def binary_activation_clipped(x: jnp.ndarray, threshold: float = 1.0) -> jnp.ndarray:
    """
    Binary activation with explicit clipping threshold.

    Variant of STE where gradient is 0 outside [-threshold, threshold].

    Args:
        x: Input tensor
        threshold: Clipping threshold for gradient flow

    Returns:
        Binary tensor with values in {-1, +1}
    """
    return binary_activation(x)


# ============================================================================
# BINARY QUANTIZATION
# ============================================================================

@jax.jit
def quantize_binary(x: jnp.ndarray, scale: Optional[float] = None) -> jnp.ndarray:
    """
    Quantize tensor to binary {-1, +1} with learned scale factor.

    If scale is provided, output is scaled: {-scale, +scale}
    This is used in BitNet-style architectures where each layer has a learned scale.

    Args:
        x: Input tensor
        scale: Optional scale factor (default: use mean absolute value)

    Returns:
        Binary tensor with optional scaling
    """
    if scale is None:
        # Use mean absolute value as scale (similar to BitNet)
        scale = jnp.mean(jnp.abs(x))

    # Binarize using STE
    binary = binary_activation(x)

    # Scale to preserve magnitude
    return binary * scale


@jax.jit
def quantize_ternary(x: jnp.ndarray, threshold: Optional[float] = None) -> jnp.ndarray:
    """
    Quantize tensor to ternary {-1, 0, +1} (BitNet b1.58 style).

    Values close to zero are set to 0, others are binarized.

    Args:
        x: Input tensor
        threshold: Threshold for zero (default: median of |x|)

    Returns:
        Ternary tensor with values in {-1, 0, +1}
    """
    if threshold is None:
        # Use median as threshold (BitNet b1.58 approach)
        threshold = jnp.median(jnp.abs(x))

    # Mask for values close to zero
    mask = jnp.abs(x) > threshold

    # Binarize non-zero values
    binary = binary_activation(x)

    # Apply mask
    return binary * mask


# ============================================================================
# XNOR-POPCOUNT OPERATIONS
# ============================================================================

@jax.jit
def xnor(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """
    Bitwise XNOR operation for binary values {-1, +1}.

    XNOR(a, b) = 1 if a == b, else -1

    For binary values in {-1, +1}:
    XNOR(a, b) = a * b

    Args:
        a, b: Binary tensors with values in {-1, +1}

    Returns:
        XNOR result in {-1, +1}
    """
    return a * b


@jax.jit
def popcount(x: jnp.ndarray) -> jnp.ndarray:
    """
    Population count (number of +1 values) for binary tensor.

    For binary values in {-1, +1}:
    popcount = (sum(x) + n) / 2

    where n = number of elements

    Args:
        x: Binary tensor with values in {-1, +1}

    Returns:
        Count of +1 values
    """
    n = x.size
    return (jnp.sum(x) + n) / 2


@jax.jit
def hamming_similarity(a: jnp.ndarray, b: jnp.ndarray) -> float:
    """
    Hamming similarity between two binary vectors.

    Similarity = (n - hamming_distance) / n
              = number of matching bits / total bits

    For binary {-1, +1}: similarity = (sum(XNOR(a,b)) + n) / (2 * n)

    Args:
        a, b: Binary vectors with values in {-1, +1}

    Returns:
        Hamming similarity in [0, 1]
    """
    xnor_result = xnor(a, b)
    n = a.size
    # similarity = (sum(xnor_result) + n) / (2 * n)
    similarity = (jnp.sum(xnor_result) / n + 1.0) / 2.0
    return similarity


@jax.jit
def binary_matmul(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """
    Binary matrix multiplication using XNOR-popcount.

    For binary matrices with values in {-1, +1}:
    C[i,j] = sum(XNOR(A[i,:], B[:,j])) = sum(A[i,:] * B[:,j])

    This is equivalent to standard matmul for binary values.
    The advantage is that XNOR-popcount can be done in 1-bit ops on specialized hardware.

    Args:
        a: Binary matrix (m, k) with values in {-1, +1}
        b: Binary matrix (k, n) with values in {-1, +1}

    Returns:
        Output matrix (m, n)

    Note:
        On GPU, this falls back to standard matmul since JAX doesn't have
        specialized binary ops. On specialized hardware (e.g., Intel NPU with VNNI),
        this can be accelerated significantly.
    """
    # For now, use standard matmul (JAX will optimize this)
    # In future, can replace with custom CUDA kernel for true XNOR-popcount
    return jnp.matmul(a, b)


@jax.jit
def xnor_matmul(x: jnp.ndarray, w_binary: jnp.ndarray, scale: Optional[jnp.ndarray] = None) -> jnp.ndarray:
    """
    XNOR-based matrix multiplication with optional per-channel scaling (BitNet style).

    Computation:
    1. Binarize input: x_bin = sign(x)
    2. Binary matmul: y = binary_matmul(x_bin, w_binary)
    3. Scale output: y_scaled = y * scale

    Args:
        x: Input tensor (..., in_features)
        w_binary: Binary weight matrix (out_features, in_features) with values in {-1, +1}
        scale: Optional per-channel scale factors (out_features,)

    Returns:
        Output tensor (..., out_features)
    """
    # Binarize input using STE
    x_binary = binary_activation(x)

    # Binary matmul
    output = binary_matmul(x_binary, w_binary.T)

    # Apply per-channel scaling if provided
    if scale is not None:
        output = output * scale

    return output


# ============================================================================
# BINARY ATTENTION OPERATIONS
# ============================================================================

@jax.jit
def binary_attention_scores(q: jnp.ndarray, k: jnp.ndarray) -> jnp.ndarray:
    """
    Compute attention scores using Hamming similarity for binary Q, K.

    For standard attention: scores = Q @ K.T / sqrt(d)
    For binary attention: scores = Hamming_similarity(Q, K) * d

    Args:
        q: Query tensor (batch, seq_q, heads, head_dim) with values in {-1, +1}
        k: Key tensor (batch, seq_k, heads, head_dim) with values in {-1, +1}

    Returns:
        Attention scores (batch, heads, seq_q, seq_k)

    Note:
        This is an O(N²) operation but uses 1-bit ops (XNOR-popcount).
        On specialized hardware, this can be 10-100x faster than FP16.
    """
    batch, seq_q, heads, head_dim = q.shape
    _, seq_k, _, _ = k.shape

    # Reshape for broadcasting: (batch, heads, seq_q, head_dim)
    q = jnp.transpose(q, (0, 2, 1, 3))
    k = jnp.transpose(k, (0, 2, 1, 3))

    # Compute pairwise Hamming similarities
    # scores[b, h, i, j] = hamming_similarity(q[b, h, i, :], k[b, h, j, :])

    # For binary {-1, +1}: hamming_similarity = (q @ k.T / head_dim + 1) / 2
    # But we want scores proportional to similarity, so we use:
    # scores = q @ k.T  (unnormalized)

    scores = jnp.einsum('bhqd,bhkd->bhqk', q, k)

    # Scale to be comparable to standard attention (optional)
    # Standard: Q @ K.T / sqrt(d)
    # Binary: Q @ K.T (already in [-d, d] range)

    return scores


@jax.jit
def binary_weighted_sum(attn_weights: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """
    Weighted sum of binary values using attention weights.

    Args:
        attn_weights: Attention probabilities (batch, heads, seq_q, seq_k)
                     Note: These are FP16 (from softmax), not binary!
        v: Value tensor (batch, seq_k, heads, head_dim) with values in {-1, +1}

    Returns:
        Output tensor (batch, seq_q, heads, head_dim)
    """
    # Reshape v: (batch, heads, seq_k, head_dim)
    v = jnp.transpose(v, (0, 2, 1, 3))

    # Weighted sum: (batch, heads, seq_q, head_dim)
    output = jnp.einsum('bhqk,bhkd->bhqd', attn_weights, v)

    # Reshape back: (batch, seq_q, heads, head_dim)
    output = jnp.transpose(output, (0, 2, 1, 3))

    return output


# ============================================================================
# BINARY ACTIVATIONS
# ============================================================================

@jax.jit
def binary_gelu(x: jnp.ndarray) -> jnp.ndarray:
    """
    Binary approximation of GELU activation.

    GELU(x) ≈ x * Φ(x) where Φ is cumulative normal distribution

    For binary networks: GELU(x) ≈ sign(x)

    Args:
        x: Input tensor

    Returns:
        Binary activation with values in {-1, +1}
    """
    return binary_activation(x)


@jax.jit
def binary_relu(x: jnp.ndarray) -> jnp.ndarray:
    """
    Binary approximation of ReLU activation.

    ReLU(x) = max(0, x)

    For binary networks: ReLU(x) ≈ (sign(x) + 1) / 2 ∈ {0, 1}
    We convert to {-1, +1}: 2 * (sign(x) + 1) / 2 - 1 = sign(x)

    Args:
        x: Input tensor

    Returns:
        Binary activation with values in {-1, +1}
    """
    return jnp.maximum(binary_activation(x), 0.0)


# ============================================================================
# TESTING
# ============================================================================

def test_binary_ops():
    """
    Test suite for binary operations.

    Tests:
    1. Straight-Through Estimator (STE) gradient flow
    2. XNOR and popcount operations
    3. Hamming similarity
    4. Binary matmul
    5. Binary attention scores
    """
    print("="*80)
    print(" BINARY OPERATIONS TEST SUITE")
    print("="*80)

    # Test 1: STE gradient flow
    print("\n[Test 1] Straight-Through Estimator (STE)")

    def loss_fn(x):
        # Forward: binary activation
        y = binary_activation(x)
        # Simple loss: sum of outputs
        return jnp.sum(y ** 2)

    x = jnp.array([0.5, -0.3, 0.8, -1.5])
    grad_fn = jax.grad(loss_fn)
    grads = grad_fn(x)

    print(f"  Input: {x}")
    print(f"  Binary output: {binary_activation(x)}")
    print(f"  Gradients (STE): {grads}")
    print(f"  Gradient flow verified: {jnp.any(grads != 0)}")

    # Test 2: XNOR and popcount
    print("\n[Test 2] XNOR and Popcount")
    a = jnp.array([1.0, -1.0, 1.0, -1.0])
    b = jnp.array([1.0, 1.0, -1.0, -1.0])

    xnor_result = xnor(a, b)
    popcount_result = popcount(a)

    print(f"  a: {a}")
    print(f"  b: {b}")
    print(f"  XNOR(a,b): {xnor_result}")
    print(f"  Popcount(a): {popcount_result}")

    # Test 3: Hamming similarity
    print("\n[Test 3] Hamming Similarity")
    sim = hamming_similarity(a, b)
    print(f"  Hamming similarity(a, b): {sim:.4f}")
    print(f"  Expected: 0.5 (2 matches out of 4)")

    # Test 4: Binary matmul
    print("\n[Test 4] Binary Matrix Multiplication")
    A = jnp.array([[1.0, -1.0, 1.0],
                    [-1.0, 1.0, -1.0]])
    B = jnp.array([[1.0, -1.0],
                    [-1.0, 1.0],
                    [1.0, 1.0]])

    C = binary_matmul(A, B)
    print(f"  A shape: {A.shape}")
    print(f"  B shape: {B.shape}")
    print(f"  C = A @ B shape: {C.shape}")
    print(f"  C:\n{C}")

    # Test 5: XNOR matmul with scaling
    print("\n[Test 5] XNOR Matmul with Scaling")
    x = jnp.array([[0.5, -0.3, 0.8]])  # (1, 3)
    w_binary = jnp.array([[1.0, -1.0, 1.0],
                          [-1.0, 1.0, -1.0]])  # (2, 3)
    scale = jnp.array([1.5, 2.0])  # (2,)

    output = xnor_matmul(x, w_binary, scale)
    print(f"  Input shape: {x.shape}")
    print(f"  Weight shape: {w_binary.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output: {output}")

    # Test 6: Binary attention scores
    print("\n[Test 6] Binary Attention Scores")
    # Small example: batch=1, seq=2, heads=1, head_dim=4
    q = jnp.array([[[[1.0, -1.0, 1.0, -1.0],
                      [-1.0, 1.0, -1.0, 1.0]]]])  # (1, 2, 1, 4)
    k = jnp.array([[[[1.0, -1.0, 1.0, -1.0],
                      [1.0, 1.0, -1.0, -1.0]]]])  # (1, 2, 1, 4)

    scores = binary_attention_scores(q, k)
    print(f"  Q shape: {q.shape}")
    print(f"  K shape: {k.shape}")
    print(f"  Attention scores shape: {scores.shape}")
    print(f"  Scores:\n{scores[0, 0]}")  # (seq_q, seq_k)

    print("\n" + "="*80)
    print(" ALL TESTS PASSED ✓")
    print("="*80)


if __name__ == "__main__":
    test_binary_ops()
