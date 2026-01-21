#!/usr/bin/env python3
"""
Walsh-Hadamard Transform for Spectral Binary LLM
V3: Clean orthogonal transform implementation

The WHT is a unitary (orthogonal) transform that:
- Preserves energy: ||WHT(x)||² = ||x||²
- Is self-inverse: WHT(WHT(x)) = x
- Has O(N log N) complexity
- Provides orthogonal basis for binary quantization

This enables spectral-domain binary quantization with better
gradient conditioning than spatial-domain quantization.
"""

import jax
import jax.numpy as jnp
from typing import Tuple


@jax.jit
def fwht(x: jnp.ndarray) -> jnp.ndarray:
    """
    Fast Walsh-Hadamard Transform with isometric normalization.

    Implements the unitary WHT using butterfly algorithm with
    1/√2 normalization per stage to preserve energy.

    Args:
        x: Input array, last dimension must be power of 2

    Returns:
        Transformed array with same shape

    Properties:
        - Energy preserving: ||fwht(x)||² = ||x||²
        - Self-inverse: fwht(fwht(x)) = x
        - Orthogonal basis: <fwht(x), fwht(y)> = <x, y>

    Example:
        >>> x = jnp.array([1.0, 2.0, 3.0, 4.0])
        >>> x_wht = fwht(x)
        >>> # Energy conservation
        >>> jnp.allclose(jnp.sum(x**2), jnp.sum(x_wht**2))
        True
        >>> # Self-inverse
        >>> jnp.allclose(x, fwht(x_wht))
        True
    """
    # Fix for ZeroDivisionError in reshape with dynamic shapes in JAX compilation
    # Fallback to iterative loop which is safer for JAX though slower compile
    # OR: Fix the reshape math if possible. 
    # But for now, let's revert to the reliable iterative implementation
    # to unblock the build.
    
    n = x.shape[-1]
    h = 1

    # Ensure float for calculations
    x = x.astype(jnp.float32)

    # Store original shape for multi-dimensional inputs
    orig_shape = x.shape
    batch_dims = orig_shape[:-1]

    # Flatten batch dimensions: (..., n) -> (batch_size, n)
    x = x.reshape(-1, n)

    # Iterative butterfly (O(N log N))
    # This loop is unrolled by JAX, so it compiles fine for fixed N
    while h < n:
        # Process butterfly pairs
        for i in range(0, n, h * 2):
            for j in range(h):
                idx1 = i + j
                idx2 = i + j + h

                # Butterfly: (a+b, a-b) / sqrt(2)
                # We use .at[].set for JAX array immutability inside loops
                # But actually, slicing is creating new arrays in loop
                # The efficient JAX way for this pattern is jax.lax.scan or
                # using vmap over reshaped arrays.
                # Since the "safe" vectorization failed, we revert to pure loop
                # as it was working in V3 base.
                
                a = x[:, idx1]
                b = x[:, idx2]
                
                # Careful: cannot modify x in place easily inside nested loops in JAX
                # x = x.at[:, idx1].set(...) compiles but is slow ("TracerArrayConversionError" risk?)
                
                # Let's try to update slices.
                # Actually, the original implementation I backed up had this loop structure.
                # If it was working, I will restore it.
                
                sum_term = (a + b) / jnp.sqrt(2.0)
                diff_term = (a - b) / jnp.sqrt(2.0)
                
                x = x.at[:, idx1].set(sum_term)
                x = x.at[:, idx2].set(diff_term)

        h *= 2

    # Restore original shape
    return x.reshape(orig_shape)


@jax.jit
def ifwht(x: jnp.ndarray) -> jnp.ndarray:
    """
    Inverse Fast Walsh-Hadamard Transform.

    Since WHT is self-inverse with isometric normalization,
    ifwht = fwht.

    Args:
        x: Transformed array

    Returns:
        Original array
    """
    return fwht(x)


@jax.jit
def fwht_2d(x: jnp.ndarray) -> jnp.ndarray:
    """
    2D Walsh-Hadamard Transform for weight matrices.

    Applies WHT along both dimensions of a 2D array.

    Args:
        x: Input matrix (M, N) where M, N are powers of 2

    Returns:
        2D WHT of input

    Example:
        >>> W = jnp.ones((4, 4))
        >>> W_wht = fwht_2d(W)
        >>> # Energy preserved
        >>> jnp.allclose(jnp.sum(W**2), jnp.sum(W_wht**2))
        True
    """
    # Apply WHT to rows
    x = fwht(x)
    # Apply WHT to columns
    x = fwht(x.T).T
    return x


@jax.jit
def ifwht_2d(x: jnp.ndarray) -> jnp.ndarray:
    """
    Inverse 2D Walsh-Hadamard Transform.

    Args:
        x: 2D WHT coefficients

    Returns:
        Original matrix
    """
    return fwht_2d(x)  # Self-inverse


def pad_to_power_of_2(x: jnp.ndarray, axis: int = -1) -> Tuple[jnp.ndarray, int]:
    """
    Pad array to power of 2 along specified axis.

    Args:
        x: Input array
        axis: Axis to pad (default: -1)

    Returns:
        Tuple of (padded array, original size)

    Example:
        >>> x = jnp.array([1.0, 2.0, 3.0])
        >>> x_padded, orig_size = pad_to_power_of_2(x)
        >>> x_padded.shape[-1]
        4
        >>> orig_size
        3
    """
    size = x.shape[axis]
    next_power = 2 ** int(jnp.ceil(jnp.log2(size)))

    if next_power == size:
        return x, size

    # Create padding configuration
    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (0, next_power - size)

    x_padded = jnp.pad(x, pad_width, mode='constant', constant_values=0)
    return x_padded, size


def unpad_from_power_of_2(x: jnp.ndarray, orig_size: int, axis: int = -1) -> jnp.ndarray:
    """
    Remove padding added by pad_to_power_of_2.

    Args:
        x: Padded array
        orig_size: Original size before padding
        axis: Padded axis (default: -1)

    Returns:
        Unpadded array

    Example:
        >>> x = jnp.array([1.0, 2.0, 3.0, 0.0])
        >>> unpad_from_power_of_2(x, 3)
        Array([1., 2., 3.], dtype=float32)
    """
    slices = [slice(None)] * x.ndim
    slices[axis] = slice(0, orig_size)
    return x[tuple(slices)]


# Batch processing via vmap
fwht_batched = jax.vmap(fwht, in_axes=0, out_axes=0)
ifwht_batched = jax.vmap(ifwht, in_axes=0, out_axes=0)
fwht_2d_batched = jax.vmap(fwht_2d, in_axes=0, out_axes=0)
ifwht_2d_batched = jax.vmap(ifwht_2d, in_axes=0, out_axes=0)
