#!/usr/bin/env python3
"""
Walsh-Hadamard Transform for Spectral Binary LLM
V4: Optimized for JAX compilation using jax.lax.fori_loop (fixed iteration count)

The WHT is a unitary (orthogonal) transform that:
- Preserves energy: ||WHT(x)||² = ||x||²
- Is self-inverse: WHT(WHT(x)) = x
- Has O(N log N) complexity
"""

import jax
import jax.numpy as jnp
from jax import lax
from typing import Tuple
from functools import partial


def fwht_single_stage(h: int, x: jnp.ndarray) -> jnp.ndarray:
    """Single butterfly stage of WHT."""
    n = x.shape[-1]
    # Reshape: (batch, n) -> (batch, n/2h, 2, h)
    x_reshaped = x.reshape(x.shape[0], n // (2 * h), 2, h)
    
    a = x_reshaped[:, :, 0, :]  # First half of each butterfly group
    b = x_reshaped[:, :, 1, :]  # Second half
    
    factor = 1.0 / jnp.sqrt(2.0)
    sum_term = (a + b) * factor
    diff_term = (a - b) * factor
    
    # Stack and reshape back
    x_new = jnp.stack([sum_term, diff_term], axis=2)
    return x_new.reshape(x.shape[0], n)


def fwht_impl(x: jnp.ndarray) -> jnp.ndarray:
    """
    Fast Walsh-Hadamard Transform with isometric normalization.
    Uses vectorized butterfly operations for fast JAX compilation.
    
    Args:
        x: Input array, last dimension must be power of 2
    
    Returns:
        Transformed array with same shape
    """
    n = x.shape[-1]  # This is a Python int, not a JAX array
    
    # Ensure float32
    x = x.astype(jnp.float32)
    
    # Store original shape
    orig_shape = x.shape
    
    # Flatten to 2D: (batch, n)
    x = x.reshape(-1, n)
    
    # Number of stages = log2(n) - computed as pure Python
    num_stages = n.bit_length() - 1  # e.g., 1024.bit_length() - 1 = 10
    
    # Apply each stage with increasing h (1, 2, 4, 8, ...)
    h = 1
    for _ in range(num_stages):
        x = fwht_single_stage(h, x)
        h *= 2
    
    return x.reshape(orig_shape)


# JIT compile with static argnums for the dimension
@partial(jax.jit, static_argnums=())
def fwht(x: jnp.ndarray) -> jnp.ndarray:
    """JIT-compiled Fast Walsh-Hadamard Transform."""
    return fwht_impl(x)


@partial(jax.jit, static_argnums=())
def ifwht(x: jnp.ndarray) -> jnp.ndarray:
    """Inverse WHT (self-inverse with isometric normalization)."""
    return fwht_impl(x)


@jax.jit
def fwht_2d(x: jnp.ndarray) -> jnp.ndarray:
    """2D Walsh-Hadamard Transform for weight matrices."""
    x = fwht(x)
    x = fwht(x.T).T
    return x


@jax.jit
def ifwht_2d(x: jnp.ndarray) -> jnp.ndarray:
    """Inverse 2D WHT."""
    return fwht_2d(x)


def pad_to_power_of_2(x: jnp.ndarray, axis: int = -1) -> Tuple[jnp.ndarray, int]:
    """Pad array to power of 2 along specified axis."""
    size = x.shape[axis]
    next_power = 1 << (size - 1).bit_length()  # Faster than 2**ceil(log2)
    
    if next_power == size:
        return x, size
    
    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (0, next_power - size)
    
    x_padded = jnp.pad(x, pad_width, mode='constant', constant_values=0)
    return x_padded, size


def unpad_from_power_of_2(x: jnp.ndarray, orig_size: int, axis: int = -1) -> jnp.ndarray:
    """Remove padding added by pad_to_power_of_2."""
    slices = [slice(None)] * x.ndim
    slices[axis] = slice(0, orig_size)
    return x[tuple(slices)]


# Batch processing via vmap
fwht_batched = jax.vmap(fwht, in_axes=0, out_axes=0)
ifwht_batched = jax.vmap(ifwht, in_axes=0, out_axes=0)
fwht_2d_batched = jax.vmap(fwht_2d, in_axes=0, out_axes=0)
ifwht_2d_batched = jax.vmap(ifwht_2d, in_axes=0, out_axes=0)


if __name__ == "__main__":
    # Quick test
    import time
    
    print("Testing WHT implementation...")
    
    # Test energy preservation
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (4, 128, 1024))  # Batch, Seq, Dim
    
    print(f"Input shape: {x.shape}")
    
    # Time compilation
    start = time.time()
    x_wht = fwht_batched(x)
    x_wht.block_until_ready()
    print(f"First call (compile): {time.time() - start:.3f}s")
    
    # Time execution
    start = time.time()
    for _ in range(100):
        x_wht = fwht_batched(x)
    x_wht.block_until_ready()
    print(f"100 calls: {time.time() - start:.3f}s")
    
    # Energy check
    energy_in = jnp.sum(x ** 2)
    energy_out = jnp.sum(x_wht ** 2)
    print(f"Energy in: {energy_in:.4f}, out: {energy_out:.4f}, ratio: {energy_out/energy_in:.6f}")
    
    # Self-inverse check
    x_rec = fwht_batched(x_wht)
    reconstruction_error = jnp.max(jnp.abs(x - x_rec))
    print(f"Max reconstruction error: {reconstruction_error:.2e}")
    
    print("✓ WHT test passed!" if reconstruction_error < 1e-5 else "✗ WHT test FAILED")
