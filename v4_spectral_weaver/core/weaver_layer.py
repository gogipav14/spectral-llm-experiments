"""
Spectral Weaver Layer V4.1
Core primitive: Fuses Spectral Transforms, 1-Bit Quantization, and Flux Limiters.

Key improvements over V4.0:
- Uses vectorized WHT for fast compilation
- Proper STE gradient flow for binary weights
- Reduced memory via on-the-fly computation
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional

# Use the optimized WHT from v4
from v4_spectral_weaver.core.wht_transform_v4 import fwht, ifwht


@jax.custom_vjp
def spectral_binary_matmul(x_wht: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
    """
    Binary matmul in spectral domain: x_wht @ binarize(w)
    
    Forward: Computes x_wht @ (sign(w) * scale)
    Backward: Van Leer limited gradients for x, STE for w
    """
    scale = jnp.mean(jnp.abs(w))
    w_bin = jnp.sign(w) * scale
    return x_wht @ w_bin


def spectral_binary_matmul_fwd(x_wht: jnp.ndarray, w: jnp.ndarray):
    """Forward pass - saves minimal residuals."""
    scale = jnp.mean(jnp.abs(w))
    w_bin = jnp.sign(w) * scale
    y = x_wht @ w_bin
    
    # Save only what's needed for backward (no binary weights stored separately)
    return y, (x_wht, w, scale)


def spectral_binary_matmul_bwd(res, g):
    """
    Backward pass with Van Leer Flux Limiter.
    
    Van Leer limiter: φ(r) = 2 / (1 + r)
    where r = |gradient| / |signal|
    
    This damps gradient shocks at 1-bit discontinuities while
    preserving smooth gradient flow.
    """
    x_wht, w, scale = res
    
    # Recompute w_bin (cheaper than storing)
    w_bin = jnp.sign(w) * scale
    
    # --- Gradient w.r.t. x_wht (with Van Leer limiting) ---
    grad_x_wht = g @ w_bin.T
    
    # Van Leer Flux Limiter
    epsilon = 1e-6
    alpha = 0.1  # Global energy mixing factor
    
    global_energy = jnp.mean(jnp.abs(x_wht))
    signal_mag = jnp.abs(x_wht) + epsilon + alpha * global_energy
    grad_mag = jnp.abs(grad_x_wht)
    
    r = grad_mag / signal_mag
    phi = 2.0 / (1.0 + r)
    
    # Apply limiter
    grad_x_wht_limited = grad_x_wht * phi
    
    # --- Gradient w.r.t. w (STE: treat sign as identity) ---
    # d(w_bin)/dw ≈ scale (STE approximation)
    # grad_w = x_wht.T @ g * scale, but we want grad w.r.t original w
    # Using STE: grad_w ≈ x_wht.T @ g (gradient flows through as if identity)
    grad_w = jnp.einsum('...i,...j->ij', x_wht, g)
    
    return grad_x_wht_limited, grad_w

spectral_binary_matmul.defvjp(spectral_binary_matmul_fwd, spectral_binary_matmul_bwd)


class SpectralWeaverLayer(nn.Module):
    """
    Fused layer: WHT -> 1-bit Projection -> Scaling
    
    Memory-optimized design:
    - WHT is checkpointed (recomputed on backward)
    - Binary weights computed on-the-fly
    - Van Leer limiting prevents gradient explosions
    """
    features: int
    use_bias: bool = False
    
    @nn.compact
    def __call__(self, x):
        in_features = x.shape[-1]
        out_features = self.features
        
        # Pad to power of 2 for WHT
        n_padded = 1 << (in_features - 1).bit_length()
        
        if n_padded > in_features:
            pad_width = [(0, 0)] * (x.ndim - 1) + [(0, n_padded - in_features)]
            x_padded = jnp.pad(x, pad_width)
        else:
            x_padded = x
        
        # Initialize weights
        w_init = nn.initializers.lecun_normal()
        w = self.param('kernel', w_init, (n_padded, out_features))
        
        # Apply WHT with checkpointing (recompute on backward to save memory)
        wht_checkpointed = jax.checkpoint(fwht)
        x_wht = wht_checkpointed(x_padded)
        
        # Binary matmul with Van Leer limited backward
        output = spectral_binary_matmul(x_wht, w)
        
        # Optional bias
        if self.use_bias:
            bias = self.param('bias', nn.initializers.zeros, (out_features,))
            output = output + bias
        
        # Variance scaling (Requirement D)
        output = output / jnp.sqrt(n_padded)
        
        return output


class SpectralWeaverLayerLite(nn.Module):
    """
    Lightweight version without WHT - just binary projection with STE.
    Use this if WHT overhead is too high for your use case.
    """
    features: int
    use_bias: bool = False
    
    @nn.compact
    def __call__(self, x):
        in_features = x.shape[-1]
        
        # Initialize weights
        w_init = nn.initializers.lecun_normal()
        w = self.param('kernel', w_init, (in_features, self.features))
        
        # Binary weights with STE
        scale = jnp.mean(jnp.abs(w))
        w_bin = w + jax.lax.stop_gradient(jnp.sign(w) * scale - w)
        
        # Standard matmul with binary weights
        output = x @ w_bin
        
        if self.use_bias:
            bias = self.param('bias', nn.initializers.zeros, (self.features,))
            output = output + bias
        
        # Variance scaling
        output = output / jnp.sqrt(in_features)
        
        return output
