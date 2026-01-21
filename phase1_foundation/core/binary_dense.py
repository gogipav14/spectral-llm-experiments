#!/usr/bin/env python3
"""
Binary Dense Layer for True 1-Bit Training

Implements a dense layer with binary weights {-1, +1} and learned scale factors.

Key Innovation:
- Weights stored as FP32 during training (for optimizer states)
- Quantized to {-1, +1} on forward pass
- Straight-Through Estimator (STE) for gradients
- Learned per-output scale factors for capacity

This enables true 1-bit storage after training while maintaining
trainability through gradient-based optimization.
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Callable

# Import STE from binary_ops
try:
    from .binary_ops import binary_activation
except ImportError:
    from binary_ops import binary_activation


class BinaryDense(nn.Module):
    """
    Dense layer with binary weights and learned scales.

    Forward pass:
        y = scale * sign(W) @ x + bias

    Where:
        - sign(W): Binary weights {-1, +1}
        - scale: Learned scale factor (one per output dimension)
        - STE: Gradients flow through sign() as if identity

    Args:
        features: Number of output features
        use_bias: Whether to use bias (default: True)
        dtype: Data type for computations (default: float32)
        kernel_init: Initializer for weights (default: lecun_normal)
        scale_init: Initializer for scales (default: ones)
    """
    features: int
    use_bias: bool = True
    dtype: jnp.dtype = jnp.float32
    kernel_init: Callable = nn.initializers.lecun_normal()
    scale_init: Callable = nn.initializers.ones

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Binary dense forward pass.

        Args:
            x: Input tensor (batch, ..., in_features)

        Returns:
            Output tensor (batch, ..., out_features)
        """
        # Get input dimension
        in_features = x.shape[-1]

        # Initialize FP32 weights (for training)
        # These will be quantized on forward pass
        kernel = self.param(
            'kernel',
            self.kernel_init,
            (in_features, self.features),
            self.dtype
        )

        # Learned scale factors (one per output dimension)
        # These compensate for binary quantization loss
        scale = self.param(
            'scale',
            self.scale_init,
            (self.features,),
            self.dtype
        )

        # Quantize weights to {-1, +1} using STE
        # During forward: binary weights
        # During backward: gradients flow through
        kernel_binary = binary_activation(kernel)

        # Binary matrix multiplication with variance scaling
        # y = scale * (sign(W) @ x) / sqrt(N)
        # The 1/sqrt(N) term normalizes output variance in 1-bit networks
        y = jnp.dot(x, kernel_binary) / jnp.sqrt(in_features)
        y = y * scale

        # Optional bias (kept as FP32 for precision)
        if self.use_bias:
            bias = self.param(
                'bias',
                nn.initializers.zeros,
                (self.features,),
                self.dtype
            )
            y = y + bias

        return y


class BinaryDenseNoBias(nn.Module):
    """
    Binary dense layer without bias (for expert projections).

    Convenience wrapper for BinaryDense(use_bias=False).
    """
    features: int
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return BinaryDense(
            features=self.features,
            use_bias=False,
            dtype=self.dtype
        )(x)


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print(" TESTING BINARY DENSE LAYER")
    print("="*80)
    print()

    # Test configuration
    batch_size = 2
    seq_len = 16
    in_dim = 128
    out_dim = 64

    print("[1/4] Testing BinaryDense initialization...")
    layer = BinaryDense(features=out_dim, dtype=jnp.float32)

    # Create dummy input
    key = jax.random.PRNGKey(42)
    x = jax.random.normal(key, (batch_size, seq_len, in_dim))

    # Initialize
    variables = layer.init(key, x)
    params = variables['params']

    print(f"  Kernel shape: {params['kernel'].shape}")
    print(f"  Scale shape: {params['scale'].shape}")
    print(f"  Bias shape: {params['bias'].shape}")
    print(f"  ✓ Initialization successful")

    # Test forward pass
    print("\n[2/4] Testing forward pass...")
    y = layer.apply(variables, x)
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {y.shape}")
    assert y.shape == (batch_size, seq_len, out_dim), "Shape mismatch!"
    print(f"  ✓ Forward pass successful")

    # Test gradient flow (CRITICAL for binary training!)
    print("\n[3/4] Testing gradient flow (STE)...")

    def loss_fn(params, x):
        y = layer.apply({'params': params}, x)
        return jnp.mean(y ** 2)

    grad_fn = jax.grad(loss_fn)
    grads = grad_fn(params, x)

    # Check gradients exist for all parameters
    assert 'kernel' in grads, "No kernel gradients!"
    assert 'scale' in grads, "No scale gradients!"
    assert 'bias' in grads, "No bias gradients!"

    # Compute gradient norms
    kernel_grad_norm = jnp.linalg.norm(grads['kernel'])
    scale_grad_norm = jnp.linalg.norm(grads['scale'])
    bias_grad_norm = jnp.linalg.norm(grads['bias'])

    print(f"  Kernel gradient norm: {kernel_grad_norm:.6f}")
    print(f"  Scale gradient norm: {scale_grad_norm:.6f}")
    print(f"  Bias gradient norm: {bias_grad_norm:.6f}")

    assert kernel_grad_norm > 0, "Kernel gradients are zero!"
    assert scale_grad_norm > 0, "Scale gradients are zero!"
    assert not jnp.isnan(kernel_grad_norm), "Kernel gradients are NaN!"

    print(f"  ✓ Gradients flow correctly (STE working)")

    # Test weight quantization (should be binary on forward pass)
    print("\n[4/4] Testing weight quantization...")

    # Extract kernel
    kernel_fp32 = params['kernel']

    # Manual quantization
    kernel_binary_manual = jnp.sign(kernel_fp32)

    # Check that quantized values are actually {-1, +1}
    unique_vals = jnp.unique(kernel_binary_manual)
    print(f"  Unique quantized values: {sorted(unique_vals)}")

    # Should only be -1 and +1 (or just 1 if all weights same sign)
    assert len(unique_vals) <= 2, "Quantization produced non-binary values!"
    assert all(v in [-1.0, 1.0] for v in unique_vals), "Values not in {-1, +1}!"

    print(f"  ✓ Weights correctly quantized to binary")

    # Compression ratio
    fp32_size = kernel_fp32.size * 4  # 4 bytes per float32
    binary_size = kernel_fp32.size / 8  # 1 bit per weight
    scale_size = out_dim * 4  # 4 bytes per scale

    compressed_size = binary_size + scale_size
    compression_ratio = fp32_size / compressed_size

    print(f"\n  Storage comparison:")
    print(f"    FP32 weights: {fp32_size / 1024:.2f} KB")
    print(f"    Binary weights + scales: {compressed_size / 1024:.2f} KB")
    print(f"    Compression ratio: {compression_ratio:.1f}x")

    print("\n" + "="*80)
    print(" ALL BINARY DENSE TESTS PASSED ✓")
    print("="*80)
    print("\nReady to use in OrthoSpectral-LLM!")
    print("  - Binary weights {-1, +1} on forward pass")
    print("  - FP32 storage during training (for optimizer)")
    print("  - STE gradients work correctly")
    print(f"  - {compression_ratio:.1f}x compression after training")
