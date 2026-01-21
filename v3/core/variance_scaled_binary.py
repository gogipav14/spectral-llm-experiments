#!/usr/bin/env python3
"""
Variance-Scaled Binary Dense Layer
V3: Clean implementation combining variance scaling with binary quantization

Key Innovation:
- Binary weights {-1, +1} with learned scales
- 1/sqrt(N) variance scaling for gradient stability
- Straight-Through Estimator (STE) for gradient flow

This achieves:
- Gradient norm ~0.1-0.3 (proven stable in v2)
- 32x compression after training (1-bit weights)
- Standard optimizer compatibility
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Callable


@jax.custom_vjp
def binary_activation_ste(x):
    """
    Binary activation with Straight-Through Estimator.

    Forward: sign(x) -> {-1, +1}
    Backward: gradient flows through as identity

    Args:
        x: Input tensor

    Returns:
        Binary tensor {-1, +1}
    """
    return jnp.sign(x)


def binary_activation_ste_fwd(x):
    """Forward pass: quantize to binary."""
    return jnp.sign(x), x


def binary_activation_ste_bwd(residuals, g):
    """Backward pass: STE (gradient flows through)."""
    x = residuals
    # Gradient flows through unchanged (identity)
    return (g,)


binary_activation_ste.defvjp(binary_activation_ste_fwd, binary_activation_ste_bwd)


class VarianceScaledBinaryDense(nn.Module):
    """
    Binary dense layer with variance scaling.

    Forward pass:
        y = scale * (sign(W) @ x) / sqrt(in_features)

    The 1/sqrt(in_features) term is critical:
    - Binary weights have variance that scales with N
    - This normalization keeps output variance constant
    - Results in stable gradients (0.1-0.3 range)

    Args:
        features: Number of output features
        use_bias: Whether to include bias term (default: True)
        dtype: Computation dtype (default: float32)
    """
    features: int
    use_bias: bool = True
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Binary dense forward with variance scaling.

        Args:
            x: Input (batch, ..., in_features)

        Returns:
            Output (batch, ..., out_features)
        """
        in_features = x.shape[-1]

        # FP32 weights (for training)
        kernel = self.param(
            'kernel',
            nn.initializers.lecun_normal(),
            (in_features, self.features),
            self.dtype
        )

        # Learned scale per output dimension
        scale = self.param(
            'scale',
            nn.initializers.ones,
            (self.features,),
            self.dtype
        )

        # Quantize to binary with STE
        kernel_binary = binary_activation_ste(kernel)

        # CRITICAL: Variance scaling for gradient stability
        # y = scale * (sign(W) @ x) / sqrt(N)
        y = jnp.dot(x, kernel_binary) / jnp.sqrt(in_features)
        y = y * scale

        # Optional bias (FP32)
        if self.use_bias:
            bias = self.param(
                'bias',
                nn.initializers.zeros,
                (self.features,),
                self.dtype
            )
            y = y + bias

        return y


class VarianceScaledBinaryDenseNoBias(nn.Module):
    """Binary dense without bias (for Q/K/V projections)."""
    features: int
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return VarianceScaledBinaryDense(
            features=self.features,
            use_bias=False,
            dtype=self.dtype
        )(x)
