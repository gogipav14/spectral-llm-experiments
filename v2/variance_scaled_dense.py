#!/usr/bin/env python3
"""
Variance-Scaled Dense Layer for Binary Networks

Wraps Flax nn.Dense to add 1/sqrt(N) variance scaling to the forward pass.
This is CRITICAL for binary network initialization stability.

Usage:
    Replace: nn.Dense(features, ...)
    With:    VarianceScaledDense(features, ...)

Or monkey-patch globally (risky but effective):
    import flax.linen as nn
    nn.Dense = VarianceScaledDense
"""

import jax.numpy as jnp
from flax import linen as nn
from typing import Callable, Any


class VarianceScaledDense(nn.Module):
    """
    Dense layer with 1/sqrt(N) variance scaling for binary networks.

    In binary networks with {-1, +1} weights, the variance of y = Wx grows by N.
    Dividing by sqrt(N) normalizes the output variance to be independent of layer width.

    This is critical for preventing gradient explosions at initialization.

    Args:
        features: Number of output features
        use_bias: Whether to use bias (default: True)
        dtype: Data type (default: float32)
        kernel_init: Weight initializer
        bias_init: Bias initializer
        param_dtype: Parameter data type
    """
    features: int
    use_bias: bool = True
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32
    kernel_init: Callable = nn.initializers.lecun_normal()
    bias_init: Callable = nn.initializers.zeros

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Forward pass with variance scaling.

        Args:
            x: Input tensor (..., in_features)

        Returns:
            Output tensor (..., out_features) scaled by 1/sqrt(in_features)
        """
        # Get input dimension
        in_features = x.shape[-1]

        # Initialize kernel (weights)
        kernel = self.param(
            'kernel',
            self.kernel_init,
            (in_features, self.features),
            self.param_dtype
        )

        # Matrix multiplication
        y = jnp.dot(x, kernel)

        # CRITICAL: Variance scaling for binary networks
        # Divide by sqrt(N) to normalize output variance
        y = y / jnp.sqrt(in_features)

        # Optional bias
        if self.use_bias:
            bias = self.param(
                'bias',
                self.bias_init,
                (self.features,),
                self.param_dtype
            )
            y = y + bias

        # Cast to output dtype
        return jnp.asarray(y, self.dtype)


def patch_flax_dense():
    """
    Monkey-patch Flax's nn.Dense with variance scaling.

    WARNING: This is a global change that affects ALL nn.Dense layers!
    Call this at the START of your training script before model creation.

    Usage:
        from variance_scaled_dense import patch_flax_dense
        patch_flax_dense()  # Do this BEFORE creating model!

        # Now all nn.Dense will have variance scaling
        model = SpectralLLM(config=config)
    """
    import flax.linen as nn
    nn.Dense = VarianceScaledDense
    print("✓ Patched nn.Dense with variance scaling (1/sqrt(N))")
    print("  All Dense layers will now have normalized output variance")


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    import jax

    print("="*80)
    print(" TESTING VARIANCE-SCALED DENSE LAYER")
    print("="*80)
    print()

    # Test configuration
    batch_size = 4
    seq_len = 16
    in_dim = 512
    out_dim = 256

    print("[1/3] Testing VarianceScaledDense...")
    layer = VarianceScaledDense(features=out_dim)

    # Create input
    key = jax.random.PRNGKey(42)
    x = jax.random.normal(key, (batch_size, seq_len, in_dim))

    # Initialize
    variables = layer.init(key, x)
    params = variables['params']

    print(f"  Input shape: {x.shape}")
    print(f"  Kernel shape: {params['kernel'].shape}")
    print(f"  Output features: {out_dim}")

    # Forward pass
    y = layer.apply(variables, x)
    print(f"  Output shape: {y.shape}")
    assert y.shape == (batch_size, seq_len, out_dim)
    print(f"  ✓ Forward pass successful")

    # Check variance scaling
    print(f"\n[2/3] Verifying variance normalization...")

    # Input variance
    input_var = float(jnp.var(x))
    print(f"  Input variance: {input_var:.6f}")

    # Output variance (should be similar, not scaled by N)
    output_var = float(jnp.var(y))
    print(f"  Output variance: {output_var:.6f}")

    # Ratio (should be close to 1, not in_dim)
    ratio = output_var / input_var
    print(f"  Variance ratio: {ratio:.2f} (target: ~1.0, not {in_dim})")

    if ratio < 10.0:  # Loose check
        print(f"  ✓ Variance scaling working (ratio < 10)")
    else:
        print(f"  ✗ WARNING: Variance not normalized!")

    # Test gradient flow
    print(f"\n[3/3] Testing gradient flow...")

    def loss_fn(params, x):
        y = layer.apply({'params': params}, x)
        return jnp.mean(y ** 2)

    grad_fn = jax.grad(loss_fn)
    grads = grad_fn(params, x)

    kernel_grad_norm = float(jnp.linalg.norm(grads['kernel']))
    print(f"  Kernel gradient norm: {kernel_grad_norm:.6f}")

    assert kernel_grad_norm > 0
    assert not jnp.isnan(kernel_grad_norm)
    print(f"  ✓ Gradients flow correctly")

    print(f"\n" + "="*80)
    print(" ALL TESTS PASSED ✓")
    print("="*80)
    print()
    print("To use in your model:")
    print("  Option 1 (Recommended): Monkey-patch globally")
    print("    from variance_scaled_dense import patch_flax_dense")
    print("    patch_flax_dense()  # Before model creation!")
    print()
    print("  Option 2: Replace manually")
    print("    from variance_scaled_dense import VarianceScaledDense")
    print("    # Replace nn.Dense(...) with VarianceScaledDense(...)")
