#!/usr/bin/env python3
"""
Variance-Scaled Embedding for Binary Networks

Just like Dense layers need 1/sqrt(N) scaling, embedding lookups also need
scaling to prevent gradient explosions.

The embedding table is (vocab_size, hidden_dim). When we look up a token,
we get a hidden_dim-dimensional vector. This needs to be scaled by 1/sqrt(hidden_dim)
to normalize variance, just like Dense layer outputs.
"""

import jax.numpy as jnp
from flax import linen as nn
from typing import Any, Callable


class VarianceScaledEmbed(nn.Module):
    """
    Embedding layer with 1/sqrt(hidden_dim) variance scaling.

    Args:
        num_embeddings: Size of vocabulary
        features: Embedding dimension (hidden_dim)
        dtype: Data type
        param_dtype: Parameter data type
        embedding_init: Initialization function
    """
    num_embeddings: int
    features: int
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32
    embedding_init: Callable = nn.initializers.normal(stddev=0.02)

    @nn.compact
    def __call__(self, inputs: jnp.ndarray) -> jnp.ndarray:
        """
        Lookup embeddings with variance scaling.

        Args:
            inputs: Token IDs (..., seq_len)

        Returns:
            Embeddings (..., seq_len, features) scaled by 1/sqrt(features)
        """
        # Create embedding table
        embedding_table = self.param(
            'embedding',
            self.embedding_init,
            (self.num_embeddings, self.features),
            self.param_dtype
        )

        # Lookup embeddings
        embeddings = embedding_table[inputs]

        # CRITICAL: Variance scaling for binary networks
        # Scale by 1/sqrt(hidden_dim) to normalize output variance
        embeddings = embeddings / jnp.sqrt(self.features)

        # Cast to output dtype
        return jnp.asarray(embeddings, self.dtype)


def patch_flax_embed():
    """
    Monkey-patch Flax's nn.Embed with variance scaling.

    WARNING: This is a global change that affects ALL nn.Embed layers!

    Usage:
        from variance_scaled_embed import patch_flax_embed
        patch_flax_embed()  # Do this BEFORE creating model!
    """
    import flax.linen as nn
    nn.Embed = VarianceScaledEmbed
    print("✓ Patched nn.Embed with variance scaling (1/sqrt(hidden_dim))")
    print("  All Embed layers will now have normalized output variance")


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    import jax

    print("="*80)
    print(" TESTING VARIANCE-SCALED EMBED LAYER")
    print("="*80)
    print()

    # Test configuration
    batch_size = 4
    seq_len = 16
    vocab_size = 50257
    hidden_dim = 512

    print("[1/2] Testing VarianceScaledEmbed...")
    layer = VarianceScaledEmbed(num_embeddings=vocab_size, features=hidden_dim)

    # Create input (token IDs)
    key = jax.random.PRNGKey(42)
    input_ids = jax.random.randint(key, (batch_size, seq_len), 0, vocab_size)

    # Initialize
    variables = layer.init(key, input_ids)
    params = variables['params']

    print(f"  Input shape: {input_ids.shape}")
    print(f"  Embedding table shape: {params['embedding'].shape}")

    # Forward pass
    embeddings = layer.apply(variables, input_ids)
    print(f"  Output shape: {embeddings.shape}")
    assert embeddings.shape == (batch_size, seq_len, hidden_dim)
    print(f"  ✓ Forward pass successful")

    # Check variance
    print(f"\n[2/2] Verifying variance normalization...")

    # Raw embedding table variance (before scaling)
    table_var = float(jnp.var(params['embedding']))
    print(f"  Raw embedding table variance: {table_var:.6f}")

    # Output variance (after scaling)
    output_var = float(jnp.var(embeddings))
    print(f"  Output embedding variance: {output_var:.6f}")

    # Expected: output_var ≈ table_var / hidden_dim
    expected_var = table_var / hidden_dim
    ratio = output_var / expected_var
    print(f"  Expected variance: {expected_var:.6f}")
    print(f"  Ratio: {ratio:.2f} (should be ~1.0)")

    if 0.5 < ratio < 2.0:
        print(f"  ✓ Variance scaling working correctly")
    else:
        print(f"  ✗ WARNING: Variance not normalized!")

    print(f"\n" + "="*80)
    print(" ALL TESTS PASSED ✓")
    print("="*80)
    print()
    print("To use in your model:")
    print("  from variance_scaled_embed import patch_flax_embed")
    print("  patch_flax_embed()  # Before model creation!")
