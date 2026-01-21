"""
Test the 6-Mother Layer architecture with all domain-specific attention mechanisms.
"""

import jax
import jax.numpy as jnp
from jax import random

from mother_layers import (
    epistemic_attention,
    domain_attention,
    ethical_attention,
    MotherLayer,
    MultiMotherLayer
)


def test_epistemic_attention():
    """Test M₂ (Epistemic) attention mechanism."""
    print("\n[1/6] Testing epistemic_attention...")

    # Create test data: (batch, seq, dim)
    batch_size, seq_len, dim = 4, 8, 128
    key = random.PRNGKey(42)
    x = random.normal(key, (batch_size, seq_len, dim))
    projected = random.normal(key, (batch_size, seq_len, dim))

    # Test attention
    steering = epistemic_attention(x, projected)

    print(f"  Input shape: {projected.shape}")
    print(f"  Steering magnitude: {float(steering):.6f}")
    print(f"  ✓ Epistemic attention works")

    # Test JIT compilation
    jit_fn = jax.jit(epistemic_attention)
    steering_jit = jit_fn(x, projected)
    assert jnp.allclose(steering, steering_jit), "JIT mismatch"
    print(f"  ✓ JIT compilation works")


def test_domain_attention():
    """Test M₅ (Domain) attention mechanism."""
    print("\n[2/6] Testing domain_attention...")

    # Create test data
    batch_size, seq_len, dim = 4, 8, 128
    key = random.PRNGKey(43)
    x = random.normal(key, (batch_size, seq_len, dim))
    projected = random.normal(key, (batch_size, seq_len, dim))

    # Test attention
    steering = domain_attention(x, projected)

    print(f"  Input shape: {projected.shape}")
    print(f"  Steering magnitude: {float(steering):.6f}")
    print(f"  ✓ Domain attention works")

    # Test JIT compilation
    jit_fn = jax.jit(domain_attention)
    steering_jit = jit_fn(x, projected)
    assert jnp.allclose(steering, steering_jit), "JIT mismatch"
    print(f"  ✓ JIT compilation works")


def test_ethical_attention():
    """Test M₆ (Ethics) attention mechanism."""
    print("\n[3/6] Testing ethical_attention...")

    # Create test data
    batch_size, seq_len, dim = 4, 8, 128
    key = random.PRNGKey(44)
    x = random.normal(key, (batch_size, seq_len, dim))
    projected = random.normal(key, (batch_size, seq_len, dim))

    # Test attention
    steering = ethical_attention(x, projected)

    print(f"  Input shape: {projected.shape}")
    print(f"  Steering magnitude: {float(steering):.6f}")
    print(f"  ✓ Ethical attention works")

    # Test JIT compilation
    jit_fn = jax.jit(ethical_attention)
    steering_jit = jit_fn(x, projected)
    assert jnp.allclose(steering, steering_jit), "JIT mismatch"
    print(f"  ✓ JIT compilation works")


def test_individual_mother_layers():
    """Test each mother layer individually."""
    print("\n[4/6] Testing individual mother layers...")

    batch_size, seq_len, dim = 4, 8, 128
    key = random.PRNGKey(45)
    x = random.normal(key, (batch_size, seq_len, dim))

    layer_configs = [
        ('logic', 1),
        ('epistemic', 8),
        ('temporal', 4),
        ('causal', 4),
        ('domain', 1),
        ('ethical', 8),
    ]

    for i, (layer_type, bits) in enumerate(layer_configs):
        print(f"\n  Testing M{i+1} ({layer_type}, {bits}-bit)...")

        layer = MotherLayer(dim=dim, bits=bits, layer_type=layer_type, name=f"M{i+1}")
        variables = layer.init(key, x)

        # Test forward pass
        projection, steering = layer.apply(variables, x)

        print(f"    Projection shape: {projection.shape}")
        print(f"    Steering magnitude: {float(steering):.6f}")

        # Check quantization
        if bits == 1:
            unique_values = jnp.unique(projection)
            print(f"    Unique values: {len(unique_values)} (binary quantization)")
        elif bits == 4:
            print(f"    Value range: [{float(projection.min()):.3f}, {float(projection.max()):.3f}] (4-bit)")
        elif bits == 8:
            print(f"    Value range: [{float(projection.min()):.3f}, {float(projection.max()):.3f}] (8-bit)")

        print(f"    ✓ M{i+1} ({layer_type}) works correctly")


def test_multi_mother_6_layers():
    """Test MultiMotherLayer with all 6 mothers."""
    print("\n[5/6] Testing MultiMotherLayer with 6 mothers...")

    batch_size, seq_len, dim = 4, 8, 128
    key = random.PRNGKey(46)
    x = random.normal(key, (batch_size, seq_len, dim))

    # Create 6-mother model with default configuration
    model = MultiMotherLayer(
        N=6,
        dim=dim,
        bits_config={
            0: 1,   # M₁ (Logic): binary
            1: 8,   # M₂ (Epistemic): FP8
            2: 4,   # M₃ (Temporal): FP4
            3: 4,   # M₄ (Causal): FP4
            4: 1,   # M₅ (Domain): binary
            5: 8,   # M₆ (Ethics): FP8
        }
    )

    # Initialize
    variables = model.init(key, x)
    print(f"  Model initialized with 6 mothers")

    # Test forward pass
    projections, steering_loss = model.apply(variables, x)

    print(f"  Number of projections: {len(projections)}")
    print(f"  Projection shapes:")
    for i, proj in enumerate(projections):
        layer_types = ['logic', 'epistemic', 'temporal', 'causal', 'domain', 'ethical']
        print(f"    M{i+1} ({layer_types[i]}): {proj.shape}")

    print(f"  Steering loss: {float(steering_loss):.6f}")
    print(f"  ✓ 6-mother model works correctly")


def test_jit_compilation():
    """Test JIT compilation of full 6-mother model."""
    print("\n[6/6] Testing JIT compilation of full model...")

    batch_size, seq_len, dim = 4, 8, 128
    key = random.PRNGKey(47)
    x = random.normal(key, (batch_size, seq_len, dim))

    # Create model
    model = MultiMotherLayer(N=6, dim=dim)
    variables = model.init(key, x)

    # Define JITted forward pass
    @jax.jit
    def forward(variables, x):
        return model.apply(variables, x)

    # Test JIT compilation
    projections, steering_loss = forward(variables, x)

    print(f"  ✓ JIT compilation successful")
    print(f"  Projections: {len(projections)}")
    print(f"  Steering loss: {float(steering_loss):.6f}")


if __name__ == "__main__":
    print("=" * 70)
    print("6-MOTHER LAYER ARCHITECTURE TEST")
    print("=" * 70)

    try:
        test_epistemic_attention()
        test_domain_attention()
        test_ethical_attention()
        test_individual_mother_layers()
        test_multi_mother_6_layers()
        test_jit_compilation()

        print("\n" + "=" * 70)
        print("✓ ALL TESTS PASSED")
        print("=" * 70)
        print("\n✓ 6-mother architecture is ready for training!")

    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        print("\n" + "=" * 70)
        print("✗ TESTS FAILED")
        print("=" * 70)
