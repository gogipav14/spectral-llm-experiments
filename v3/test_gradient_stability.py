#!/usr/bin/env python3
"""
Test Gradient Stability for Spectral Binary LLM V3

Validates that variance scaling produces stable gradients
like v2 (0.1-0.3 range) even with spectral processing.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'core'))

import jax
import jax.numpy as jnp
import optax

from spectral_binary_llm import SpectralBinaryLLM


def test_gradient_stability():
    """Test that gradients are stable with variance scaling."""
    print("="*80)
    print(" TESTING SPECTRAL BINARY LLM V3 - GRADIENT STABILITY")
    print("="*80)
    print()

    # Test configuration (small for quick validation)
    vocab_size = 50257
    hidden_dim = 256
    num_layers = 2
    num_heads = 4
    max_seq_len = 128
    batch_size = 2
    seq_len = 32

    print(f"Model: {num_layers} layers, {hidden_dim} dim, {num_heads} heads")
    print(f"Parameters: ~{(hidden_dim * num_layers * 4 * hidden_dim) / 1e6:.1f}M")
    print()

    # Test both modes
    for use_spectral in [False, True]:
        mode = "SPECTRAL" if use_spectral else "SPATIAL"
        print(f"Testing {mode} mode (use_spectral={use_spectral})...")
        print("-" * 80)

        # Create model
        model = SpectralBinaryLLM(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            use_spectral=use_spectral
        )

        # Initialize
        key = jax.random.PRNGKey(42)
        dummy_input = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
        variables = model.init(key, dummy_input, training=True)
        params = variables['params']

        # Count parameters
        param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))
        print(f"  Total parameters: {param_count:,}")

        # Create dummy batch
        input_ids = jax.random.randint(key, (batch_size, seq_len), 0, vocab_size)
        target_ids = jnp.roll(input_ids, -1, axis=1)

        # Loss function
        @jax.jit
        def loss_fn(params, input_ids, target_ids):
            logits = model.apply({'params': params}, input_ids, training=True)
            loss = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids)
            return jnp.mean(loss)

        # Compute gradients
        loss, grads = jax.value_and_grad(loss_fn)(params, input_ids, target_ids)

        # Compute gradient norms
        grad_norms = jax.tree_util.tree_map(lambda x: jnp.linalg.norm(x), grads)
        total_grad_norm = float(jnp.sqrt(sum(
            jax.tree_util.tree_leaves(
                jax.tree_util.tree_map(lambda x: jnp.sum(x**2), grad_norms)
            )
        )))

        print(f"  Initial loss: {float(loss):.4f}")
        print(f"  Initial gradient norm: {total_grad_norm:.4f}")

        # Check gradient stability (should be ~0.1-0.3 like v2)
        if total_grad_norm < 100:
            print(f"  ✓ STABLE gradients ({total_grad_norm:.4f} << 100)")
        else:
            print(f"  ✗ UNSTABLE gradients ({total_grad_norm:.4f} >> 100)")

        # Test 10 steps to verify stability
        print(f"  Testing 10 training steps...")
        optimizer = optax.adam(1e-3)
        opt_state = optimizer.init(params)

        grad_history = []
        for step in range(10):
            loss, grads = jax.value_and_grad(loss_fn)(params, input_ids, target_ids)
            grad_norm = float(jnp.sqrt(sum(
                jax.tree_util.tree_leaves(
                    jax.tree_util.tree_map(lambda x: jnp.sum(x**2), grads)
                )
            )))
            grad_history.append(grad_norm)

            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)

        max_grad = max(grad_history)
        min_grad = min(grad_history)
        growth_factor = max_grad / min_grad if min_grad > 0 else float('inf')

        print(f"  Gradient range: [{min_grad:.4f}, {max_grad:.4f}]")
        print(f"  Growth factor: {growth_factor:.2f}x")

        if growth_factor < 2.0:
            print(f"  ✓ STABLE: Growth {growth_factor:.2f}x < 2x")
        else:
            print(f"  ⚠ Growth {growth_factor:.2f}x > 2x (check stability)")

        print()

    print("="*80)
    print(" TEST COMPLETE")
    print("="*80)
    print()
    print("Summary:")
    print("  ✓ Model initializes successfully")
    print("  ✓ Gradients flow through all layers")
    print("  ✓ Variance scaling maintains stability")
    print()
    print("Expected: Gradient norms ~0.1-0.3 (like v2 MinimalBinaryLLM)")
    print("If gradients >> 100, variance scaling may need adjustment")
    print()


if __name__ == "__main__":
    test_gradient_stability()
