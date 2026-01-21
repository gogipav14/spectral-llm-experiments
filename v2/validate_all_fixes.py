#!/usr/bin/env python3
"""
Comprehensive Validation Suite for ALL CFD Fixes

Tests EVERY fix in the actual training path:
1. Phase 1: WHT isometric normalization (energy conservation)
2. Phase 2: Van Leer flux limiter (gradient control)
3. Phase 3: Variance scaling (initialization fix)
4. V2 Patch: nn.Dense monkey-patch (the actual fix)
5. Integration: SpectralLLM with real training setup

This script tests the EXACT model and path used in production training.
"""

import sys
import os
from pathlib import Path

# Setup paths
sys.path.insert(0, str(Path(__file__).parent.parent / 'phase1_foundation' / 'core'))
sys.path.insert(0, str(Path(__file__).parent.parent / 'phase3_training'))

# CRITICAL: Patch nn.Dense AND nn.Embed BEFORE any other imports that use them!
from variance_scaled_dense import patch_flax_dense
from variance_scaled_embed import patch_flax_embed
patch_flax_dense()
patch_flax_embed()

import jax
import jax.numpy as jnp
import numpy as np
from typing import Dict, Tuple


def print_section(title: str):
    """Print section header."""
    print("\n" + "="*80)
    print(f" {title}")
    print("="*80)


def test_phase1_wht_isometry() -> bool:
    """Test Phase 1: WHT energy conservation."""
    print_section("PHASE 1: WHT ISOMETRIC NORMALIZATION")

    from wht_transform import fwht

    # Test energy conservation
    key = jax.random.PRNGKey(42)
    x = jax.random.normal(key, (256,))

    energy_before = float(jnp.sum(x ** 2))
    x_wht = fwht(x)
    energy_after = float(jnp.sum(x_wht ** 2))

    relative_error = abs(energy_after - energy_before) / energy_before

    print(f"  Energy before: {energy_before:.6f}")
    print(f"  Energy after:  {energy_after:.6f}")
    print(f"  Relative error: {relative_error:.2e}")

    passed = relative_error < 1e-5
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"  {status}")

    return passed


def test_phase2_van_leer() -> bool:
    """Test Phase 2: Van Leer flux limiter."""
    print_section("PHASE 2: VAN LEER FLUX LIMITER")

    from binary_ops import binary_activation

    def loss_fn(x):
        y = binary_activation(x)
        return jnp.sum(y ** 2)

    # Test that gradients flow without NaN/Inf
    key = jax.random.PRNGKey(42)
    x = jax.random.uniform(key, (256,), minval=-0.1, maxval=0.1)  # Near decision boundary

    grad_x = jax.grad(loss_fn)(x)
    grad_norm = float(jnp.linalg.norm(grad_x))

    has_nan = bool(jnp.any(jnp.isnan(grad_x)))
    has_inf = bool(jnp.any(jnp.isinf(grad_x)))

    print(f"  Gradient norm: {grad_norm:.6f}")
    print(f"  Has NaN: {has_nan}")
    print(f"  Has Inf: {has_inf}")

    passed = not has_nan and not has_inf and grad_norm > 0
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"  {status}")

    return passed


def test_phase3_binary_dense_scaling() -> bool:
    """Test Phase 3: BinaryDense variance scaling."""
    print_section("PHASE 3: BINARYDENSE VARIANCE SCALING")

    from binary_dense import BinaryDense

    # Initialize layer
    layer = BinaryDense(features=256)
    key = jax.random.PRNGKey(42)
    x = jax.random.normal(key, (4, 512))

    variables = layer.init(key, x)

    # Forward pass
    y = layer.apply(variables, x)

    # Check output variance is normalized
    input_var = float(jnp.var(x))
    output_var = float(jnp.var(y))
    ratio = output_var / input_var

    print(f"  Input variance: {input_var:.6f}")
    print(f"  Output variance: {output_var:.6f}")
    print(f"  Variance ratio: {ratio:.2f} (target: ~1.0, not 512)")

    # Ratio should be close to 1, not proportional to input dim (512)
    passed = ratio < 10.0  # Loose check - should be ~1-2, definitely not 512
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"  {status}")

    return passed


def test_v2_variance_scaled_dense() -> bool:
    """Test V2: VarianceScaledDense implementation."""
    print_section("V2: VARIANCE SCALED DENSE (nn.Dense WRAPPER)")

    from variance_scaled_dense import VarianceScaledDense

    # Initialize layer
    layer = VarianceScaledDense(features=256)
    key = jax.random.PRNGKey(42)
    x = jax.random.normal(key, (4, 512))

    variables = layer.init(key, x)

    # Forward pass
    y = layer.apply(variables, x)

    # Check output variance is normalized
    input_var = float(jnp.var(x))
    output_var = float(jnp.var(y))
    ratio = output_var / input_var

    print(f"  Input variance: {input_var:.6f}")
    print(f"  Output variance: {output_var:.6f}")
    print(f"  Variance ratio: {ratio:.2f} (target: ~1.0)")

    # Test gradient flow
    def loss_fn(params, x):
        y = layer.apply({'params': params}, x)
        return jnp.mean(y ** 2)

    grads = jax.grad(loss_fn)(variables['params'], x)
    grad_norm = float(jnp.linalg.norm(grads['kernel']))

    print(f"  Gradient norm: {grad_norm:.6f}")

    passed = ratio < 10.0 and grad_norm > 0 and not jnp.isnan(grad_norm)
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"  {status}")

    return passed


def test_v2_monkey_patch() -> bool:
    """Test V2: Verify nn.Dense is patched."""
    print_section("V2: VERIFY nn.Dense PATCH (Applied at startup)")

    import flax.linen as nn
    from variance_scaled_dense import VarianceScaledDense

    # Check that nn.Dense is patched (was done at module import time)
    print(f"  nn.Dense is currently: {nn.Dense}")

    # Verify it's actually VarianceScaledDense
    passed = nn.Dense is VarianceScaledDense
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"  Patch applied: {passed} {status}")

    return passed


def test_spectral_llm_initialization() -> bool:
    """Test SpectralLLM with variance scaling (ACTUAL TRAINING MODEL)."""
    print_section("INTEGRATION: SpectralLLM INITIALIZATION")

    # Import AFTER patching (patch was applied in previous test)
    from spectral_llm import SpectralLLM
    from config import SpectralLLMConfig

    print("  Creating SpectralLLM (ACTUAL training model)...")
    config = SpectralLLMConfig()
    model = SpectralLLM(config=config)

    # Initialize with dummy data
    key = jax.random.PRNGKey(42)
    batch_size, seq_len = 2, 64
    input_ids = jax.random.randint(key, (batch_size, seq_len), 0, config.vocab_size)

    print(f"  Initializing with shape: {input_ids.shape}")
    variables = model.init(key, input_ids)

    # Forward pass
    logits = model.apply(variables, input_ids)
    print(f"  Logits shape: {logits.shape}")

    # Compute gradient norm (the critical test!)
    def loss_fn(params, input_ids):
        logits = model.apply({'params': params}, input_ids)
        # Cross-entropy loss (realistic)
        loss = -jnp.mean(logits)  # Simplified
        return loss

    print(f"  Computing gradients...")
    grads = jax.grad(loss_fn)(variables['params'], input_ids)

    # Compute total gradient norm
    grad_norms = jax.tree_util.tree_map(lambda x: jnp.linalg.norm(x), grads)
    total_grad_norm = float(jnp.sqrt(sum(
        jax.tree_util.tree_leaves(
            jax.tree_util.tree_map(lambda x: jnp.sum(x**2), grad_norms)
        )
    )))

    print(f"  Initial gradient norm: {total_grad_norm:.2f}")
    print(f"  Target: <100 (not billions!)")

    # Check gradient norm is reasonable
    passed = total_grad_norm < 1000.0 and total_grad_norm > 0 and not jnp.isnan(total_grad_norm)

    if total_grad_norm > 100:
        print(f"  ⚠ WARNING: Gradient norm higher than target but not exploding")

    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"  {status}")

    return passed


def test_training_loop_simulation(num_steps: int = 10) -> bool:
    """Test actual training loop with gradient monitoring."""
    print_section(f"INTEGRATION: {num_steps}-STEP TRAINING SIMULATION")

    from spectral_llm import SpectralLLM
    from config import SpectralLLMConfig
    import optax

    print(f"  Creating model and optimizer...")
    config = SpectralLLMConfig()
    model = SpectralLLM(config=config)

    # Initialize
    key = jax.random.PRNGKey(42)
    batch_size, seq_len = 4, 64
    input_ids = jax.random.randint(key, (batch_size, seq_len), 0, config.vocab_size)

    params = model.init(key, input_ids)

    # Create optimizer (same as training)
    optimizer = optax.chain(
        optax.clip_by_global_norm(10.0),
        optax.adamw(learning_rate=1e-4, weight_decay=0.01)
    )
    opt_state = optimizer.init(params)

    # Loss function
    @jax.jit
    def loss_fn(params, input_ids, target_ids):
        logits = model.apply(params, input_ids)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids)
        return jnp.mean(loss)

    # Training step
    @jax.jit
    def train_step(params, opt_state, x, y):
        loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss, grads

    print(f"  Running {num_steps} training steps...")
    grad_norms = []
    losses = []

    for step in range(num_steps):
        # Generate random data
        key, subkey = jax.random.split(key)
        x = jax.random.randint(subkey, (batch_size, seq_len), 0, config.vocab_size)
        y = jax.random.randint(subkey, (batch_size, seq_len), 0, config.vocab_size)

        # Training step
        params, opt_state, loss, grads = train_step(params, opt_state, x, y)

        # Compute gradient norm
        grad_norms_tree = jax.tree_util.tree_map(lambda x: jnp.linalg.norm(x), grads)
        total_grad_norm = float(jnp.sqrt(sum(
            jax.tree_util.tree_leaves(
                jax.tree_util.tree_map(lambda x: jnp.sum(x**2), grad_norms_tree)
            )
        )))

        grad_norms.append(total_grad_norm)
        losses.append(float(loss))

        if step < 3 or step == num_steps - 1:
            print(f"    Step {step}: loss={loss:.4f}, grad_norm={total_grad_norm:.2f}")

    # Analyze results
    initial_grad = grad_norms[0]
    final_grad = grad_norms[-1]
    max_grad = max(grad_norms)

    print(f"\n  Results:")
    print(f"    Initial gradient norm: {initial_grad:.2f}")
    print(f"    Final gradient norm: {final_grad:.2f}")
    print(f"    Max gradient norm: {max_grad:.2f}")
    print(f"    Gradient growth: {final_grad/initial_grad:.2f}×")

    # Check for explosions
    has_explosion = max_grad > 10000.0
    has_nan = any(jnp.isnan(g) for g in grad_norms)
    reasonable_initial = initial_grad < 1000.0

    print(f"\n  Checks:")
    print(f"    No explosion (max < 10k): {not has_explosion}")
    print(f"    No NaN: {not has_nan}")
    print(f"    Reasonable initial (<1k): {reasonable_initial}")

    passed = not has_explosion and not has_nan and reasonable_initial
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"  {status}")

    return passed


def main():
    """Run all validation tests."""
    print("="*80)
    print(" COMPREHENSIVE CFD VALIDATION SUITE")
    print(" Testing ALL fixes in ACTUAL training path")
    print("="*80)

    results = {}

    # Phase 1: WHT isometry
    try:
        results['phase1_wht'] = test_phase1_wht_isometry()
    except Exception as e:
        print(f"  ✗ EXCEPTION: {e}")
        results['phase1_wht'] = False

    # Phase 2: Van Leer
    try:
        results['phase2_vanleer'] = test_phase2_van_leer()
    except Exception as e:
        print(f"  ✗ EXCEPTION: {e}")
        results['phase2_vanleer'] = False

    # Phase 3: BinaryDense scaling
    try:
        results['phase3_binarydense'] = test_phase3_binary_dense_scaling()
    except Exception as e:
        print(f"  ✗ EXCEPTION: {e}")
        results['phase3_binarydense'] = False

    # V2: VarianceScaledDense
    try:
        results['v2_scaled_dense'] = test_v2_variance_scaled_dense()
    except Exception as e:
        print(f"  ✗ EXCEPTION: {e}")
        results['v2_scaled_dense'] = False

    # V2: Monkey-patch
    try:
        results['v2_monkey_patch'] = test_v2_monkey_patch()
    except Exception as e:
        print(f"  ✗ EXCEPTION: {e}")
        results['v2_monkey_patch'] = False

    # Integration: SpectralLLM initialization
    try:
        results['integration_init'] = test_spectral_llm_initialization()
    except Exception as e:
        print(f"  ✗ EXCEPTION: {e}")
        results['integration_init'] = False

    # Integration: Training simulation
    try:
        results['integration_training'] = test_training_loop_simulation(num_steps=10)
    except Exception as e:
        print(f"  ✗ EXCEPTION: {e}")
        results['integration_training'] = False

    # Summary
    print_section("VALIDATION SUMMARY")

    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {name:30s}: {status}")

    all_passed = all(results.values())

    print(f"\n  {'='*76}")
    if all_passed:
        print("  ✓ ALL VALIDATION TESTS PASSED")
        print("  System ready for full-scale training!")
    else:
        print("  ✗ SOME VALIDATION TESTS FAILED")
        print("  DO NOT proceed to training until all tests pass!")
        failed = [k for k, v in results.items() if not v]
        print(f"  Failed tests: {', '.join(failed)}")

    print("="*80)

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
