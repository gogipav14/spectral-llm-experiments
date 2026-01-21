"""
REPRESENTABILITY TEST
=====================

Brute-force test: which operations can be represented by a single ternary mask?

For basis [1, a, b, ab] with sign() activation, there are 3^4 = 81 possible
ternary masks to test. This tells us which ops are truly learnable.

If an operation cannot achieve 100% with ANY mask, it's structurally
not representable and requires a deeper architecture.
"""

import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax.numpy as jnp
import numpy as np
from itertools import product

from temporal_dataset_v2 import (
    create_temporal_v2_train_test_split,
    TEMPORAL_V2_OP_NAMES,
    TEMPORAL_V2_GROUND_TRUTH
)


def test_mask_accuracy(mask, a, b, target):
    """Test a single mask against ground truth."""
    # Features: [1, a, b, ab]
    ones = jnp.ones_like(a)
    ab = a * b
    features = jnp.stack([ones, a, b, ab], axis=-1)  # [n_samples, n_bits, 4]

    # Apply mask and sign
    masked = features * mask  # [n_samples, n_bits, 4]
    output = jnp.sum(masked, axis=-1)  # [n_samples, n_bits]
    output = jnp.sign(output)
    output = jnp.where(output == 0, 1.0, output)

    # Accuracy
    return float(jnp.mean(output == target))


def brute_force_best_mask(a, b, target, values=(-1, 0, 1)):
    """Find the best ternary mask for an operation."""
    best_acc = 0.0
    best_mask = None

    # Try all 81 combinations
    for mask_tuple in product(values, repeat=4):
        mask = jnp.array(mask_tuple, dtype=jnp.float32)
        acc = test_mask_accuracy(mask, a, b, target)

        if acc > best_acc:
            best_acc = acc
            best_mask = mask

        # Early exit if perfect
        if acc >= 0.9999:
            return mask, acc

    return best_mask, best_acc


def run_representability_test():
    """Test representability of all 16 operations."""
    print("=" * 70)
    print("REPRESENTABILITY TEST")
    print("Which operations can be represented by a single ternary mask?")
    print("=" * 70)

    # Generate test data
    print("\nGenerating test data...")
    _, test_data = create_temporal_v2_train_test_split(1000, 500, n_bits=64)

    # Expected masks for linear operations
    expected_masks = {
        'xor': [0, 0, 0, 1],
        'and': [1, 1, 1, -1],
        'or': [-1, 1, 1, 1],
        'implies': [-1, -1, 1, -1],
        'xnor': [0, 0, 0, -1],
        'nand': [-1, -1, -1, 1],
        'nor': [1, -1, -1, -1],
        'not_implies': [1, 1, -1, 1],
    }

    print("\n" + "─" * 70)
    print("Testing all 16 operations (81 masks each)...")
    print("─" * 70)

    results = {}
    representable = []
    not_representable = []

    for op_id, op_name in TEMPORAL_V2_OP_NAMES.items():
        a, b, target, _ = test_data[op_name]

        # Find best mask
        best_mask, best_acc = brute_force_best_mask(a, b, target)

        # Check against expected (for linear ops)
        expected = expected_masks.get(op_name)
        if expected:
            expected_arr = jnp.array(expected, dtype=jnp.float32)
            expected_acc = test_mask_accuracy(expected_arr, a, b, target)
            match = "✓" if jnp.allclose(best_mask, expected_arr, atol=0.5) else "≠"
        else:
            expected_acc = None
            match = "-"

        results[op_name] = {
            'best_mask': [int(x) for x in best_mask],
            'best_acc': best_acc,
            'expected_mask': expected,
            'expected_acc': expected_acc,
        }

        # Classify
        if best_acc > 0.99:
            representable.append(op_name)
            status = "✅ REPRESENTABLE"
        elif best_acc > 0.75:
            status = "⚠️  PARTIAL"
            not_representable.append(op_name)
        else:
            status = "❌ NOT REPRESENTABLE"
            not_representable.append(op_name)

        print(f"\n{op_id:2d}. {op_name:25s}")
        print(f"    Best mask: {[int(x) for x in best_mask]} → {best_acc:.2%}")
        if expected:
            print(f"    Expected:  {expected} → {expected_acc:.2%} {match}")
        print(f"    {status}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(f"\nRepresentable by single ternary mask ({len(representable)}/16):")
    for name in representable:
        print(f"  ✅ {name}")

    print(f"\nNOT representable ({len(not_representable)}/16):")
    for name in not_representable:
        r = results[name]
        print(f"  ❌ {name}: best = {r['best_acc']:.2%}")

    print("\n" + "─" * 70)
    print("INTERPRETATION")
    print("─" * 70)

    if len(representable) >= 8:
        print("\n✅ All 8 linear operations (0-7) are representable.")
        print("   Phase 2A can achieve 100% on these operations.")

    n_nonlinear_rep = sum(1 for name in representable if name in
                         [TEMPORAL_V2_OP_NAMES[i] for i in range(8, 16)])
    print(f"\n⚠️  Only {n_nonlinear_rep}/8 nonlinear operations (8-15) are representable.")
    print("   Operations with <100% best accuracy require deeper architecture.")

    print("\n" + "=" * 70)

    return results, representable, not_representable


if __name__ == "__main__":
    results, representable, not_representable = run_representability_test()
