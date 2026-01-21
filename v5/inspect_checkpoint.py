"""
Quick Checkpoint Inspector
==========================

Examines the structure of the saved checkpoint to verify it contains
the routed architecture with Mother Layers.
"""

import jax.numpy as jnp
from flax.training import checkpoints
from pathlib import Path

def inspect_checkpoint(ckpt_dir):
    print("=" * 70)
    print(f"CHECKPOINT INSPECTOR")
    print("=" * 70)
    print(f"\nDirectory: {ckpt_dir}\n")

    try:
        state = checkpoints.restore_checkpoint(ckpt_dir=ckpt_dir, target=None)

        if state is None:
            print("❌ No checkpoint found!")
            return

        print(f"✓ Checkpoint loaded successfully\n")

        # Examine structure
        print("Checkpoint Keys:")
        for key in state.keys():
            print(f"  - {key}")

        if 'params' in state:
            params = state['params']
            print("\nModel Parameters Structure:")

            def print_tree(d, indent=0):
                for key, value in sorted(d.items()):
                    if isinstance(value, dict):
                        print("  " * indent + f"├─ {key}/")
                        print_tree(value, indent + 1)
                    else:
                        shape = value.shape if hasattr(value, 'shape') else "?"
                        dtype = value.dtype if hasattr(value, 'dtype') else "?"
                        print("  " * indent + f"├─ {key}: {shape} ({dtype})")

            print_tree(params)

            # Check for Mother Layers
            print("\n" + "=" * 70)
            print("KEY COMPONENTS CHECK")
            print("=" * 70)

            if 'router' in params:
                print("\n✓ Router found!")
                if 'mother_layers' in params['router']:
                    mother_shape = params['router']['mother_layers'].shape
                    print(f"  ✓ Mother Layers: {mother_shape}")
                    print(f"    Expected: (6, 64, 768)")
                    if mother_shape == (6, 64, 768):
                        print(f"    ✅ Shape matches!")
                    else:
                        print(f"    ⚠️  Shape mismatch!")
                else:
                    print("  ❌ Mother Layers not found in router!")
            else:
                print("\n❌ Router not found in checkpoint!")
                print("   This checkpoint may be from the old non-routed training.")

            if 'experts' in params:
                print("\n✓ Expert bank found!")
                print(f"  Structure: {type(params['experts'])}")
                # Try to count experts
                try:
                    if hasattr(params['experts'], 'keys'):
                        num_experts = len(params['experts'])
                        print(f"  Number of experts: {num_experts}")
                except:
                    print("  Could not determine expert count")
            else:
                print("\n❌ Expert bank not found!")

            if 'lm_head' in params:
                print("\n✓ Language modeling head found!")
                if 'kernel' in params['lm_head']:
                    head_shape = params['lm_head']['kernel'].shape
                    print(f"  Output projection: {head_shape}")
            else:
                print("\n❌ LM head not found!")

        else:
            print("\n❌ 'params' key not found in checkpoint!")

    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Check both checkpoint directories
    routed_ckpt = str(Path("v5/checkpoints/spectral_lm_routed").absolute())
    old_ckpt = str(Path("v5/checkpoints/spectral_lm").absolute())

    print("\n" + "=" * 70)
    print("ROUTED CHECKPOINT (NEW)")
    print("=" * 70)
    inspect_checkpoint(routed_ckpt)

    print("\n\n" + "=" * 70)
    print("NON-ROUTED CHECKPOINT (OLD)")
    print("=" * 70)
    inspect_checkpoint(old_ckpt)
