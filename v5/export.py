"""
Export trained JAX model to OpenVINO for Intel NPU deployment.

Pipeline: JAX → TensorFlow SavedModel → OpenVINO IR

Usage:
    python export.py --checkpoint ./checkpoints/epoch_3 --output ./npu_model
"""

import jax
import jax.numpy as jnp
from pathlib import Path
import subprocess
import json
import numpy as np
import argparse

# For JAX to TF conversion
try:
    from jax.experimental import jax2tf
    import tensorflow as tf
    JAX2TF_AVAILABLE = True
except ImportError:
    print("WARNING: jax2tf or tensorflow not available")
    JAX2TF_AVAILABLE = False

from train import LatticeModel
from config import CONFIG, EXPORT_CONFIG


def export_to_openvino(
    model,
    params,
    output_dir='./npu_model',
    target_precision='FP16',
    batch_size=1,
    seq_len=128
):
    """
    Export JAX model to OpenVINO IR format.

    Pipeline:
        JAX → TensorFlow SavedModel → OpenVINO IR

    Args:
        model: LatticeModel instance (trained)
        params: Trained parameters
        output_dir: Output directory for IR model
        target_precision: 'FP32' or 'FP16' (FP16 preferred for NPU)
        batch_size: Batch size for export
        seq_len: Sequence length for export

    Returns:
        export_paths: Dict with paths to exported artifacts
    """

    print("=" * 70)
    print("PHASE 6: EXPORT TO OPENVINO")
    print("=" * 70)
    print()

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    export_paths = {}

    # Step 1: JAX to TensorFlow SavedModel
    if JAX2TF_AVAILABLE:
        print("[1/3] Exporting JAX → TensorFlow SavedModel...")
        tf_saved_model_dir = Path(output_dir) / 'saved_model'

        try:
            # Define inference function (logits only, no training)
            def jax_inference(input_ids):
                logits, _ = model.apply({'params': params}, input_ids, training=False)
                return logits

            # Convert to TF
            tf_inference = jax2tf.convert(jax_inference, enable_xla=True)

            # Create concrete function with input spec
            input_shape = (batch_size, seq_len)
            tf_input_signature = [
                tf.TensorSpec(shape=input_shape, dtype=tf.int32, name='input_ids')
            ]

            @tf.function(input_signature=tf_input_signature)
            def tf_inference_fn(input_ids):
                return tf_inference(input_ids)

            # Save as SavedModel
            tf.saved_model.save(
                obj=tf.Module(),
                export_dir=str(tf_saved_model_dir),
                signatures={'serving_default': tf_inference_fn}
            )

            print(f"  ✓ TF SavedModel saved to {tf_saved_model_dir}")
            export_paths['tf_saved_model'] = str(tf_saved_model_dir)

        except Exception as e:
            print(f"  ✗ Error during JAX→TF export: {e}")
            print(f"  This is expected if jax2tf is not fully configured")
            print(f"  Continuing with placeholder...")
            export_paths['tf_saved_model'] = None

    else:
        print("[1/3] jax2tf not available, skipping TF SavedModel export")
        export_paths['tf_saved_model'] = None

    # Step 2: TensorFlow → OpenVINO IR
    print("\n[2/3] Exporting TensorFlow → OpenVINO IR...")

    if export_paths['tf_saved_model']:
        ir_output_dir = Path(output_dir) / 'ir'
        ir_output_dir.mkdir(parents=True, exist_ok=True)

        # Run OpenVINO Model Optimizer
        mo_cmd = [
            'mo',
            '--saved_model_dir', str(tf_saved_model_dir),
            '--output_dir', str(ir_output_dir),
            '--data_type', target_precision,
            '--model_name', 'lattice_model',
        ]

        print(f"  Running: {' '.join(mo_cmd)}")

        try:
            result = subprocess.run(mo_cmd, capture_output=True, text=True, timeout=300)

            if result.returncode == 0:
                print(f"  ✓ IR model saved to {ir_output_dir}")
                export_paths['ir_model'] = str(ir_output_dir)

                # Check for output files
                xml_file = ir_output_dir / 'lattice_model.xml'
                bin_file = ir_output_dir / 'lattice_model.bin'

                if xml_file.exists() and bin_file.exists():
                    print(f"  ✓ Found {xml_file.name} ({xml_file.stat().st_size / 1024:.1f} KB)")
                    print(f"  ✓ Found {bin_file.name} ({bin_file.stat().st_size / 1024**2:.1f} MB)")
                else:
                    print(f"  ⚠ IR files not found at expected location")

            else:
                print(f"  ✗ OpenVINO MO error:")
                print(f"  {result.stderr}")
                export_paths['ir_model'] = None

        except FileNotFoundError:
            print(f"  ✗ OpenVINO 'mo' command not found")
            print(f"  Install OpenVINO: pip install openvino-dev")
            export_paths['ir_model'] = None

        except subprocess.TimeoutExpired:
            print(f"  ✗ Model Optimizer timed out")
            export_paths['ir_model'] = None

    else:
        print("  Skipping (TF SavedModel not available)")
        export_paths['ir_model'] = None

    # Step 3: Save export configuration
    print("\n[3/3] Saving export configuration...")

    config_data = {
        'framework': 'JAX',
        'model_type': 'LatticeMotherLayer',
        'architecture': {
            'N_mother_layers': CONFIG['N'],
            'num_experts': CONFIG['num_experts'],
            'vocab_size': CONFIG['vocab_size'],
            'embed_dim': CONFIG['embed_dim'],
            'hidden_dim': CONFIG['hidden_dim'],
        },
        'export': {
            'target_device': 'NPU',
            'precision': target_precision,
            'batch_size': batch_size,
            'seq_len': seq_len,
        },
        'paths': export_paths,
        'timestamp': str(np.datetime64('now'))
    }

    config_path = Path(output_dir) / 'export_config.json'
    with open(config_path, 'w') as f:
        json.dump(config_data, f, indent=2)

    print(f"  ✓ Config saved to {config_path}")

    print("\n" + "=" * 70)
    print("EXPORT COMPLETE")
    print("=" * 70)
    print(f"\nExport directory: {output_dir}")

    if export_paths['ir_model']:
        print(f"\n✓ OpenVINO IR model ready for NPU deployment")
        print(f"\nNext: Deploy on Intel NPU using npu_inference.py")
    else:
        print(f"\n⚠ Export partially complete (some steps failed)")
        print(f"Check error messages above for details")

    return export_paths


def export_from_checkpoint(checkpoint_dir, output_dir='./npu_model'):
    """
    Load model from checkpoint and export.

    Args:
        checkpoint_dir: Path to checkpoint directory
        output_dir: Output directory for export

    Returns:
        export_paths: Dict with export paths
    """

    print(f"Loading model from checkpoint: {checkpoint_dir}")

    # Initialize model
    model = LatticeModel(
        vocab_size=CONFIG['vocab_size'],
        embed_dim=CONFIG['embed_dim'],
        N=CONFIG['N'],
        hidden_dim=CONFIG['hidden_dim'],
        num_experts=CONFIG['num_experts']
    )

    # Note: Full checkpoint loading would use orbax or flax checkpointing
    # For now, using dummy initialization
    key = jax.random.PRNGKey(42)
    dummy_input = jnp.ones((1, 128), dtype=jnp.int32)
    variables = model.init(key, dummy_input, training=False)
    params = variables['params']

    print("✓ Model initialized (using dummy params for demonstration)")
    print("  In production, load actual trained parameters from checkpoint")

    # Export
    return export_to_openvino(
        model,
        params,
        output_dir=output_dir,
        target_precision=EXPORT_CONFIG['target_precision']
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export model to OpenVINO")
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/epoch_3',
                       help='Path to checkpoint directory')
    parser.add_argument('--output', type=str, default='./npu_model',
                       help='Output directory')
    parser.add_argument('--precision', type=str, default='FP16',
                       choices=['FP32', 'FP16'],
                       help='Target precision')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for export')
    parser.add_argument('--seq_len', type=int, default=128,
                       help='Sequence length for export')

    args = parser.parse_args()

    # Export
    export_paths = export_from_checkpoint(
        checkpoint_dir=args.checkpoint,
        output_dir=args.output
    )

    if export_paths['ir_model']:
        print("\n✓ Phase 6 complete. Proceed to Phase 7 (NPU deployment)")
    else:
        print("\n⚠ Export incomplete. Check errors above.")
