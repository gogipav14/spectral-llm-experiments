"""
Extract Routing Eigenvectors from WHT-Trained 6-Mother Model
=============================================================

This extracts eigenvectors from the 6-mother model trained with
comprehensive WHT steering loss for use in the MoE routing system.
"""

import sys
from pathlib import Path
import jax
import jax.numpy as jnp
import pickle
import numpy as np
from extract_routing_eigenvectors import (
    extract_top_eigenvectors,
    create_routing_matrix,
    verify_orthogonality,
    create_routing_function,
    MOTHER_NAMES
)

if __name__ == "__main__":
    print("=" * 70)
    print("EXTRACTING EIGENVECTORS FROM WHT-TRAINED MOTHERS")
    print("=" * 70)

    # WHT-trained checkpoint
    wht_checkpoint = Path('./checkpoints/six_mothers_wht_steering/final_model.pkl')

    if not wht_checkpoint.exists():
        print(f"\n✗ WHT-trained checkpoint not found: {wht_checkpoint}")
        print("\nPlease run first: python train_mothers_with_wht_steering.py")
        sys.exit(1)

    # Load checkpoint
    print(f"\nLoading WHT-trained checkpoint: {wht_checkpoint}")
    with open(wht_checkpoint, 'rb') as f:
        checkpoint = pickle.load(f)

    params = checkpoint['params']
    print(f"✓ Loaded parameters")

    # Extract projection matrices
    print("\nExtracting projection matrices...")
    projection_matrices = []

    for i in range(6):
        mother_key = f'mother_{i}'

        # Get projection kernel (new format has direct mother_X keys)
        if mother_key in params:
            projection_kernel = params[mother_key]['projection_kernel']
            projection_matrices.append(projection_kernel)
            print(f"  ✓ {MOTHER_NAMES[i]}: {projection_kernel.shape}")
        else:
            print(f"  ✗ WARNING: {mother_key} not found in checkpoint")
            print(f"  Available keys: {list(params.keys())}")
            sys.exit(1)

    # Extract eigenvectors from each mother layer
    print(f"\n{'='*70}")
    print(f"EXTRACTING TOP-64 EIGENVECTORS PER MOTHER")
    print('='*70)

    all_eigenvectors = []
    all_eigenvalues = []
    all_variance_explained = []

    k = 64  # Top-k eigenvectors per mother

    for i, (proj, name) in enumerate(zip(projection_matrices, MOTHER_NAMES)):
        # Extract eigenvectors
        top_vecs, top_vals, var_exp = extract_top_eigenvectors(
            proj,
            k=k,
            mother_name=name
        )

        all_eigenvectors.append(top_vecs)
        all_eigenvalues.append(top_vals)
        all_variance_explained.append(var_exp)

    # Create routing matrix
    routing_matrix, routing_labels = create_routing_matrix(all_eigenvectors, normalize=True)

    # Verify orthogonality
    verify_orthogonality(routing_matrix, routing_labels)

    # Save routing artifacts for WHT-trained model
    output_dir = Path('routing_artifacts_wht')
    output_dir.mkdir(exist_ok=True)

    np.save(output_dir / 'routing_matrix.npy', routing_matrix)
    np.save(output_dir / 'routing_labels.npy', routing_labels)

    print(f"\n✓ Saved routing artifacts to: {output_dir}/")
    print(f"  - routing_matrix.npy: {routing_matrix.shape}")
    print(f"  - routing_labels.npy: {routing_labels.shape}")

    # Create and test routing function
    print(f"\n{'='*70}")
    print("TESTING ROUTING FUNCTION")
    print('='*70)

    routing_fn = create_routing_function(routing_matrix, routing_labels)

    # Test with random input
    test_input = jax.random.normal(jax.random.PRNGKey(42), (4, 768))
    expert_scores = routing_fn(test_input)

    print("\nExample routing scores:")
    for batch_idx in range(min(2, test_input.shape[0])):
        print(f"\n  Sample {batch_idx + 1}:")
        scores = expert_scores[batch_idx]

        # Normalize to probabilities
        probs = jax.nn.softmax(scores)

        for expert_id in range(6):
            print(f"    {MOTHER_NAMES[expert_id]:10s}: score={float(scores[expert_id]):6.2f}, prob={float(probs[expert_id]):.3f}")

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print('='*70)
    print(f"\nExtracted {k} eigenvectors per mother")
    print(f"Total routing directions: {routing_matrix.shape[1]}")
    print(f"\nVariance explained by top-{k} eigenvectors:")
    for name, var_exp in zip(MOTHER_NAMES, all_variance_explained):
        print(f"  {name}: {var_exp*100:.2f}%")

    print(f"\n{'='*70}")
    print("NEXT STEPS")
    print('='*70)
    print("1. Analyze WHT sparsity patterns:")
    print("   python analyze_wht_expert_placement.py --artifacts routing_artifacts_wht")
    print("\n2. Compare with original mothers (no WHT steering):")
    print("   - Original: routing_artifacts/")
    print("   - WHT-trained: routing_artifacts_wht/")
    print("\n3. Update MoE routing to use new eigenvectors if sparsity improved")
    print('='*70)
