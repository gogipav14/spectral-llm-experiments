"""
Analyze 3-way differentiation for V2 (WITH domain-specific attention)

Compare with V1 results to see if domain-specific attention improved differentiation.
"""

import jax.numpy as jnp
import numpy as np
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def cosine_similarity_matrices(A, B):
    """Compute cosine similarity between two matrices."""
    A_flat = A.flatten()
    B_flat = B.flatten()
    dot_product = jnp.dot(A_flat, B_flat)
    norm_A = jnp.linalg.norm(A_flat)
    norm_B = jnp.linalg.norm(B_flat)
    return dot_product / (norm_A * norm_B + 1e-8)


def matrix_difference_norm(A, B):
    """Compute Frobenius norm of difference, normalized by matrix size."""
    diff = A - B
    frobenius_norm = jnp.linalg.norm(diff, ord='fro')
    scale = jnp.sqrt(A.size)
    return frobenius_norm / scale


def check_orthogonality(P):
    """Check if projection matrix P is orthogonal (P.T @ P = I)."""
    gram = P.T @ P
    identity = jnp.eye(gram.shape[0])
    diff = gram - identity
    frobenius_norm = jnp.linalg.norm(diff, ord='fro')
    scale = jnp.sqrt(gram.size)
    return frobenius_norm / scale


def analyze_variance_distribution(proj_m1, proj_m2, proj_m3):
    """Analyze how variance is distributed across the 3 mother dimensions."""
    combined = np.hstack([
        np.array(proj_m1),
        np.array(proj_m2),
        np.array(proj_m3)
    ])

    pca = PCA(n_components=min(10, combined.shape[0]))
    pca.fit(combined.T)
    explained_variance = pca.explained_variance_ratio_

    return explained_variance, pca


if __name__ == "__main__":
    print("=" * 70)
    print("3-WAY DIFFERENTIATION ANALYSIS V2 (WITH DOMAIN-SPECIFIC ATTENTION)")
    print("=" * 70)
    print()

    # Load V2 checkpoint
    checkpoint_path = Path('./checkpoints/stage1d_three_mothers_v2/epoch_10.pkl')

    if not checkpoint_path.exists():
        print(f"✗ V2 checkpoint not found: {checkpoint_path}")
        exit(1)

    print(f"Loading V2 checkpoint: {checkpoint_path}")
    with open(checkpoint_path, 'rb') as f:
        checkpoint_v2 = pickle.load(f)

    proj_m1 = checkpoint_v2['params']['mother_layers']['mother_0']['projection_kernel']
    proj_m2 = checkpoint_v2['params']['mother_layers']['mother_1']['projection_kernel']
    proj_m3 = checkpoint_v2['params']['mother_layers']['mother_2']['projection_kernel']

    print(f"  M₁ projection shape: {proj_m1.shape}")
    print(f"  M₂ projection shape: {proj_m2.shape}")
    print(f"  M₃ projection shape: {proj_m3.shape}")
    print()

    # Load V1 checkpoint for comparison
    checkpoint_v1_path = Path('./checkpoints/stage1c_three_mothers/epoch_10.pkl')
    v1_exists = checkpoint_v1_path.exists()

    if v1_exists:
        print(f"Loading V1 checkpoint for comparison: {checkpoint_v1_path}")
        with open(checkpoint_v1_path, 'rb') as f:
            checkpoint_v1 = pickle.load(f)
        proj_m1_v1 = checkpoint_v1['params']['mother_layers']['mother_0']['projection_kernel']
        proj_m2_v1 = checkpoint_v1['params']['mother_layers']['mother_1']['projection_kernel']
        proj_m3_v1 = checkpoint_v1['params']['mother_layers']['mother_2']['projection_kernel']
        print()

    # Pairwise Cosine Similarities
    print("[1/4] Pairwise Cosine Similarities")
    print("-" * 70)

    sim_m1_m2_v2 = cosine_similarity_matrices(proj_m1, proj_m2)
    sim_m1_m3_v2 = cosine_similarity_matrices(proj_m1, proj_m3)
    sim_m2_m3_v2 = cosine_similarity_matrices(proj_m2, proj_m3)

    print(f"  V2 (WITH domain-specific attention):")
    print(f"    M₁ vs M₂: {float(sim_m1_m2_v2):.4f}")
    print(f"    M₁ vs M₃: {float(sim_m1_m3_v2):.4f}")
    print(f"    M₂ vs M₃: {float(sim_m2_m3_v2):.4f} ← KEY METRIC")

    if v1_exists:
        sim_m1_m2_v1 = cosine_similarity_matrices(proj_m1_v1, proj_m2_v1)
        sim_m1_m3_v1 = cosine_similarity_matrices(proj_m1_v1, proj_m3_v1)
        sim_m2_m3_v1 = cosine_similarity_matrices(proj_m2_v1, proj_m3_v1)

        print(f"\n  V1 (WITHOUT domain-specific attention - for comparison):")
        print(f"    M₁ vs M₂: {float(sim_m1_m2_v1):.4f}")
        print(f"    M₁ vs M₃: {float(sim_m1_m3_v1):.4f}")
        print(f"    M₂ vs M₃: {float(sim_m2_m3_v1):.4f}")

        print(f"\n  Improvement:")
        improvement = float(sim_m2_m3_v1 - sim_m2_m3_v2)
        print(f"    M₂ vs M₃ similarity: {float(sim_m2_m3_v1):.4f} → {float(sim_m2_m3_v2):.4f}")
        print(f"    Change: {improvement:+.4f} ({improvement/float(sim_m2_m3_v1)*100:+.1f}%)")

        if improvement > 0.1:
            print(f"    ✓ SIGNIFICANT IMPROVEMENT!")
        elif improvement > 0:
            print(f"    ⚠ MINOR IMPROVEMENT")
        else:
            print(f"    ✗ NO IMPROVEMENT (may need more tuning)")
    print()

    # Matrix Differences
    print("[2/4] Matrix Difference Norms")
    print("-" * 70)

    diff_m1_m2_v2 = matrix_difference_norm(proj_m1, proj_m2)
    diff_m1_m3_v2 = matrix_difference_norm(proj_m1, proj_m3)
    diff_m2_m3_v2 = matrix_difference_norm(proj_m2, proj_m3)

    print(f"  V2:")
    print(f"    ||M₁ - M₂||_F: {float(diff_m1_m2_v2):.4f}")
    print(f"    ||M₁ - M₃||_F: {float(diff_m1_m3_v2):.4f}")
    print(f"    ||M₂ - M₃||_F: {float(diff_m2_m3_v2):.4f} ← KEY METRIC")

    if v1_exists:
        diff_m1_m2_v1 = matrix_difference_norm(proj_m1_v1, proj_m2_v1)
        diff_m1_m3_v1 = matrix_difference_norm(proj_m1_v1, proj_m3_v1)
        diff_m2_m3_v1 = matrix_difference_norm(proj_m2_v1, proj_m3_v1)

        print(f"\n  V1:")
        print(f"    ||M₁ - M₂||_F: {float(diff_m1_m2_v1):.4f}")
        print(f"    ||M₁ - M₃||_F: {float(diff_m1_m3_v1):.4f}")
        print(f"    ||M₂ - M₃||_F: {float(diff_m2_m3_v1):.4f}")

        diff_improvement = float(diff_m2_m3_v2 - diff_m2_m3_v1)
        print(f"\n  Improvement:")
        print(f"    M₂ vs M₃ difference: {float(diff_m2_m3_v1):.4f} → {float(diff_m2_m3_v2):.4f}")
        print(f"    Change: {diff_improvement:+.4f}")
    print()

    # Orthogonality
    print("[3/4] Orthogonality of Individual Projections")
    print("-" * 70)

    orth_m1_v2 = check_orthogonality(proj_m1)
    orth_m2_v2 = check_orthogonality(proj_m2)
    orth_m3_v2 = check_orthogonality(proj_m3)

    print(f"  V2:")
    print(f"    M₁: {float(orth_m1_v2):.4f}")
    print(f"    M₂: {float(orth_m2_v2):.4f}")
    print(f"    M₃: {float(orth_m3_v2):.4f}")
    print()

    # Variance Distribution
    print("[4/4] Variance Distribution")
    print("-" * 70)

    explained_variance_v2, pca_v2 = analyze_variance_distribution(proj_m1, proj_m2, proj_m3)

    print(f"  V2 Principal Component Analysis:")
    for i, var in enumerate(explained_variance_v2[:5]):
        print(f"    PC{i+1}: {var*100:.2f}%")

    pc1_variance_v2 = explained_variance_v2[0] * 100
    print(f"\n  PC1 explains: {pc1_variance_v2:.2f}%")

    if v1_exists:
        explained_variance_v1, pca_v1 = analyze_variance_distribution(proj_m1_v1, proj_m2_v1, proj_m3_v1)
        pc1_variance_v1 = explained_variance_v1[0] * 100

        print(f"\n  Comparison:")
        print(f"    V1 PC1: {pc1_variance_v1:.2f}%")
        print(f"    V2 PC1: {pc1_variance_v2:.2f}%")
        print(f"    Change: {pc1_variance_v2 - pc1_variance_v1:+.2f}%")
    print()

    # Summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print()

    avg_sim_v2 = (float(sim_m1_m2_v2) + float(sim_m1_m3_v2) + float(sim_m2_m3_v2)) / 3
    print(f"V2 Metrics:")
    print(f"  Average pairwise similarity: {avg_sim_v2:.4f}")
    print(f"  M₂ vs M₃ similarity: {float(sim_m2_m3_v2):.4f}")
    print(f"  PC1 variance: {pc1_variance_v2:.2f}%")

    if v1_exists:
        avg_sim_v1 = (float(sim_m1_m2_v1) + float(sim_m1_m3_v1) + float(sim_m2_m3_v1)) / 3
        print(f"\nV1 Metrics:")
        print(f"  Average pairwise similarity: {avg_sim_v1:.4f}")
        print(f"  M₂ vs M₃ similarity: {float(sim_m2_m3_v1):.4f}")
        print(f"  PC1 variance: {pc1_variance_v1:.2f}%")

        print(f"\nIMPROVEMENT ASSESSMENT:")
        if float(sim_m2_m3_v2) < float(sim_m2_m3_v1) - 0.1:
            print(f"  ✓ EXCELLENT: Domain-specific attention significantly improved differentiation")
        elif float(sim_m2_m3_v2) < float(sim_m2_m3_v1):
            print(f"  ⚠ MODERATE: Some improvement, may need further tuning")
        else:
            print(f"  ✗ MINIMAL: Domain-specific attention did not improve differentiation")
            print(f"     Consider: Longer training, stronger attention mechanisms, or Option 2 (semantic bias)")

    print()
