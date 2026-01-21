"""
Analyze 3-way differentiation: M₁ (Logic) vs M₂ (Temporal) vs M₃ (Causal)

Load checkpoint from stage1c (3 mothers) and analyze:
1. Pairwise cosine similarities between projection matrices
2. Matrix difference norms
3. Orthogonality of each projection
4. Eigenanalysis to check variance distribution across 3 dimensions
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
    scale = jnp.sqrt(A.size)  # Normalize by matrix size
    return frobenius_norm / scale


def check_orthogonality(P):
    """Check if projection matrix P is orthogonal (P.T @ P = I)."""
    gram = P.T @ P
    identity = jnp.eye(gram.shape[0])
    diff = gram - identity
    frobenius_norm = jnp.linalg.norm(diff, ord='fro')
    # Normalize by matrix size
    scale = jnp.sqrt(gram.size)
    return frobenius_norm / scale


def analyze_variance_distribution(proj_m1, proj_m2, proj_m3):
    """
    Analyze how variance is distributed across the 3 mother dimensions.

    If variance collapses to PC1=100%, the mothers are NOT differentiated.
    We want variance spread across PC1, PC2, PC3.
    """
    # Stack projection matrices as features
    # Shape: (dim, 3*dim) where each mother contributes dim features
    combined = np.hstack([
        np.array(proj_m1),
        np.array(proj_m2),
        np.array(proj_m3)
    ])

    # Run PCA on the combined projection space
    pca = PCA(n_components=min(10, combined.shape[0]))
    pca.fit(combined.T)  # Transpose: samples=features, features=dims

    explained_variance = pca.explained_variance_ratio_

    return explained_variance, pca


if __name__ == "__main__":
    print("=" * 70)
    print("3-WAY DIFFERENTIATION ANALYSIS: M₁ vs M₂ vs M₃")
    print("=" * 70)
    print()

    # Load checkpoint from epoch 10
    checkpoint_path = Path('./checkpoints/stage1c_three_mothers/epoch_10.pkl')

    if not checkpoint_path.exists():
        print(f"✗ Checkpoint not found: {checkpoint_path}")
        exit(1)

    print(f"Loading checkpoint: {checkpoint_path}")
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)

    # Extract projection matrices
    proj_m1 = checkpoint['params']['mother_layers']['mother_0']['projection_kernel']
    proj_m2 = checkpoint['params']['mother_layers']['mother_1']['projection_kernel']
    proj_m3 = checkpoint['params']['mother_layers']['mother_2']['projection_kernel']

    print(f"  M₁ projection shape: {proj_m1.shape}")
    print(f"  M₂ projection shape: {proj_m2.shape}")
    print(f"  M₃ projection shape: {proj_m3.shape}")
    print()

    # ========================================================================
    # 1. Pairwise Cosine Similarities
    # ========================================================================
    print("[1/4] Pairwise Cosine Similarities")
    print("-" * 70)

    sim_m1_m2 = cosine_similarity_matrices(proj_m1, proj_m2)
    sim_m1_m3 = cosine_similarity_matrices(proj_m1, proj_m3)
    sim_m2_m3 = cosine_similarity_matrices(proj_m2, proj_m3)

    print(f"  M₁ vs M₂: {float(sim_m1_m2):.4f}")
    print(f"  M₁ vs M₃: {float(sim_m1_m3):.4f}")
    print(f"  M₂ vs M₃: {float(sim_m2_m3):.4f}")
    print()

    avg_similarity = (float(sim_m1_m2) + float(sim_m1_m3) + float(sim_m2_m3)) / 3
    print(f"  Average pairwise similarity: {avg_similarity:.4f}")

    if avg_similarity < 0.3:
        print("  ✓ GOOD: Low similarity indicates distinct representations")
    elif avg_similarity < 0.5:
        print("  ⚠ MODERATE: Some differentiation but could be stronger")
    else:
        print("  ✗ WARNING: High similarity suggests mothers are NOT differentiated")
    print()

    # ========================================================================
    # 2. Matrix Difference Norms
    # ========================================================================
    print("[2/4] Matrix Difference Norms")
    print("-" * 70)

    diff_m1_m2 = matrix_difference_norm(proj_m1, proj_m2)
    diff_m1_m3 = matrix_difference_norm(proj_m1, proj_m3)
    diff_m2_m3 = matrix_difference_norm(proj_m2, proj_m3)

    print(f"  ||M₁ - M₂||_F (normalized): {float(diff_m1_m2):.4f}")
    print(f"  ||M₁ - M₃||_F (normalized): {float(diff_m1_m3):.4f}")
    print(f"  ||M₂ - M₃||_F (normalized): {float(diff_m2_m3):.4f}")
    print()

    avg_difference = (float(diff_m1_m2) + float(diff_m1_m3) + float(diff_m2_m3)) / 3
    print(f"  Average pairwise difference: {avg_difference:.4f}")

    if avg_difference > 1.0:
        print("  ✓ GOOD: Large differences indicate distinct learned projections")
    elif avg_difference > 0.5:
        print("  ⚠ MODERATE: Some differentiation present")
    else:
        print("  ✗ WARNING: Small differences suggest similar projections")
    print()

    # ========================================================================
    # 3. Orthogonality Check
    # ========================================================================
    print("[3/4] Orthogonality of Individual Projections")
    print("-" * 70)

    orth_m1 = check_orthogonality(proj_m1)
    orth_m2 = check_orthogonality(proj_m2)
    orth_m3 = check_orthogonality(proj_m3)

    print(f"  M₁ orthogonality score: {float(orth_m1):.4f}")
    print(f"  M₂ orthogonality score: {float(orth_m2):.4f}")
    print(f"  M₃ orthogonality score: {float(orth_m3):.4f}")
    print()

    print("  Interpretation:")
    print("    - Score < 0.01: Near-perfect orthogonal projection")
    print("    - Score > 0.5: Non-orthogonal transformation")
    print()

    if float(orth_m1) < 0.01:
        print("  M₁ (Logic): Maintains orthogonal projection ✓")
    else:
        print("  M₁ (Logic): Non-orthogonal transformation")

    if float(orth_m2) < 0.01:
        print("  M₂ (Temporal): Maintains orthogonal projection ✓")
    else:
        print("  M₂ (Temporal): Non-orthogonal transformation")

    if float(orth_m3) < 0.01:
        print("  M₃ (Causal): Maintains orthogonal projection ✓")
    else:
        print("  M₃ (Causal): Non-orthogonal transformation")
    print()

    # ========================================================================
    # 4. Variance Distribution Analysis (CRITICAL!)
    # ========================================================================
    print("[4/4] Variance Distribution Across 3 Mother Dimensions")
    print("-" * 70)

    explained_variance, pca = analyze_variance_distribution(proj_m1, proj_m2, proj_m3)

    print("  Principal Component Analysis on Combined Mother Space:")
    print()
    for i, var in enumerate(explained_variance[:5]):
        print(f"    PC{i+1}: {var*100:.2f}% variance")
    print()

    pc1_variance = explained_variance[0] * 100
    pc1_to_pc3_variance = sum(explained_variance[:3]) * 100

    print(f"  PC1 explains: {pc1_variance:.2f}%")
    print(f"  PC1-PC3 combined: {pc1_to_pc3_variance:.2f}%")
    print()

    if pc1_variance > 95:
        print("  ✗ COLLAPSED: Variance collapsed to PC1 (mothers NOT differentiated)")
        print("  → All mothers learning the same subspace")
    elif pc1_variance > 80:
        print("  ⚠ PARTIAL COLLAPSE: PC1 dominates but some spread exists")
        print("  → Mothers are partially differentiated")
    else:
        print("  ✓ GOOD SPREAD: Variance distributed across multiple PCs")
        print("  → Mothers are learning distinct subspaces")
    print()

    # ========================================================================
    # Visualization
    # ========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Pairwise Similarities
    ax = axes[0, 0]
    pairs = ['M₁ vs M₂', 'M₁ vs M₃', 'M₂ vs M₃']
    similarities = [float(sim_m1_m2), float(sim_m1_m3), float(sim_m2_m3)]
    ax.bar(pairs, similarities, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax.set_ylabel('Cosine Similarity')
    ax.set_title('Pairwise Cosine Similarities')
    ax.axhline(y=0.5, color='r', linestyle='--', label='High similarity threshold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Matrix Differences
    ax = axes[0, 1]
    differences = [float(diff_m1_m2), float(diff_m1_m3), float(diff_m2_m3)]
    ax.bar(pairs, differences, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax.set_ylabel('Normalized Frobenius Norm')
    ax.set_title('Pairwise Matrix Differences')
    ax.axhline(y=1.0, color='g', linestyle='--', label='Good differentiation threshold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Orthogonality Scores
    ax = axes[1, 0]
    mothers = ['M₁\n(Logic)', 'M₂\n(Temporal)', 'M₃\n(Causal)']
    orthogonalities = [float(orth_m1), float(orth_m2), float(orth_m3)]
    ax.bar(mothers, orthogonalities, color=['#d62728', '#9467bd', '#8c564b'])
    ax.set_ylabel('Orthogonality Score')
    ax.set_title('Individual Mother Orthogonality')
    ax.axhline(y=0.01, color='g', linestyle='--', label='Orthogonal threshold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: Variance Explained
    ax = axes[1, 1]
    n_components = min(10, len(explained_variance))
    ax.bar(range(1, n_components + 1), explained_variance[:n_components] * 100,
           color='steelblue', alpha=0.7)
    ax.plot(range(1, n_components + 1),
            np.cumsum(explained_variance[:n_components]) * 100,
            'ro-', linewidth=2, label='Cumulative')
    ax.set_xlabel('Principal Component')
    ax.set_ylabel('Variance Explained (%)')
    ax.set_title('Variance Distribution Across Mother Space')
    ax.axhline(y=95, color='r', linestyle='--', alpha=0.5, label='95% threshold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = Path('./outputs/three_mothers_analysis.png')
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved: {output_path}")
    print()

    # ========================================================================
    # Summary
    # ========================================================================
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print()

    print("Differentiation Metrics:")
    print(f"  Average pairwise similarity: {avg_similarity:.4f} (lower = better)")
    print(f"  Average matrix difference: {avg_difference:.4f} (higher = better)")
    print(f"  PC1 variance: {pc1_variance:.2f}% (lower = better)")
    print()

    # Overall assessment
    if pc1_variance < 80 and avg_similarity < 0.5 and avg_difference > 0.5:
        print("✓ EXCELLENT: 3 mothers are well-differentiated!")
        print("  → Ready to add M₄ (Domain)")
    elif pc1_variance < 90 and avg_similarity < 0.7:
        print("⚠ MODERATE: Some differentiation present")
        print("  → May benefit from more training or architecture adjustment")
    else:
        print("✗ POOR: Mothers are NOT sufficiently differentiated")
        print("  → Need to investigate why mothers are collapsing")
    print()
