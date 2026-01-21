"""
Eigenanalysis for Complete 6-Mother Architecture

Analyzes the 6 trained mother layers to understand:
1. Each mother's projection matrix characteristics
2. Orthogonality BETWEEN the 6 mothers (critical!)
3. Effective dimensionality of each cognitive dimension
4. Whether the steering loss maintained separation
"""

import jax
import jax.numpy as jnp
import pickle
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


MOTHER_NAMES = [
    'M₁ (Logic)',
    'M₂ (Epistemic)',
    'M₃ (Temporal)',
    'M₄ (Causal)',
    'M₅ (Domain)',
    'M₆ (Ethics)'
]


def load_checkpoint(checkpoint_path):
    """Load trained model checkpoint."""
    print(f"Loading checkpoint: {checkpoint_path}")
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)
    print(f"  Loaded successfully")
    return checkpoint


def analyze_single_projection(projection_kernel, mother_name):
    """
    Analyze a single mother's projection matrix.

    Args:
        projection_kernel: (dim, dim) projection matrix
        mother_name: Name of the mother layer

    Returns:
        stats: Dictionary with statistics
    """
    print(f"\n{'=' * 70}")
    print(f"ANALYZING: {mother_name}")
    print('=' * 70)

    print(f"Projection matrix shape: {projection_kernel.shape}")

    # Convert to numpy for eigendecomposition
    kernel_np = np.array(projection_kernel)

    # Compute eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(kernel_np.T @ kernel_np)

    # Sort in descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Compute statistics
    total_variance = np.sum(eigenvalues)
    variance_ratios = eigenvalues / (total_variance + 1e-10)
    cumulative_variance = np.cumsum(variance_ratios)

    print(f"\nEigenvalue Statistics:")
    print(f"  Total variance: {total_variance:.2f}")
    print(f"  Max eigenvalue: {eigenvalues[0]:.4f}")
    print(f"  Min eigenvalue: {eigenvalues[-1]:.6f}")
    print(f"  Condition number: {eigenvalues[0] / (eigenvalues[-1] + 1e-10):.2e}")

    print(f"\nTop 5 eigenvalues:")
    for i in range(min(5, len(eigenvalues))):
        print(f"  λ_{i}: {eigenvalues[i]:.4f} (explains {variance_ratios[i]*100:.2f}%)")

    # Effective rank
    effective_rank = np.sum(variance_ratios > 0.01)  # >1% variance

    # Dimensions for 90% variance
    dims_90 = np.argmax(cumulative_variance >= 0.90) + 1 if np.any(cumulative_variance >= 0.90) else len(eigenvalues)

    print(f"\nDimensions for 90% variance: {dims_90} / {len(eigenvalues)}")
    print(f"Effective rank (>1% variance each): {int(effective_rank)}")

    stats = {
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors,
        'variance_ratios': variance_ratios,
        'cumulative_variance': cumulative_variance,
        'total_variance': total_variance,
        'effective_rank': effective_rank,
        'dims_90': dims_90,
        'top_eigenvalue_ratio': variance_ratios[0]
    }

    return stats


def analyze_cross_mother_orthogonality(projection_matrices):
    """
    CRITICAL: Analyze orthogonality BETWEEN the 6 mother projections.
    This validates whether the steering loss successfully kept mothers separate.

    Args:
        projection_matrices: List of 6 projection matrices

    Returns:
        orthogonality_matrix: 6x6 matrix of pairwise orthogonality scores
    """
    print(f"\n{'=' * 70}")
    print("CROSS-MOTHER ORTHOGONALITY ANALYSIS")
    print('=' * 70)

    n_mothers = len(projection_matrices)
    orthogonality_matrix = np.zeros((n_mothers, n_mothers))

    for i in range(n_mothers):
        for j in range(n_mothers):
            P_i = np.array(projection_matrices[i])
            P_j = np.array(projection_matrices[j])

            if i == j:
                # Self-orthogonality (should be ~1 if orthonormal)
                gram = P_i.T @ P_i
                identity = np.eye(P_i.shape[1])
                deviation = np.linalg.norm(gram - identity, ord='fro')
                orthogonality_matrix[i, j] = 1.0 / (1.0 + deviation)
            else:
                # Cross-orthogonality (should be ~0 if orthogonal)
                cross_gram = P_i.T @ P_j
                cross_product_norm = np.linalg.norm(cross_gram, ord='fro')
                # Normalize by dimensionality
                max_norm = np.sqrt(P_i.shape[0] * P_i.shape[1])
                orthogonality_matrix[i, j] = cross_product_norm / max_norm

    print("\nOrthogonality Matrix (6x6):")
    print("  Diagonal: self-orthogonality (should be ~1.0)")
    print("  Off-diagonal: cross-orthogonality (should be ~0.0)\n")

    # Print header
    print("        ", end="")
    for i in range(n_mothers):
        print(f"  M{i+1}  ", end="")
    print()

    # Print matrix
    for i in range(n_mothers):
        print(f"  M{i+1}  ", end="")
        for j in range(n_mothers):
            if i == j:
                print(f" {orthogonality_matrix[i, j]:.3f} ", end="")
            else:
                print(f" {orthogonality_matrix[i, j]:.3f} ", end="")
        print()

    # Compute statistics
    diagonal = np.diag(orthogonality_matrix)
    off_diagonal_mask = ~np.eye(n_mothers, dtype=bool)
    off_diagonal = orthogonality_matrix[off_diagonal_mask]

    print(f"\nDiagonal (self-orthogonality):")
    print(f"  Mean: {np.mean(diagonal):.4f}")
    print(f"  Std:  {np.std(diagonal):.4f}")

    print(f"\nOff-diagonal (cross-orthogonality):")
    print(f"  Mean: {np.mean(off_diagonal):.4f}")
    print(f"  Std:  {np.std(off_diagonal):.4f}")
    print(f"  Max:  {np.max(off_diagonal):.4f}")

    # Interpretation
    avg_cross_ortho = np.mean(off_diagonal)
    if avg_cross_ortho < 0.1:
        interpretation = "EXCELLENT SEPARATION - Steering loss worked perfectly!"
    elif avg_cross_ortho < 0.3:
        interpretation = "GOOD SEPARATION - Mothers are mostly orthogonal"
    elif avg_cross_ortho < 0.5:
        interpretation = "MODERATE SEPARATION - Some overlap between mothers"
    else:
        interpretation = "POOR SEPARATION - Significant overlap, steering loss may have failed"

    print(f"\nInterpretation: {interpretation}")

    return {
        'orthogonality_matrix': orthogonality_matrix,
        'avg_self_orthogonality': np.mean(diagonal),
        'avg_cross_orthogonality': avg_cross_ortho,
        'interpretation': interpretation
    }


def visualize_results(all_stats, cross_ortho_stats, output_dir='./outputs'):
    """Visualize eigenanalysis results for all 6 mothers."""
    print(f"\n{'=' * 70}")
    print("GENERATING VISUALIZATIONS")
    print('=' * 70)

    Path(output_dir).mkdir(exist_ok=True, parents=True)

    # Figure 1: Eigenvalue spectra for all 6 mothers
    fig1, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i, (name, stats) in enumerate(zip(MOTHER_NAMES, all_stats)):
        n_plot = min(30, len(stats['eigenvalues']))
        axes[i].bar(range(n_plot), stats['eigenvalues'][:n_plot], alpha=0.7, edgecolor='black')
        axes[i].set_xlabel('Component Index')
        axes[i].set_ylabel('Eigenvalue')
        axes[i].set_title(f'{name}\nTop {n_plot} Eigenvalues')
        axes[i].grid(True, alpha=0.3)
        axes[i].set_yscale('log')

    plt.tight_layout()
    path1 = Path(output_dir) / 'six_mothers_eigenvalues.png'
    plt.savefig(path1, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {path1}")
    plt.close()

    # Figure 2: Variance explained
    fig2, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i, (name, stats) in enumerate(zip(MOTHER_NAMES, all_stats)):
        n_plot = min(30, len(stats['variance_ratios']))
        axes[i].plot(stats['cumulative_variance'][:n_plot] * 100, linewidth=2, marker='o', markersize=3)
        axes[i].axhline(y=90, color='r', linestyle='--', alpha=0.7, label='90%')
        axes[i].set_xlabel('Number of Components')
        axes[i].set_ylabel('Cumulative Variance (%)')
        axes[i].set_title(f'{name}\nCumulative Variance Explained')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    path2 = Path(output_dir) / 'six_mothers_variance.png'
    plt.savefig(path2, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {path2}")
    plt.close()

    # Figure 3: Cross-mother orthogonality heatmap
    fig3, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(cross_ortho_stats['orthogonality_matrix'], cmap='RdYlGn_r', vmin=0, vmax=1)

    # Labels
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels([f'M{i+1}' for i in range(6)])
    ax.set_yticklabels([f'M{i+1}' for i in range(6)])

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Orthogonality Score', rotation=270, labelpad=20)

    # Add text annotations
    for i in range(6):
        for j in range(6):
            text = ax.text(j, i, f'{cross_ortho_stats["orthogonality_matrix"][i, j]:.3f}',
                          ha="center", va="center", color="black", fontsize=10)

    ax.set_title('Cross-Mother Orthogonality Matrix\n(Diagonal=self, Off-diagonal=cross)')
    plt.tight_layout()

    path3 = Path(output_dir) / 'six_mothers_orthogonality_heatmap.png'
    plt.savefig(path3, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {path3}")
    plt.close()

    return [path1, path2, path3]


if __name__ == "__main__":
    print("=" * 70)
    print("6-MOTHER ARCHITECTURE EIGENANALYSIS")
    print("=" * 70)

    # Load checkpoint
    checkpoint_path = Path('./checkpoints/stage1e_six_mothers/final_model.pkl')

    if not checkpoint_path.exists():
        print(f"\n✗ Checkpoint not found: {checkpoint_path}")
        print("  Please run train_stage1e_six_mothers.py first")
        exit(1)

    checkpoint = load_checkpoint(checkpoint_path)
    params = checkpoint['params']

    # Extract projection matrices for all 6 mothers
    print("\nExtracting projection matrices...")
    projection_matrices = []

    for i in range(6):
        mother_key = f'mother_{i}'
        if 'mother_layers' in params and mother_key in params['mother_layers']:
            proj = params['mother_layers'][mother_key]['projection_kernel']
            projection_matrices.append(proj)
            print(f"  ✓ Found {MOTHER_NAMES[i]}: {proj.shape}")
        else:
            print(f"  ✗ Missing {MOTHER_NAMES[i]}")
            print(f"    Expected: params['mother_layers']['{mother_key}']['projection_kernel']")
            print(f"    Available: {list(params.keys())}")
            exit(1)

    # Analyze each mother individually
    print("\n" + "=" * 70)
    print("INDIVIDUAL MOTHER ANALYSIS")
    print("=" * 70)

    all_stats = []
    for i, (proj, name) in enumerate(zip(projection_matrices, MOTHER_NAMES)):
        stats = analyze_single_projection(proj, name)
        all_stats.append(stats)

    # Analyze cross-mother orthogonality (CRITICAL!)
    cross_ortho_stats = analyze_cross_mother_orthogonality(projection_matrices)

    # Visualize
    viz_paths = visualize_results(all_stats, cross_ortho_stats)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY REPORT")
    print("=" * 70)

    print("\nIndividual Mother Statistics:")
    for i, (name, stats) in enumerate(zip(MOTHER_NAMES, all_stats)):
        print(f"\n{name}:")
        print(f"  Effective rank: {int(stats['effective_rank'])} / {projection_matrices[i].shape[0]}")
        print(f"  Dims for 90% variance: {stats['dims_90']}")
        print(f"  Top eigenvalue explains: {stats['top_eigenvalue_ratio']*100:.2f}%")

        if stats['top_eigenvalue_ratio'] > 0.9:
            print(f"  ⚠ WARNING: Single dimension dominance")
        elif stats['top_eigenvalue_ratio'] > 0.5:
            print(f"  ⚠ CONCERN: Limited diversity")
        else:
            print(f"  ✓ GOOD: Variance spread across components")

    print(f"\nCross-Mother Orthogonality:")
    print(f"  Average self-orthogonality: {cross_ortho_stats['avg_self_orthogonality']:.4f}")
    print(f"  Average cross-orthogonality: {cross_ortho_stats['avg_cross_orthogonality']:.4f}")
    print(f"  {cross_ortho_stats['interpretation']}")

    print("\nVisualizations:")
    for path in viz_paths:
        print(f"  {path}")

    print("\n" + "=" * 70)
    print("EIGENANALYSIS COMPLETE")
    print("=" * 70)
