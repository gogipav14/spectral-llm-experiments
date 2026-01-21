"""
Eigenanalysis for Single Mother Layer (M₁)

Analyzes the projection matrix learned by the Logic layer to understand:
1. Principal components and variance explained
2. Effective dimensionality
3. Whether the layer learned a meaningful subspace
"""

import jax
import jax.numpy as jnp
import pickle
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def load_checkpoint(checkpoint_path):
    """Load trained model checkpoint."""
    print(f"Loading checkpoint: {checkpoint_path}")
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)
    print(f"  Epoch: {checkpoint['epoch']}")
    return checkpoint


def analyze_projection_matrix(projection_kernel):
    """
    Analyze the learned projection matrix using eigendecomposition.

    Args:
        projection_kernel: (dim, dim) projection matrix

    Returns:
        eigenvalues: Sorted eigenvalues
        eigenvectors: Corresponding eigenvectors
        stats: Dictionary with statistics
    """
    print("\n" + "=" * 70)
    print("EIGENANALYSIS: Projection Matrix")
    print("=" * 70)

    print(f"\nProjection matrix shape: {projection_kernel.shape}")
    print(f"  Analyzing {projection_kernel.shape[0]}-dimensional projection...")

    # Convert to numpy for eigendecomposition
    kernel_np = np.array(projection_kernel)

    # Compute eigenvalues and eigenvectors
    print("\nComputing eigendecomposition...")
    eigenvalues, eigenvectors = np.linalg.eigh(kernel_np.T @ kernel_np)

    # Sort in descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Compute statistics
    total_variance = np.sum(eigenvalues)
    variance_ratios = eigenvalues / total_variance

    print(f"\nEigenvalue Statistics:")
    print(f"  Total variance: {total_variance:.2f}")
    print(f"  Max eigenvalue: {eigenvalues[0]:.4f}")
    print(f"  Min eigenvalue: {eigenvalues[-1]:.6f}")
    print(f"  Condition number: {eigenvalues[0] / (eigenvalues[-1] + 1e-10):.2e}")

    print(f"\nTop 10 eigenvalues:")
    for i in range(min(10, len(eigenvalues))):
        print(f"  λ_{i}: {eigenvalues[i]:.4f} (explains {variance_ratios[i]*100:.2f}% variance)")

    # Cumulative variance
    cumulative_variance = np.cumsum(variance_ratios)

    # Find dimensions needed for 90%, 95%, 99% variance
    for threshold in [0.90, 0.95, 0.99]:
        n_dims = np.argmax(cumulative_variance >= threshold) + 1
        print(f"\nDimensions for {threshold*100:.0f}% variance: {n_dims} / {len(eigenvalues)}")

    stats = {
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors,
        'variance_ratios': variance_ratios,
        'cumulative_variance': cumulative_variance,
        'total_variance': total_variance,
        'effective_rank': np.sum(variance_ratios > 0.01)  # >1% variance
    }

    print(f"\nEffective rank (>1% variance each): {int(stats['effective_rank'])}")

    return stats


def visualize_eigenanalysis(stats, output_dir='./outputs'):
    """Visualize eigenanalysis results."""
    print("\n" + "=" * 70)
    print("VISUALIZATION: Eigenanalysis")
    print("=" * 70)

    Path(output_dir).mkdir(exist_ok=True, parents=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Eigenvalue spectrum
    n_plot = min(50, len(stats['eigenvalues']))
    axes[0, 0].bar(range(n_plot), stats['eigenvalues'][:n_plot], alpha=0.7, edgecolor='black')
    axes[0, 0].set_xlabel('Component Index')
    axes[0, 0].set_ylabel('Eigenvalue')
    axes[0, 0].set_title(f'Top {n_plot} Eigenvalues')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_yscale('log')

    # Plot 2: Variance explained
    axes[0, 1].bar(range(n_plot), stats['variance_ratios'][:n_plot] * 100,
                   alpha=0.7, edgecolor='black', color='orange')
    axes[0, 1].set_xlabel('Component Index')
    axes[0, 1].set_ylabel('Variance Explained (%)')
    axes[0, 1].set_title(f'Variance Explained per Component')
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Cumulative variance
    axes[1, 0].plot(stats['cumulative_variance'][:n_plot] * 100,
                    linewidth=2, marker='o', markersize=3)
    axes[1, 0].axhline(y=90, color='r', linestyle='--', label='90%')
    axes[1, 0].axhline(y=95, color='orange', linestyle='--', label='95%')
    axes[1, 0].axhline(y=99, color='g', linestyle='--', label='99%')
    axes[1, 0].set_xlabel('Number of Components')
    axes[1, 0].set_ylabel('Cumulative Variance Explained (%)')
    axes[1, 0].set_title('Cumulative Variance Explained')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Eigenvalue distribution (log-log)
    axes[1, 1].loglog(range(1, len(stats['eigenvalues']) + 1),
                      stats['eigenvalues'], linewidth=2)
    axes[1, 1].set_xlabel('Component Rank (log scale)')
    axes[1, 1].set_ylabel('Eigenvalue (log scale)')
    axes[1, 1].set_title('Eigenvalue Decay (log-log plot)')
    axes[1, 1].grid(True, alpha=0.3, which='both')

    plt.tight_layout()

    output_path = Path(output_dir) / 'logic_layer_eigenanalysis.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved: {output_path}")

    return output_path


def analyze_orthogonality(projection_kernel):
    """
    Check if the learned projection is orthogonal.

    Args:
        projection_kernel: (dim, dim) projection matrix

    Returns:
        orthogonality_score: How close to orthogonal (1.0 = perfect)
    """
    print("\n" + "=" * 70)
    print("ORTHOGONALITY ANALYSIS")
    print("=" * 70)

    kernel_np = np.array(projection_kernel)

    # Compute Gram matrix: K^T @ K
    gram = kernel_np.T @ kernel_np

    # For orthogonal matrix, K^T @ K = I
    identity = np.eye(kernel_np.shape[1])

    # Measure deviation from identity
    deviation = np.linalg.norm(gram - identity, ord='fro')
    orthogonality_score = 1.0 / (1.0 + deviation)

    print(f"\nGram matrix (K^T @ K) statistics:")
    print(f"  Frobenius norm deviation from I: {deviation:.4f}")
    print(f"  Orthogonality score: {orthogonality_score:.4f} (1.0 = perfect)")

    # Check diagonal and off-diagonal
    diagonal = np.diag(gram)
    off_diagonal = gram - np.diag(diagonal)

    print(f"\nDiagonal elements (should be ~1):")
    print(f"  Mean: {np.mean(diagonal):.4f}")
    print(f"  Std:  {np.std(diagonal):.4f}")

    print(f"\nOff-diagonal elements (should be ~0):")
    print(f"  Mean: {np.mean(off_diagonal):.6f}")
    print(f"  Std:  {np.std(off_diagonal):.4f}")
    print(f"  Max:  {np.max(np.abs(off_diagonal)):.4f}")

    if orthogonality_score > 0.95:
        interpretation = "HIGHLY ORTHOGONAL (initialized correctly)"
    elif orthogonality_score > 0.8:
        interpretation = "MOSTLY ORTHOGONAL (some drift during training)"
    elif orthogonality_score > 0.5:
        interpretation = "PARTIALLY ORTHOGONAL (significant drift)"
    else:
        interpretation = "NON-ORTHOGONAL (learned new subspace)"

    print(f"\nInterpretation: {interpretation}")

    return {
        'orthogonality_score': orthogonality_score,
        'deviation': deviation,
        'interpretation': interpretation
    }


if __name__ == "__main__":
    print("=" * 70)
    print("M₁ LOGIC LAYER EIGENANALYSIS")
    print("=" * 70)

    # Load checkpoint
    checkpoint_path = Path('./checkpoints/stage1a_logic/epoch_5.pkl')

    if not checkpoint_path.exists():
        print(f"\n✗ Checkpoint not found: {checkpoint_path}")
        print("  Please run train_stage1a_logic_only.py first")
        exit(1)

    checkpoint = load_checkpoint(checkpoint_path)
    params = checkpoint['params']

    # Extract projection matrix
    projection_kernel = params['logic_mother']['projection_kernel']

    print(f"\nAnalyzing projection matrix:")
    print(f"  Shape: {projection_kernel.shape}")
    print(f"  Dtype: {projection_kernel.dtype}")

    # Analysis 1: Eigenanalysis
    stats = analyze_projection_matrix(projection_kernel)

    # Analysis 2: Orthogonality
    ortho_stats = analyze_orthogonality(projection_kernel)

    # Visualization
    viz_path = visualize_eigenanalysis(stats)

    print("\n" + "=" * 70)
    print("EIGENANALYSIS COMPLETE")
    print("=" * 70)

    print("\nKey Findings:")
    print(f"  1. Effective rank: {int(stats['effective_rank'])} / {projection_kernel.shape[0]}")
    print(f"  2. Top eigenvalue: {stats['eigenvalues'][0]:.4f}")
    print(f"  3. Variance by PC1: {stats['variance_ratios'][0]*100:.2f}%")
    print(f"  4. Orthogonality: {ortho_stats['orthogonality_score']:.4f} ({ortho_stats['interpretation']})")
    print(f"  5. Visualization: {viz_path}")

    print("\nInterpretation:")
    if stats['variance_ratios'][0] > 0.9:
        print("  ⚠ WARNING: PC1 explains >90% variance - representation may be collapsed")
        print("  This is the same issue we saw before - single dimension dominance")
    elif stats['variance_ratios'][0] > 0.5:
        print("  ⚠ CONCERN: PC1 explains >50% variance - limited diversity")
    else:
        print("  ✓ GOOD: Variance is spread across multiple components")

    dims_90 = np.argmax(stats['cumulative_variance'] >= 0.90) + 1
    print(f"\n  Effective dimensionality (90% variance): {dims_90} / {projection_kernel.shape[0]}")

    if dims_90 < 10:
        print(f"  → Low effective dimensionality suggests learning a low-rank subspace")
    elif dims_90 < 100:
        print(f"  → Moderate dimensionality - reasonable for a single cognitive dimension")
    else:
        print(f"  → High dimensionality - full-rank representation")

    print("\n✓ Analysis complete. Check visualizations in ./outputs/")
