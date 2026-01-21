"""
N-Optimization: Find optimal number of Mother Layers using eigenvalue analysis + MI verification.
Reference: GenAIResponse (14) & (16) from original research

Usage:
    python optimize_n.py

Output:
    ./data/mother_vectors.npy - (embedding_dim, N_opt) basis vectors
    ./outputs/n_optimization.png - Diagnostic plots
"""

import numpy as np
from sklearn.decomposition import PCA
from scipy.stats import entropy
import matplotlib.pyplot as plt
from pathlib import Path
import json


def find_optimal_N(
    embeddings,
    eigen_threshold=0.05,
    mi_threshold=0.1,
    N_min=3,
    N_max=10,
    visualize=True
):
    """
    Find optimal N using eigenvalue spectrum and mutual information orthogonality.

    Args:
        embeddings: (num_samples, embedding_dim) array of reasoning embeddings
        eigen_threshold: Keep dimensions where λᵢ/λ_max > threshold
        mi_threshold: Orthogonality constraint: I(Mᵢ; Mⱼ) < threshold
        N_min, N_max: Bounds for N search
        visualize: Plot eigenvalue spectrum

    Returns:
        N_opt: Optimal number of Mother Layers
        mother_vectors: (embedding_dim, N_opt) matrix of Mother Layer basis vectors
        metadata: Dictionary with diagnostic info
    """

    print("=" * 70)
    print("PHASE 2: N-OPTIMIZATION")
    print("=" * 70)

    # Step 1: Center data
    X_centered = embeddings - np.mean(embeddings, axis=0)
    print(f"\n[1/6] Data shape: {X_centered.shape}")
    print(f"  Mean: {X_centered.mean():.6f} (should be ~0)")

    # Step 2: Compute covariance matrix
    print("\n[2/6] Computing covariance matrix...")
    covariance = np.cov(X_centered.T)
    print(f"  Covariance shape: {covariance.shape}")

    # Step 3: Eigendecomposition
    print("\n[3/6] Performing eigendecomposition...")
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    # Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    print(f"  Total eigenvalues: {len(eigenvalues)}")

    # Step 4: Apply eigenvalue threshold
    print(f"\n[4/6] Applying eigenvalue threshold ({eigen_threshold * 100:.1f}% of max)...")
    max_eigenvalue = eigenvalues[0]
    relative_eigenvalues = eigenvalues / max_eigenvalue

    print(f"  Max eigenvalue: {max_eigenvalue:.4f}")
    print(f"  Top 10 relative eigenvalues:")
    for i in range(min(10, len(relative_eigenvalues))):
        marker = "✓" if relative_eigenvalues[i] > eigen_threshold else "✗"
        print(f"    λ{i}: {relative_eigenvalues[i]:.4f} {marker}")

    N_from_eigenvalues = np.sum(relative_eigenvalues > eigen_threshold)
    print(f"\n  N from eigenvalue threshold: {N_from_eigenvalues}")

    # Step 5: Mutual information verification
    print(f"\n[5/6] Verifying orthogonality (MI threshold: {mi_threshold})...")

    # Project data onto principal components
    N_test = min(N_from_eigenvalues + 2, len(eigenvalues))  # Test a bit more
    mother_projections = X_centered @ eigenvectors[:, :N_test]

    # Compute pairwise MI
    max_mi = 0
    mi_pairs = []

    print(f"  Testing {N_test} components...")
    for i in range(N_test):
        for j in range(i+1, N_test):
            mi = compute_mutual_information(
                mother_projections[:, i],
                mother_projections[:, j],
                bins=20
            )
            mi_pairs.append((i, j, mi))
            max_mi = max(max_mi, mi)

            if i < 8 and j < 8:  # Print first few
                status = "✓" if mi < mi_threshold else "✗"
                print(f"  I(M{i}; M{j}) = {mi:.4f} {status}")

    # Select N such that all pairs have MI < threshold
    N_opt = N_from_eigenvalues
    while N_opt > N_min:
        # Check if all pairs (0..N_opt) satisfy MI constraint
        all_valid = True
        for i, j, mi in mi_pairs:
            if i < N_opt and j < N_opt and mi >= mi_threshold:
                all_valid = False
                break

        if all_valid:
            break
        N_opt -= 1

    # Clamp to bounds
    N_opt = max(N_min, min(N_opt, N_max))

    print(f"\n{'='*70}")
    print(f"OPTIMAL N: {N_opt}")
    print(f"{'='*70}")

    explained_variance = np.sum(relative_eigenvalues[:N_opt])
    print(f"Explained variance: {explained_variance * 100:.1f}%")

    # Verify final orthogonality
    print(f"\nFinal orthogonality check for N={N_opt}:")
    max_mi_final = 0
    for i in range(N_opt):
        for j in range(i+1, N_opt):
            mi = next((mi for ii, jj, mi in mi_pairs if ii == i and jj == j), 0)
            max_mi_final = max(max_mi_final, mi)
            status = "✓" if mi < mi_threshold else "✗"
            print(f"  I(M{i}; M{j}) = {mi:.4f} {status}")

    print(f"\nMax MI: {max_mi_final:.4f} (threshold: {mi_threshold})")

    # Extract Mother Layer basis vectors
    mother_vectors = eigenvectors[:, :N_opt].astype(np.float32)

    # Step 6: Visualization
    if visualize:
        print(f"\n[6/6] Generating visualizations...")
        Path('./outputs').mkdir(exist_ok=True, parents=True)

        plt.figure(figsize=(14, 5))

        # Plot 1: Eigenvalue spectrum
        plt.subplot(1, 3, 1)
        n_plot = min(20, len(relative_eigenvalues))
        plt.bar(range(n_plot), relative_eigenvalues[:n_plot], color='steelblue')
        plt.axhline(y=eigen_threshold, color='r', linestyle='--',
                   label=f'Threshold ({eigen_threshold})')
        plt.axvline(x=N_opt - 0.5, color='g', linestyle='--',
                   label=f'N_opt={N_opt}', linewidth=2)
        plt.xlabel('Component Index')
        plt.ylabel('Relative Eigenvalue (λᵢ/λ_max)')
        plt.title('Eigenvalue Spectrum')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Plot 2: Cumulative explained variance
        plt.subplot(1, 3, 2)
        cumsum = np.cumsum(relative_eigenvalues[:n_plot])
        plt.plot(range(n_plot), cumsum, marker='o', color='darkblue')
        plt.axvline(x=N_opt - 0.5, color='g', linestyle='--',
                   label=f'N_opt={N_opt}', linewidth=2)
        plt.axhline(y=explained_variance, color='orange', linestyle='--',
                   label=f'Variance at N_opt: {explained_variance:.2%}')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Explained Variance')
        plt.title('Cumulative Variance Explained')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Plot 3: MI distribution
        plt.subplot(1, 3, 3)
        mi_values = [mi for _, _, mi in mi_pairs if mi < 0.5]
        plt.hist(mi_values, bins=20, color='teal', alpha=0.7, edgecolor='black')
        plt.axvline(x=mi_threshold, color='r', linestyle='--',
                   label=f'Threshold ({mi_threshold})', linewidth=2)
        plt.xlabel('Mutual Information')
        plt.ylabel('Count')
        plt.title('MI Distribution (Orthogonality)')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('./outputs/n_optimization.png', dpi=150, bbox_inches='tight')
        print(f"  ✓ Saved plot to ./outputs/n_optimization.png")

    # Metadata
    metadata = {
        'N_opt': int(N_opt),
        'explained_variance': float(explained_variance),
        'eigenvalues_top20': eigenvalues[:20].tolist(),
        'relative_eigenvalues_top20': relative_eigenvalues[:20].tolist(),
        'max_mi': float(max_mi_final),
        'eigen_threshold': eigen_threshold,
        'mi_threshold': mi_threshold,
        'N_min': N_min,
        'N_max': N_max,
        'embedding_dim': embeddings.shape[1],
        'num_samples': embeddings.shape[0],
    }

    return N_opt, mother_vectors, metadata


def compute_mutual_information(x, y, bins=10):
    """
    Estimate mutual information via histogram binning.

    I(X; Y) = H(X) + H(Y) - H(X, Y)

    Args:
        x, y: 1D arrays
        bins: Number of bins for discretization

    Returns:
        mi: Mutual information estimate
    """

    # Discretize to bins
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()

    # Handle edge case where all values are the same
    if x_min == x_max or y_min == y_max:
        return 0.0

    x_bin_edges = np.linspace(x_min, x_max, bins+1)
    y_bin_edges = np.linspace(y_min, y_max, bins+1)

    x_binned = np.digitize(x, x_bin_edges) - 1
    y_binned = np.digitize(y, y_bin_edges) - 1

    # Clip to valid range
    x_binned = np.clip(x_binned, 0, bins - 1)
    y_binned = np.clip(y_binned, 0, bins - 1)

    # Compute joint distribution
    joint_hist = np.zeros((bins, bins))
    for xi, yi in zip(x_binned, y_binned):
        joint_hist[xi, yi] += 1

    joint_dist = joint_hist / joint_hist.sum()

    # Marginal distributions
    p_x = joint_dist.sum(axis=1)
    p_y = joint_dist.sum(axis=0)

    # Compute entropies (using natural log, convert to bits)
    def safe_entropy(p):
        p_nonzero = p[p > 0]
        return -np.sum(p_nonzero * np.log2(p_nonzero))

    H_x = safe_entropy(p_x)
    H_y = safe_entropy(p_y)
    H_xy = safe_entropy(joint_dist.flatten())

    # MI = H(X) + H(Y) - H(X, Y)
    mi = H_x + H_y - H_xy

    return max(0, mi)  # Ensure non-negative


if __name__ == "__main__":
    import os

    # Create output directory
    Path('./outputs').mkdir(exist_ok=True, parents=True)

    # Load embeddings from Phase 1
    print("Loading reasoning embeddings...")
    embeddings_path = './data/reasoning_embeddings.npy'

    if not os.path.exists(embeddings_path):
        print(f"\n✗ ERROR: {embeddings_path} not found!")
        print("  Please run data_prep.py first (Phase 1)")
        exit(1)

    embeddings = np.load(embeddings_path)
    print(f"Loaded embeddings with shape: {embeddings.shape}\n")

    # Run N-optimization
    N_opt, mother_vectors, metadata = find_optimal_N(
        embeddings,
        eigen_threshold=0.05,
        mi_threshold=0.1,
        N_min=3,
        N_max=10,
        visualize=True
    )

    # Save results
    print(f"\n{'='*70}")
    print("SAVING RESULTS")
    print(f"{'='*70}")

    # Save mother vectors
    np.save('./data/mother_vectors.npy', mother_vectors)
    print(f"✓ Mother vectors: ./data/mother_vectors.npy (shape: {mother_vectors.shape})")

    # Save metadata
    with open('./outputs/n_optimization_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata: ./outputs/n_optimization_metadata.json")

    print(f"\n{'='*70}")
    print(f"N-OPTIMIZATION COMPLETE")
    print(f"{'='*70}")
    print(f"\nOptimal N: {N_opt}")
    print(f"Explained variance: {metadata['explained_variance']*100:.1f}%")
    print(f"Max mutual information: {metadata['max_mi']:.4f}")
    print(f"\n✓ Phase 2 complete. Use N={N_opt} for Phase 3+")
    print(f"\nNext: Implement JAX core modules (Phase 3)")
