"""
Extract Routing Eigenvectors from Trained 6-Mother Model

This script extracts the top-k eigenvectors from each trained mother layer
to use as orthogonal routing directions for a truth-based expert system.

The idea:
1. Each mother learned a subspace for its cognitive dimension
2. The top eigenvectors represent the principal directions in that subspace
3. We can use these as routing directions for expert assignment
4. Input vectors are projected onto these directions to determine expert routing
"""

import jax
import jax.numpy as jnp
import pickle
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


MOTHER_NAMES = [
    'Logic',
    'Epistemic',
    'Temporal',
    'Causal',
    'Domain',
    'Ethics'
]


def load_checkpoint(checkpoint_path):
    """Load trained model checkpoint."""
    print(f"Loading checkpoint: {checkpoint_path}")
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)
    return checkpoint


def extract_top_eigenvectors(projection_kernel, k=64, mother_name=""):
    """
    Extract top-k eigenvectors from a projection matrix.

    Args:
        projection_kernel: (dim, dim) projection matrix
        k: Number of top eigenvectors to extract
        mother_name: Name for logging

    Returns:
        top_eigenvectors: (dim, k) matrix of top-k eigenvectors
        top_eigenvalues: (k,) vector of corresponding eigenvalues
        variance_explained: Float, cumulative variance explained by top-k
    """
    print(f"\nExtracting eigenvectors for {mother_name}:")

    kernel_np = np.array(projection_kernel)

    # Compute eigendecomposition of P^T @ P
    eigenvalues, eigenvectors = np.linalg.eigh(kernel_np.T @ kernel_np)

    # Sort in descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Extract top-k
    top_eigenvalues = eigenvalues[:k]
    top_eigenvectors = eigenvectors[:, :k]

    # Compute variance explained
    total_variance = np.sum(eigenvalues)
    variance_explained = np.sum(top_eigenvalues) / (total_variance + 1e-10)

    print(f"  Shape: {top_eigenvectors.shape}")
    print(f"  Top eigenvalue: {top_eigenvalues[0]:.4f}")
    print(f"  Variance explained by top-{k}: {variance_explained*100:.2f}%")
    print(f"  Effective rank: {np.sum(eigenvalues > 0.01):.0f}")

    return top_eigenvectors, top_eigenvalues, variance_explained


def create_routing_matrix(all_eigenvectors, normalize=True):
    """
    Create a routing matrix from all mother eigenvectors.

    Args:
        all_eigenvectors: List of (dim, k) eigenvector matrices for each mother
        normalize: Whether to normalize the routing vectors

    Returns:
        routing_matrix: (dim, 6*k) matrix where each column is a routing direction
        routing_labels: Labels indicating which mother each direction belongs to
    """
    print(f"\n{'='*70}")
    print("CREATING ROUTING MATRIX")
    print('='*70)

    # Concatenate all eigenvectors
    routing_matrix = np.concatenate(all_eigenvectors, axis=1)

    # Create labels
    routing_labels = []
    for i, evecs in enumerate(all_eigenvectors):
        k = evecs.shape[1]
        routing_labels.extend([i] * k)

    if normalize:
        # Normalize each routing vector
        norms = np.linalg.norm(routing_matrix, axis=0, keepdims=True)
        routing_matrix = routing_matrix / (norms + 1e-10)

    print(f"  Routing matrix shape: {routing_matrix.shape}")
    print(f"  Number of routing directions: {routing_matrix.shape[1]}")
    print(f"  Routing labels: {len(routing_labels)}")

    return routing_matrix, np.array(routing_labels)


def verify_orthogonality(routing_matrix, routing_labels, threshold=0.3):
    """
    Verify orthogonality of routing directions.

    Args:
        routing_matrix: (dim, n_directions) routing matrix
        routing_labels: (n_directions,) labels indicating mother assignment
        threshold: Threshold for warning about non-orthogonal directions
    """
    print(f"\n{'='*70}")
    print("VERIFYING ROUTING ORTHOGONALITY")
    print('='*70)

    n_directions = routing_matrix.shape[1]

    # Compute gram matrix
    gram = routing_matrix.T @ routing_matrix

    # Within-mother orthogonality
    print("\nWithin-Mother Orthogonality:")
    for i, name in enumerate(MOTHER_NAMES):
        mask = routing_labels == i
        if np.sum(mask) == 0:
            continue

        indices = np.where(mask)[0]
        sub_gram = gram[np.ix_(indices, indices)]

        # Off-diagonal elements (should be small if orthogonal)
        off_diag = sub_gram - np.diag(np.diag(sub_gram))
        avg_off_diag = np.mean(np.abs(off_diag))
        max_off_diag = np.max(np.abs(off_diag))

        print(f"  {name}:")
        print(f"    Avg off-diagonal: {avg_off_diag:.4f}")
        print(f"    Max off-diagonal: {max_off_diag:.4f}")

        if max_off_diag > threshold:
            print(f"    ⚠️  WARNING: Some directions are not orthogonal!")

    # Cross-mother orthogonality
    print("\nCross-Mother Orthogonality:")
    for i in range(len(MOTHER_NAMES)):
        for j in range(i+1, len(MOTHER_NAMES)):
            mask_i = routing_labels == i
            mask_j = routing_labels == j

            if np.sum(mask_i) == 0 or np.sum(mask_j) == 0:
                continue

            indices_i = np.where(mask_i)[0]
            indices_j = np.where(mask_j)[0]

            cross_gram = gram[np.ix_(indices_i, indices_j)]
            avg_cross = np.mean(np.abs(cross_gram))
            max_cross = np.max(np.abs(cross_gram))

            print(f"  {MOTHER_NAMES[i]} ↔ {MOTHER_NAMES[j]}:")
            print(f"    Avg: {avg_cross:.4f}, Max: {max_cross:.4f}")


def create_routing_function(routing_matrix, routing_labels):
    """
    Create a JAX routing function that assigns inputs to experts.

    Args:
        routing_matrix: (dim, n_directions) routing matrix
        routing_labels: (n_directions,) mother labels

    Returns:
        routing_fn: Function that computes routing scores
    """
    print(f"\n{'='*70}")
    print("CREATING ROUTING FUNCTION")
    print('='*70)

    # Precompute routing matrices for each mother (JAX-compatible)
    mother_routing_matrices = []
    for mother_id in range(6):
        mask = routing_labels == mother_id
        mother_dirs = routing_matrix[:, mask]
        mother_routing_matrices.append(jnp.array(mother_dirs))
        print(f"  Mother {mother_id} ({MOTHER_NAMES[mother_id]}): {mother_dirs.shape[1]} directions")

    def route_to_experts(x):
        """
        Route input vector to experts based on projection onto eigenvector directions.

        Args:
            x: (batch, dim) or (dim,) input vectors

        Returns:
            expert_scores: (batch, 6) or (6,) scores for each mother/expert
        """
        # Ensure x is 2D
        if x.ndim == 1:
            x = x[None, :]
            squeeze = True
        else:
            squeeze = False

        # Compute scores for each mother
        expert_scores = []
        for mother_dirs in mother_routing_matrices:
            # Project onto this mother's directions: (batch, n_dirs)
            projections = x @ mother_dirs
            # Sum absolute magnitudes: (batch,)
            score = jnp.sum(jnp.abs(projections), axis=1)
            expert_scores.append(score)

        # Stack into (batch, 6)
        expert_scores = jnp.stack(expert_scores, axis=1)

        if squeeze:
            expert_scores = expert_scores[0]

        return expert_scores

    # JIT compile
    route_to_experts_jit = jax.jit(route_to_experts)

    print("  ✓ Routing function created and JIT compiled")

    return route_to_experts_jit


def test_routing_function(routing_fn, dim=768):
    """Test the routing function with random inputs."""
    print(f"\n{'='*70}")
    print("TESTING ROUTING FUNCTION")
    print('='*70)

    # Test with random input
    key = jax.random.PRNGKey(42)
    test_input = jax.random.normal(key, (5, dim))

    scores = routing_fn(test_input)

    print(f"\nTest input shape: {test_input.shape}")
    print(f"Expert scores shape: {scores.shape}")
    print(f"\nExample routing scores:")
    for i in range(min(3, scores.shape[0])):
        print(f"  Input {i}:")
        for j, name in enumerate(MOTHER_NAMES):
            print(f"    {name}: {scores[i, j]:.4f}")
        # Show which expert is strongest
        strongest = np.argmax(scores[i])
        print(f"    → Strongest: {MOTHER_NAMES[strongest]}")


def save_routing_artifacts(routing_matrix, routing_labels, routing_fn, output_dir='./routing_artifacts'):
    """Save all routing artifacts for later use."""
    print(f"\n{'='*70}")
    print("SAVING ROUTING ARTIFACTS")
    print('='*70)

    Path(output_dir).mkdir(exist_ok=True, parents=True)

    artifacts = {
        'routing_matrix': routing_matrix,
        'routing_labels': routing_labels,
        'mother_names': MOTHER_NAMES,
        'dim': routing_matrix.shape[0],
        'n_directions': routing_matrix.shape[1]
    }

    output_path = Path(output_dir) / 'routing_eigenvectors.pkl'
    with open(output_path, 'wb') as f:
        pickle.dump(artifacts, f)

    print(f"  ✓ Saved: {output_path}")

    # Also save as numpy for easy loading
    np_path = Path(output_dir) / 'routing_matrix.npy'
    np.save(np_path, routing_matrix)
    print(f"  ✓ Saved: {np_path}")

    labels_path = Path(output_dir) / 'routing_labels.npy'
    np.save(labels_path, routing_labels)
    print(f"  ✓ Saved: {labels_path}")

    return output_path


def visualize_routing_matrix(routing_matrix, routing_labels, output_dir='./outputs'):
    """Visualize the routing matrix structure."""
    print(f"\n{'='*70}")
    print("VISUALIZING ROUTING MATRIX")
    print('='*70)

    Path(output_dir).mkdir(exist_ok=True, parents=True)

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Plot 1: Routing matrix heatmap
    ax = axes[0]
    im = ax.imshow(routing_matrix.T[:100], aspect='auto', cmap='RdBu', vmin=-1, vmax=1)
    ax.set_xlabel('Dimension')
    ax.set_ylabel('Routing Direction (first 100)')
    ax.set_title('Routing Matrix Heatmap (Top 100 directions)')
    plt.colorbar(im, ax=ax)

    # Add vertical lines to separate mothers
    cumsum = 0
    for i in range(len(MOTHER_NAMES)):
        n_dirs = np.sum(routing_labels == i)
        if n_dirs > 0:
            ax.axhline(y=cumsum, color='white', linewidth=2)
            ax.text(-30, cumsum + n_dirs/2, MOTHER_NAMES[i],
                   rotation=0, va='center', fontsize=10, fontweight='bold')
        cumsum += n_dirs

    # Plot 2: Routing direction norms by mother
    ax = axes[1]
    norms_by_mother = []
    for i in range(len(MOTHER_NAMES)):
        mask = routing_labels == i
        if np.sum(mask) > 0:
            norms = np.linalg.norm(routing_matrix[:, mask], axis=0)
            norms_by_mother.append(norms)
        else:
            norms_by_mother.append([])

    positions = []
    labels = []
    for i, norms in enumerate(norms_by_mother):
        if len(norms) > 0:
            positions.append(norms)
            labels.append(MOTHER_NAMES[i])

    ax.boxplot(positions, labels=labels)
    ax.set_ylabel('Routing Vector Norm')
    ax.set_title('Distribution of Routing Vector Norms by Mother')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = Path(output_dir) / 'routing_matrix_visualization.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {output_path}")
    plt.close()


if __name__ == "__main__":
    print("=" * 70)
    print("EXTRACTING ROUTING EIGENVECTORS FROM 6-MOTHER MODEL")
    print("=" * 70)

    # Configuration
    K_EIGENVECTORS = 64  # Number of eigenvectors per mother

    # Load checkpoint
    checkpoint_path = Path('./checkpoints/stage1e_six_mothers/final_model.pkl')

    if not checkpoint_path.exists():
        print(f"\n✗ Checkpoint not found: {checkpoint_path}")
        exit(1)

    checkpoint = load_checkpoint(checkpoint_path)
    params = checkpoint['params']

    # Extract projection matrices
    print("\nExtracting projection matrices...")
    projection_matrices = []

    for i in range(6):
        mother_key = f'mother_{i}'
        proj = params['mother_layers'][mother_key]['projection_kernel']
        projection_matrices.append(proj)
        print(f"  ✓ {MOTHER_NAMES[i]}: {proj.shape}")

    # Extract top-k eigenvectors from each mother
    print(f"\n{'='*70}")
    print(f"EXTRACTING TOP-{K_EIGENVECTORS} EIGENVECTORS PER MOTHER")
    print('='*70)

    all_eigenvectors = []
    all_eigenvalues = []
    variance_explained_list = []

    for i, (proj, name) in enumerate(zip(projection_matrices, MOTHER_NAMES)):
        evecs, evals, var_exp = extract_top_eigenvectors(proj, k=K_EIGENVECTORS, mother_name=name)
        all_eigenvectors.append(evecs)
        all_eigenvalues.append(evals)
        variance_explained_list.append(var_exp)

    # Create routing matrix
    routing_matrix, routing_labels = create_routing_matrix(all_eigenvectors, normalize=True)

    # Verify orthogonality
    verify_orthogonality(routing_matrix, routing_labels)

    # Create routing function
    routing_fn = create_routing_function(routing_matrix, routing_labels)

    # Test routing function
    test_routing_function(routing_fn, dim=projection_matrices[0].shape[0])

    # Save artifacts
    output_path = save_routing_artifacts(routing_matrix, routing_labels, routing_fn)

    # Visualize
    visualize_routing_matrix(routing_matrix, routing_labels)

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print('='*70)

    print(f"\nExtracted {K_EIGENVECTORS} eigenvectors per mother")
    print(f"Total routing directions: {routing_matrix.shape[1]}")
    print(f"\nVariance explained by top-{K_EIGENVECTORS} eigenvectors:")
    for name, var_exp in zip(MOTHER_NAMES, variance_explained_list):
        print(f"  {name}: {var_exp*100:.2f}%")

    print(f"\nRouting artifacts saved to: {output_path}")
    print("\nTo use in your model:")
    print(f"  1. Load routing matrix from: routing_artifacts/routing_matrix.npy")
    print(f"  2. Project input: scores = input @ routing_matrix")
    print(f"  3. Aggregate by mother using routing_labels")
    print(f"  4. Use scores for expert routing/mixing")

    print("\n" + "=" * 70)
    print("EXTRACTION COMPLETE")
    print("=" * 70)
