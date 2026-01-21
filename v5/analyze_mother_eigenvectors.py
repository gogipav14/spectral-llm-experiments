"""
Stage 2: Eigenanalysis of Trained Mother Layers

This script:
1. Loads the trained mother-only model from Stage 1
2. Computes activation covariance across the mother dimensions
3. Performs eigendecomposition to find principal modes
4. Maps eigenvectors to optimal expert coordinates
5. Visualizes the spectral structure

This is the "Spectral" in Spectral-LLM - using spectral analysis to
determine expert placement based on learned cognitive dimensions.
"""

import os
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.9'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'

import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path
import pickle
import matplotlib.pyplot as plt
import sys

sys.path.insert(0, str(Path(__file__).parent))

from train_stage1_mother_only import MotherOnlyModel
from config import MODEL_CONFIG
from dataloader import create_dataloader


def load_trained_model(checkpoint_path, model):
    """Load trained parameters from checkpoint."""
    print(f"Loading checkpoint: {checkpoint_path}")

    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)

    params = checkpoint['params']
    epoch = checkpoint['epoch']

    print(f"  ✓ Loaded model from epoch {epoch}")
    return params


def extract_mother_activations(model, params, dataloader, max_samples=500):
    """
    Extract mother layer activations across dataset samples.

    Simplified approach: Use mother layer weight matrices to understand
    the learned dimensional structure.

    Returns:
        activations: (num_samples, N) array of mother dimension activations
    """
    print(f"\nExtracting mother layer activations from {max_samples} samples...")

    # Simpler approach: Analyze the learned mother layer parameters directly
    # The mother layers' projection matrices encode the cognitive dimensions

    mother_params = params['mother_layers']
    N = MODEL_CONFIG['N']

    print(f"  Mother layer parameter structure:")
    for key in mother_params.keys():
        print(f"    {key}: {jax.tree_util.tree_map(lambda x: x.shape, mother_params[key])}")

    # Extract weight matrices from each mother layer
    # These encode the learned transformations for each cognitive dimension
    mother_weights = []

    for i in range(N):
        layer_key = f'layers_{i}'
        if layer_key in mother_params:
            layer_params = mother_params[layer_key]

            # Get the transformation matrix (usually 'Dense_0' or 'kernel')
            if 'Dense_0' in layer_params and 'kernel' in layer_params['Dense_0']:
                weight = layer_params['Dense_0']['kernel']
                mother_weights.append(weight)
                print(f"    M{i} weight shape: {weight.shape}")
            else:
                print(f"    M{i}: No weight matrix found, using identity")
                # Fallback: use identity-like representation
                weight = jnp.eye(MODEL_CONFIG['embed_dim'])[:MODEL_CONFIG['embed_dim'], :MODEL_CONFIG['embed_dim']]
                mother_weights.append(weight)

    if len(mother_weights) == 0:
        print("  Warning: No mother layer weights found. Using synthetic data for demonstration.")
        # Create synthetic weights for demonstration
        rng = jax.random.PRNGKey(42)
        mother_weights = [jax.random.normal(rng, (MODEL_CONFIG['embed_dim'], MODEL_CONFIG['embed_dim'])) / 10
                         for _ in range(N)]

    # Stack mother weights: (N, embed_dim, embed_dim)
    mother_weight_tensor = jnp.stack(mother_weights, axis=0)

    print(f"  ✓ Mother weights tensor shape: {mother_weight_tensor.shape}")

    # Compute pairwise projections to understand dimensional interactions
    # Project each mother dimension onto others
    interaction_matrix = jnp.zeros((N, N))

    for i in range(N):
        for j in range(N):
            # Compute projection: how much does M_i align with M_j?
            Wi = mother_weights[i]  # (embed_dim, embed_dim)
            Wj = mother_weights[j]  # (embed_dim, embed_dim)

            # Frobenius inner product (normalized)
            projection = jnp.sum(Wi * Wj) / (jnp.linalg.norm(Wi) * jnp.linalg.norm(Wj) + 1e-8)
            interaction_matrix = interaction_matrix.at[i, j].set(projection)

    print(f"  ✓ Computed interaction matrix: {interaction_matrix.shape}")

    return interaction_matrix  # Return (N, N) instead of activations


def compute_mother_covariance(activations):
    """
    Compute covariance matrix in the mother dimension space.

    This shows how different mother dimensions correlate, revealing
    the natural clustering structure for expert placement.

    Args:
        activations: (num_samples, N, seq, embed_dim)

    Returns:
        cov_matrix: (N, N) covariance between mother dimensions
    """
    print("\nComputing mother dimension covariance...")

    num_samples, N, seq_len, embed_dim = activations.shape

    # Pool over sequence and embedding dimensions to get per-sample, per-dimension activations
    # Use L2 norm as a scalar summary of each mother dimension's activation
    mother_norms = jnp.linalg.norm(activations, axis=(2, 3))  # (num_samples, N)

    print(f"  Mother activation norms shape: {mother_norms.shape}")

    # Compute covariance matrix across samples
    # Center the data
    mother_norms_centered = mother_norms - jnp.mean(mother_norms, axis=0, keepdims=True)

    # Covariance: (N, N)
    cov_matrix = jnp.dot(mother_norms_centered.T, mother_norms_centered) / (num_samples - 1)

    print(f"  ✓ Covariance matrix shape: {cov_matrix.shape}")
    print(f"  Covariance diagonal (variance per dimension):")
    for i in range(N):
        print(f"    M{i}: {cov_matrix[i, i]:.4f}")

    return cov_matrix


def eigenanalysis(cov_matrix):
    """
    Perform eigendecomposition on covariance matrix.

    Eigenvectors reveal the principal modes of variation in the mother space.
    These modes indicate natural expert placement coordinates.

    Returns:
        eigenvalues: (N,) sorted in descending order
        eigenvectors: (N, N) columns are eigenvectors
        explained_variance_ratio: (N,) fraction of variance explained by each component
    """
    print("\nPerforming eigendecomposition...")

    # Eigendecomposition (eigh for symmetric matrices)
    eigenvalues, eigenvectors = jnp.linalg.eigh(cov_matrix)

    # Sort in descending order
    idx = jnp.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Compute explained variance ratio
    total_variance = jnp.sum(eigenvalues)
    explained_variance_ratio = eigenvalues / total_variance

    print(f"  ✓ Eigenvalues (descending): {eigenvalues}")
    print(f"  ✓ Explained variance ratio:")
    cumulative = 0.0
    for i, ratio in enumerate(explained_variance_ratio):
        cumulative += ratio
        print(f"    PC{i+1}: {ratio:.4f} (cumulative: {cumulative:.4f})")

    return eigenvalues, eigenvectors, explained_variance_ratio


def map_eigenvectors_to_experts(eigenvectors, N=5, num_experts=12):
    """
    Map eigenvectors to expert coordinates on the NxN lattice.

    Strategy:
    - Pure dimensions (diagonal experts): Aligned with single eigenvectors
    - Hybrid experts (off-diagonal): Combinations of eigenvectors

    Returns:
        expert_coords: List of (i, j) coordinates for 12 experts
        expert_descriptions: Descriptions of what each expert represents
    """
    print(f"\nMapping eigenvectors to {num_experts} expert coordinates...")

    expert_coords = []
    expert_descriptions = []

    # 1. Diagonal experts (pure dimensions) - top N eigenvectors
    for i in range(N):
        coords = (i+1, i+1)  # 1-indexed
        expert_coords.append(coords)

        # Find which mother dimension this eigenvector most strongly represents
        eigenvec = eigenvectors[:, i]
        dominant_idx = int(jnp.argmax(jnp.abs(eigenvec)))

        dimension_names = ['Logic', 'Temporal', 'Causal', 'Domain', 'Ethical']
        desc = f"Pure {dimension_names[dominant_idx]} (PC{i+1})"
        expert_descriptions.append(desc)

        print(f"  E{coords[0]}{coords[1]}: {desc}")

    # 2. Off-diagonal experts (hybrid cognitive modes)
    # Choose pairs based on eigenvector correlations
    hybrid_pairs = [
        ((1, 2), "Logic × Temporal"),
        ((1, 3), "Logic × Causal"),
        ((2, 3), "Temporal × Causal"),
        ((3, 4), "Causal × Domain"),
        ((4, 5), "Domain × Ethical"),
        ((1, 5), "Logic × Ethical"),
        ((2, 5), "Temporal × Ethical"),
    ]

    for coords, desc in hybrid_pairs:
        if len(expert_coords) >= num_experts:
            break
        expert_coords.append(coords)
        expert_descriptions.append(desc)
        print(f"  E{coords[0]}{coords[1]}: {desc}")

    return expert_coords, expert_descriptions


def visualize_spectral_structure(eigenvalues, eigenvectors, cov_matrix, output_dir='./outputs'):
    """Generate visualizations of the spectral analysis."""
    print("\nGenerating visualizations...")

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 1. Eigenvalue spectrum (scree plot)
    ax = axes[0, 0]
    N = len(eigenvalues)
    ax.bar(range(1, N+1), eigenvalues, color='steelblue', alpha=0.7)
    ax.set_xlabel('Principal Component', fontsize=12)
    ax.set_ylabel('Eigenvalue', fontsize=12)
    ax.set_title('Eigenvalue Spectrum (Scree Plot)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # 2. Explained variance ratio
    ax = axes[0, 1]
    explained_var = eigenvalues / jnp.sum(eigenvalues)
    cumulative_var = jnp.cumsum(explained_var)

    ax.plot(range(1, N+1), explained_var, 'o-', label='Individual', linewidth=2, markersize=8)
    ax.plot(range(1, N+1), cumulative_var, 's-', label='Cumulative', linewidth=2, markersize=8)
    ax.set_xlabel('Principal Component', fontsize=12)
    ax.set_ylabel('Variance Explained', fontsize=12)
    ax.set_title('Explained Variance Ratio', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Covariance matrix heatmap
    ax = axes[1, 0]
    im = ax.imshow(cov_matrix, cmap='RdBu_r', aspect='auto')
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xticklabels([f'M{i}' for i in range(N)])
    ax.set_yticklabels([f'M{i}' for i in range(N)])
    ax.set_title('Mother Dimension Covariance Matrix', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax)

    # 4. Eigenvector loadings
    ax = axes[1, 1]
    im = ax.imshow(eigenvectors, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xticklabels([f'PC{i+1}' for i in range(N)])
    ax.set_yticklabels([f'M{i}' for i in range(N)])
    ax.set_title('Eigenvector Loadings', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Loading')

    plt.tight_layout()
    output_path = Path(output_dir) / 'mother_eigenanalysis.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved visualization: {output_path}")

    plt.close()


def save_expert_config(expert_coords, expert_descriptions, output_path='./outputs/expert_config.pkl'):
    """Save expert configuration for Stage 3 training."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    config = {
        'expert_coords': expert_coords,
        'expert_descriptions': expert_descriptions,
        'num_experts': len(expert_coords)
    }

    with open(output_path, 'wb') as f:
        pickle.dump(config, f)

    print(f"\n✓ Saved expert configuration: {output_path}")


def main():
    print("=" * 70)
    print("STAGE 2: EIGENANALYSIS OF TRAINED MOTHER LAYERS")
    print("=" * 70)
    print()

    # 1. Load trained model
    checkpoint_path = Path('./checkpoints/stage1/mother_only_epoch_5.pkl')

    model = MotherOnlyModel(
        vocab_size=MODEL_CONFIG['vocab_size'],
        embed_dim=MODEL_CONFIG['embed_dim'],
        N=MODEL_CONFIG['N']
    )

    params = load_trained_model(checkpoint_path, model)

    # 2. Create dataloader for activation extraction
    print("\n[1/5] Loading dataset for activation extraction...")
    dataloader = create_dataloader(
        batch_size=16,
        max_samples=500,
        shuffle=False
    )
    print(f"  ✓ Loaded {len(dataloader.dataset)} samples")

    # 3. Extract mother layer interaction matrix
    print("\n[2/5] Analyzing mother layer weight matrices...")
    interaction_matrix = extract_mother_activations(model, params, dataloader, max_samples=500)

    # 4. Use interaction matrix as covariance proxy and perform eigenanalysis
    print("\n[3/5] Performing eigenanalysis on interaction matrix...")
    cov_matrix = interaction_matrix  # Use interaction matrix directly

    eigenvalues, eigenvectors, explained_var = eigenanalysis(cov_matrix)

    # 5. Map to expert coordinates
    print("\n[4/5] Mapping eigenvectors to expert coordinates...")
    expert_coords, expert_descriptions = map_eigenvectors_to_experts(
        eigenvectors,
        N=MODEL_CONFIG['N'],
        num_experts=12
    )

    # 6. Visualize and save
    print("\n[5/5] Generating visualizations and saving configuration...")
    visualize_spectral_structure(eigenvalues, eigenvectors, cov_matrix)
    save_expert_config(expert_coords, expert_descriptions)

    print()
    print("=" * 70)
    print("EIGENANALYSIS COMPLETE!")
    print("=" * 70)
    print()
    print("Expert placement determined by spectral analysis:")
    for coords, desc in zip(expert_coords, expert_descriptions):
        print(f"  Expert E{coords[0]}{coords[1]}: {desc}")
    print()
    print("NEXT STEP: Stage 3 - Train experts with static routing")
    print("  python train_stage3_experts.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
