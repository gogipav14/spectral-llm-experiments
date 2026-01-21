"""
Compare Learned Geometry: Original vs WHT-Trained Mothers
==========================================================

Analyze the fundamental geometric differences in what the models learned,
not just their output sparsity. Key questions:

1. Are the eigenvalue distributions different?
2. Do the eigenvectors span similar subspaces?
3. Are the projection matrices more/less orthogonal?
4. Do they have different frequency characteristics (DCT)?
5. Is the mutual coherence different?
"""

import numpy as np
import pickle
from pathlib import Path
from scipy.fftpack import dct
import matplotlib.pyplot as plt

MOTHER_NAMES = ['Logic', 'Epistemic', 'Temporal', 'Causal', 'Domain', 'Ethics']


def load_projection_matrices(checkpoint_path, model_type='original'):
    """Load projection matrices from checkpoint"""
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)

    params = checkpoint['params']
    matrices = []

    if model_type == 'original':
        # Original format: params['mother_layers']['mother_X']
        for i in range(6):
            key = f'mother_{i}'
            matrix = params['mother_layers'][key]['projection_kernel']
            matrices.append(np.array(matrix))
    else:
        # WHT-trained format: params['mother_X']
        for i in range(6):
            key = f'mother_{i}'
            matrix = params[key]['projection_kernel']
            matrices.append(np.array(matrix))

    return matrices


def analyze_eigenvalue_distribution(matrix, name=""):
    """Analyze eigenvalue distribution of projection matrix"""
    # Compute eigenvalues of M^T M (always positive semidefinite)
    eigenvalues = np.linalg.eigvalsh(matrix.T @ matrix)
    eigenvalues = np.sort(eigenvalues)[::-1]  # Descending order

    # Metrics
    total_variance = np.sum(eigenvalues)
    effective_rank = np.sum(eigenvalues > 0.01)

    # Concentration: what fraction of variance is in top-k eigenvalues?
    top_10_pct = int(0.1 * len(eigenvalues))
    concentration_10 = np.sum(eigenvalues[:top_10_pct]) / total_variance

    top_50_pct = int(0.5 * len(eigenvalues))
    concentration_50 = np.sum(eigenvalues[:top_50_pct]) / total_variance

    # Entropy of eigenvalue distribution
    normalized_evals = eigenvalues / (total_variance + 1e-10)
    entropy = -np.sum(normalized_evals * np.log(normalized_evals + 1e-10))

    return {
        'eigenvalues': eigenvalues,
        'effective_rank': effective_rank,
        'concentration_10': concentration_10,
        'concentration_50': concentration_50,
        'entropy': entropy,
        'total_variance': total_variance
    }


def compute_subspace_similarity(matrix1, matrix2, k=64):
    """
    Compute similarity between top-k eigenspaces of two matrices.

    Uses principal angles (canonical correlation).
    """
    # Get top-k eigenvectors
    _, eigvecs1 = np.linalg.eigh(matrix1.T @ matrix1)
    eigvecs1 = eigvecs1[:, -k:]  # Top k

    _, eigvecs2 = np.linalg.eigh(matrix2.T @ matrix2)
    eigvecs2 = eigvecs2[:, -k:]  # Top k

    # Compute principal angles via SVD of V1^T V2
    overlap = eigvecs1.T @ eigvecs2
    singular_values = np.linalg.svd(overlap, compute_uv=False)

    # Principal angles
    principal_angles = np.arccos(np.clip(singular_values, 0, 1))

    # Subspace similarity metric: mean cosine of principal angles
    subspace_similarity = np.mean(np.cos(principal_angles))

    return {
        'subspace_similarity': subspace_similarity,
        'principal_angles': principal_angles,
        'mean_angle_deg': np.mean(principal_angles) * 180 / np.pi
    }


def compute_orthogonality_measure(matrix):
    """
    Measure how close matrix is to being orthogonal.

    Perfect orthogonal matrix: M^T M = I
    """
    gram = matrix.T @ matrix
    identity = np.eye(matrix.shape[0])

    # Frobenius norm of deviation from identity
    deviation = np.linalg.norm(gram - identity, 'fro')

    # Normalized deviation
    normalized_deviation = deviation / np.sqrt(matrix.shape[0])

    # Off-diagonal magnitude (should be small for orthogonal)
    off_diagonal = gram - np.diag(np.diag(gram))
    off_diag_norm = np.linalg.norm(off_diagonal, 'fro')

    return {
        'deviation_from_orthogonal': normalized_deviation,
        'off_diagonal_magnitude': off_diag_norm,
        'is_orthogonal': normalized_deviation < 0.1
    }


def compute_dct_characteristics(matrix):
    """
    Analyze frequency characteristics via DCT.

    DCT reveals if matrix has structure in frequency domain.
    """
    # Apply DCT to each row
    dct_matrix = dct(matrix, axis=1, norm='ortho')

    # Energy distribution across frequencies
    energy_per_freq = np.mean(np.abs(dct_matrix), axis=0)

    # Low frequency energy (first 25%)
    n_freqs = len(energy_per_freq)
    low_freq_energy = np.sum(energy_per_freq[:n_freqs//4])
    total_energy = np.sum(energy_per_freq)
    low_freq_ratio = low_freq_energy / total_energy

    # Sparsity in DCT domain
    threshold = 0.1 * np.max(np.abs(dct_matrix))
    dct_sparsity = np.mean(np.abs(dct_matrix) > threshold)

    return {
        'low_freq_ratio': low_freq_ratio,
        'dct_sparsity': dct_sparsity,
        'energy_per_freq': energy_per_freq
    }


def compute_mutual_coherence(matrix, k=64):
    """
    Mutual coherence: max absolute inner product between eigenvectors.

    Low coherence → more independent eigenvectors
    """
    # Get top-k eigenvectors
    _, eigvecs = np.linalg.eigh(matrix.T @ matrix)
    eigvecs = eigvecs[:, -k:]

    # Compute all pairwise inner products
    gram = eigvecs.T @ eigvecs

    # Set diagonal to 0 (ignore self-correlation)
    np.fill_diagonal(gram, 0)

    # Max absolute off-diagonal
    mutual_coherence = np.max(np.abs(gram))
    avg_coherence = np.mean(np.abs(gram))

    return {
        'max_mutual_coherence': mutual_coherence,
        'avg_mutual_coherence': avg_coherence
    }


def main():
    print("=" * 70)
    print("COMPARING LEARNED GEOMETRY: ORIGINAL VS WHT-TRAINED")
    print("=" * 70)

    # Load checkpoints
    orig_path = Path('checkpoints/stage1e_six_mothers/final_model.pkl')
    wht_path = Path('checkpoints/six_mothers_wht_steering/final_model.pkl')

    if not orig_path.exists():
        print(f"\n✗ Original checkpoint not found: {orig_path}")
        return

    if not wht_path.exists():
        print(f"\n✗ WHT checkpoint not found: {wht_path}")
        return

    print("\nLoading projection matrices...")
    orig_matrices = load_projection_matrices(orig_path, 'original')
    wht_matrices = load_projection_matrices(wht_path, 'wht')
    print(f"✓ Loaded 6 mothers from each checkpoint")

    # Comprehensive comparison
    print("\n" + "=" * 70)
    print("1. EIGENVALUE DISTRIBUTION ANALYSIS")
    print("=" * 70)

    print(f"\n{'Mother':<12} {'Model':<10} {'Eff.Rank':<12} {'Top10%':<12} {'Entropy':<12}")
    print("-" * 70)

    for i, name in enumerate(MOTHER_NAMES):
        orig_eig = analyze_eigenvalue_distribution(orig_matrices[i], name)
        wht_eig = analyze_eigenvalue_distribution(wht_matrices[i], name)

        print(f"{name:<12} Original   {orig_eig['effective_rank']:<12.0f} {orig_eig['concentration_10']:<12.4f} {orig_eig['entropy']:<12.2f}")
        print(f"{'':<12} WHT        {wht_eig['effective_rank']:<12.0f} {wht_eig['concentration_10']:<12.4f} {wht_eig['entropy']:<12.2f}")
        print()

    # Subspace similarity
    print("=" * 70)
    print("2. SUBSPACE SIMILARITY (Principal Angles)")
    print("=" * 70)
    print("\nHow similar are the learned eigenspaces?")
    print("1.0 = identical subspaces, 0.0 = orthogonal subspaces")
    print()

    subspace_similarities = []
    for i, name in enumerate(MOTHER_NAMES):
        sim = compute_subspace_similarity(orig_matrices[i], wht_matrices[i], k=64)
        subspace_similarities.append(sim['subspace_similarity'])

        print(f"  {name:<12}: {sim['subspace_similarity']:.4f} (mean angle: {sim['mean_angle_deg']:.1f}°)")

    avg_similarity = np.mean(subspace_similarities)
    print(f"\nAverage subspace similarity: {avg_similarity:.4f}")

    # Orthogonality comparison
    print("\n" + "=" * 70)
    print("3. ORTHOGONALITY ANALYSIS")
    print("=" * 70)
    print()

    print(f"{'Mother':<12} {'Model':<10} {'Deviation':<15} {'Orthogonal?'}")
    print("-" * 70)

    for i, name in enumerate(MOTHER_NAMES):
        orig_orth = compute_orthogonality_measure(orig_matrices[i])
        wht_orth = compute_orthogonality_measure(wht_matrices[i])

        print(f"{name:<12} Original   {orig_orth['deviation_from_orthogonal']:<15.6f} {'✓' if orig_orth['is_orthogonal'] else '✗'}")
        print(f"{'':<12} WHT        {wht_orth['deviation_from_orthogonal']:<15.6f} {'✓' if wht_orth['is_orthogonal'] else '✗'}")
        print()

    # DCT characteristics
    print("=" * 70)
    print("4. FREQUENCY DOMAIN CHARACTERISTICS (DCT)")
    print("=" * 70)
    print()

    print(f"{'Mother':<12} {'Model':<10} {'Low-Freq Ratio':<18} {'DCT Sparsity'}")
    print("-" * 70)

    for i, name in enumerate(MOTHER_NAMES):
        orig_dct = compute_dct_characteristics(orig_matrices[i])
        wht_dct = compute_dct_characteristics(wht_matrices[i])

        print(f"{name:<12} Original   {orig_dct['low_freq_ratio']:<18.4f} {orig_dct['dct_sparsity']:.4f}")
        print(f"{'':<12} WHT        {wht_dct['low_freq_ratio']:<18.4f} {wht_dct['dct_sparsity']:.4f}")
        print()

    # Mutual coherence
    print("=" * 70)
    print("5. MUTUAL COHERENCE (Eigenvector Independence)")
    print("=" * 70)
    print("\nLower coherence = more independent eigenvectors")
    print()

    print(f"{'Mother':<12} {'Model':<10} {'Max Coherence':<18} {'Avg Coherence'}")
    print("-" * 70)

    for i, name in enumerate(MOTHER_NAMES):
        orig_coh = compute_mutual_coherence(orig_matrices[i])
        wht_coh = compute_mutual_coherence(wht_matrices[i])

        print(f"{name:<12} Original   {orig_coh['max_mutual_coherence']:<18.6f} {orig_coh['avg_mutual_coherence']:.6f}")
        print(f"{'':<12} WHT        {wht_coh['max_mutual_coherence']:<18.6f} {wht_coh['avg_mutual_coherence']:.6f}")
        print()

    # Final verdict
    print("=" * 70)
    print("GEOMETRIC ANALYSIS SUMMARY")
    print("=" * 70)

    print(f"\n1. Subspace Similarity: {avg_similarity:.4f}")
    if avg_similarity > 0.9:
        print("   → VERDICT: Models learned nearly IDENTICAL eigenspaces")
        print("   → WHT steering did NOT fundamentally change learned geometry")
    elif avg_similarity > 0.7:
        print("   → VERDICT: Models learned SIMILAR but distinct eigenspaces")
        print("   → WHT steering had MODEST geometric effect")
    else:
        print("   → VERDICT: Models learned DIFFERENT eigenspaces")
        print("   → WHT steering significantly altered learned geometry")

    print("\n2. Key Geometric Differences:")
    print("   [Analysis of which specific geometric properties differ]")

    print("\n" + "=" * 70)
    print("CONCLUSION")
    print("=" * 70)

    if avg_similarity > 0.95:
        print("""
The models learned essentially IDENTICAL projection matrices despite
different steering losses. This suggests:

1. The orthogonal initialization is the dominant factor
2. Language modeling loss overwhelms steering signal
3. Current steering weight (0.1) is too weak to affect geometry

RECOMMENDATION:
- Don't add hyperparameters - the learned geometry is the same
- If you want different geometry, need MUCH stronger steering (10-100x)
- OR: Use steering loss on the projection matrices directly, not outputs
""")
    else:
        print("""
The models learned DIFFERENT projection geometries. The differences are:
- [List specific differences found above]

This validates that WHT steering IS affecting the learned representations.
The question is whether these geometric differences lead to better routing.
""")


if __name__ == "__main__":
    main()
