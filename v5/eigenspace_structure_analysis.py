"""
Eigenspace Structure Analysis using Banach Space (ℓ¹) Metrics
==============================================================

Analyzes the geometric health of WHT-trained mother layers using:
1. Volumetric Intelligence: V = det(Cov(M₁, ..., M₆))
2. M₁ Orthogonality: M₂-M₆ ⊥ M₁
3. Gini Coefficient: ℓ¹ sparsity per eigenspace
4. Eigenvalue spectrum analysis

Compares WHT-trained vs. Original (collapsed) checkpoints.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pickle
from pathlib import Path
from banach_space_metrics import (
    compute_volumetric_intelligence,
    verify_m1_orthogonality,
    compute_gini_coefficient,
    analyze_eigenvalue_spectrum_l1,
    compute_mutual_coherence_l1
)

MOTHER_NAMES = ['Logic', 'Epistemic', 'Temporal', 'Causal', 'Domain', 'Ethics']


def load_checkpoint(checkpoint_path):
    """Load checkpoint and return params"""
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)
    return checkpoint['params']


def extract_projection_matrices(params, model_type='wht'):
    """
    Extract projection matrices from checkpoint.

    Args:
        params: Model parameters
        model_type: 'wht' or 'original'

    Returns:
        List of 6 projection matrices, one per mother
    """
    matrices = []

    if model_type == 'original':
        # Original format: params['mother_layers']['mother_X']
        for i in range(6):
            key = f'mother_{i}'
            matrix = params['mother_layers'][key]['projection_kernel']
            matrices.append(np.array(matrix))
    else:
        # WHT format: params['mother_X']
        for i in range(6):
            key = f'mother_{i}'
            matrix = params[key]['projection_kernel']
            matrices.append(np.array(matrix))

    return matrices


def generate_sample_inputs(num_samples=1000, dim=768, seed=42):
    """Generate sample inputs to test mother projections"""
    rng = jax.random.PRNGKey(seed)
    return jax.random.normal(rng, (num_samples, dim))


def compute_mother_outputs(projection_matrices, inputs):
    """
    Compute mother layer outputs from projection matrices.

    Args:
        projection_matrices: List of (dim, dim) matrices
        inputs: (batch, dim) input embeddings

    Returns:
        List of (batch, dim) mother outputs
    """
    mother_outputs = []
    for matrix in projection_matrices:
        # Project inputs
        output = inputs @ matrix.T  # (batch, dim)
        mother_outputs.append(output)

    return mother_outputs


def analyze_single_checkpoint(checkpoint_path, model_type='wht', name="Model"):
    """
    Comprehensive Banach space analysis of a single checkpoint.

    Returns dict with all metrics.
    """
    print("\n" + "=" * 70)
    print(f"ANALYZING: {name}")
    print(f"Checkpoint: {checkpoint_path}")
    print("=" * 70)

    # Load checkpoint
    params = load_checkpoint(checkpoint_path)
    projection_matrices = extract_projection_matrices(params, model_type)

    print(f"\n✓ Loaded 6 mother projection matrices")
    for i, matrix in enumerate(projection_matrices):
        print(f"  M{i} ({MOTHER_NAMES[i]}): shape {matrix.shape}")

    # Generate sample inputs
    inputs = generate_sample_inputs(num_samples=1000, dim=768)
    print(f"\n✓ Generated {inputs.shape[0]} sample inputs")

    # Compute mother outputs
    mother_outputs = compute_mother_outputs(projection_matrices, inputs)
    print(f"✓ Computed mother outputs")

    results = {}

    # ========================================================================
    # 1. Volumetric Intelligence
    # ========================================================================
    print("\n" + "-" * 70)
    print("1. VOLUMETRIC INTELLIGENCE (3D Intelligence Baseline)")
    print("-" * 70)

    V, cov_matrix = compute_volumetric_intelligence(mother_outputs)
    results['volumetric_intelligence'] = V
    results['covariance_matrix'] = cov_matrix

    print(f"\nV = det(Cov(M₁, ..., M₆)) = {V:.6e}")

    if V > 1e-6:
        print(f"✓ HEALTHY: Eigenspace volume is substantial (V > 1e-6)")
        print(f"  → No catastrophic collapse")
        print(f"  → Mothers span independent subspaces")
    elif V > 1e-10:
        print(f"⚠ MARGINAL: Eigenspace volume is small (1e-10 < V < 1e-6)")
        print(f"  → Possible partial collapse")
    else:
        print(f"✗ COLLAPSED: Eigenspace volume near zero (V < 1e-10)")
        print(f"  → Catastrophic eigenspace collapse detected!")
        print(f"  → Mothers are nearly redundant")

    print(f"\nCovariance matrix diagonal (self-variance):")
    for i, name in enumerate(MOTHER_NAMES):
        print(f"  {name}: {cov_matrix[i, i]:.4e}")

    # ========================================================================
    # 2. M₁ Orthogonality Verification
    # ========================================================================
    print("\n" + "-" * 70)
    print("2. M₁ (LOGIC) ORTHOGONALITY VERIFICATION")
    print("-" * 70)
    print("Constraint: M₂-M₆ ⊥ M₁ (Gram-Schmidt)")

    orth_scores, is_orthogonal = verify_m1_orthogonality(mother_outputs)
    results['m1_orthogonality'] = orth_scores
    results['is_m1_orthogonal'] = is_orthogonal

    print(f"\nOrthogonality scores (should be < 0.1):")
    for name, score in orth_scores.items():
        if score < 0.1:
            status = "✓"
            verdict = "ORTHOGONAL"
        elif score < 0.3:
            status = "⚠"
            verdict = "MARGINAL"
        else:
            status = "✗"
            verdict = "NOT ORTHOGONAL"

        print(f"  {status} M₁ ⊥ {name:<12}: {score:.6f}  ({verdict})")

    if is_orthogonal:
        print(f"\n✓ PASS: All mothers orthogonal to M₁ (Logic)")
        print(f"  → M₁ confirmed as Prime Manifold")
    else:
        print(f"\n✗ FAIL: Some mothers not orthogonal to M₁")
        print(f"  → Violation of Gram-Schmidt constraint")

    # ========================================================================
    # 3. Eigenvalue Spectrum Analysis (ℓ¹)
    # ========================================================================
    print("\n" + "-" * 70)
    print("3. EIGENVALUE SPECTRUM ANALYSIS (Banach ℓ¹)")
    print("-" * 70)

    eigenvalue_analyses = []
    for i, (matrix, name) in enumerate(zip(projection_matrices, MOTHER_NAMES)):
        analysis = analyze_eigenvalue_spectrum_l1(matrix)
        eigenvalue_analyses.append(analysis)

        print(f"\n{name} (M{i}):")
        print(f"  Effective Rank: {analysis['effective_rank']}/768")
        print(f"  Top 10% Energy Concentration: {analysis['l1_concentration']:.4f}")
        print(f"  Total Variance: {analysis['total_variance']:.4e}")

        # Check for collapse
        if analysis['effective_rank'] < 10:
            print(f"  ✗ WARNING: Eigenspace nearly collapsed (rank < 10)")
        elif analysis['effective_rank'] > 700:
            print(f"  ✓ HEALTHY: Full-rank eigenspace preserved")
        else:
            print(f"  ⚠ PARTIAL: Moderate eigenspace dimensionality")

    results['eigenvalue_analyses'] = eigenvalue_analyses

    # ========================================================================
    # 4. Gini Coefficient (ℓ¹ Sparsity) per Mother
    # ========================================================================
    print("\n" + "-" * 70)
    print("4. GINI COEFFICIENT (ℓ¹ SPARSITY) PER MOTHER")
    print("-" * 70)

    gini_scores = []
    for i, (output, name) in enumerate(zip(mother_outputs, MOTHER_NAMES)):
        gini = compute_gini_coefficient(output)
        gini_scores.append(gini)

        print(f"\n{name} (M{i}): Gini = {gini:.4f}")

        if gini > 0.4:
            print(f"  ✓ SPARSE: High sparsity (truth-aligned)")
        elif gini > 0.2:
            print(f"  ⚠ MODERATE: Medium sparsity")
        else:
            print(f"  ✗ DENSE: Low sparsity (noise-like)")

    results['gini_scores'] = gini_scores

    # ========================================================================
    # 5. Mutual Coherence (Eigenvector Independence)
    # ========================================================================
    print("\n" + "-" * 70)
    print("5. MUTUAL COHERENCE (Eigenvector Independence)")
    print("-" * 70)

    coherence_analyses = []
    for i, (analysis, name) in enumerate(zip(eigenvalue_analyses, MOTHER_NAMES)):
        coherence = compute_mutual_coherence_l1(analysis['eigenvectors'], k=64)
        coherence_analyses.append(coherence)

        print(f"\n{name} (M{i}):")
        print(f"  Max Coherence: {coherence['max_coherence']:.6f}")
        print(f"  Avg Coherence: {coherence['avg_coherence']:.6f}")

        if coherence['max_coherence'] < 0.3:
            print(f"  ✓ LOW: Eigenvectors are independent")
        elif coherence['max_coherence'] < 0.7:
            print(f"  ⚠ MODERATE: Some redundancy")
        else:
            print(f"  ✗ HIGH: Significant eigenvector redundancy")

    results['coherence_analyses'] = coherence_analyses

    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(f"\nVolumetric Intelligence: V = {V:.6e}")
    print(f"M₁ Orthogonality: {'PASS' if is_orthogonal else 'FAIL'}")
    print(f"Average Gini Coefficient: {np.mean(gini_scores):.4f}")
    print(f"Average Effective Rank: {np.mean([a['effective_rank'] for a in eigenvalue_analyses]):.1f}/768")

    return results


def compare_checkpoints():
    """Compare WHT-trained vs. Original checkpoints"""
    print("\n" * 2)
    print("=" * 70)
    print("COMPARATIVE EIGENSPACE ANALYSIS")
    print("WHT-Trained vs. Original (Collapsed) Checkpoints")
    print("=" * 70)

    # Paths (relative to project root)
    wht_path = Path('v5/checkpoints/six_mothers_wht_steering/final_model.pkl')
    orig_path = Path('v5/checkpoints/stage1e_six_mothers/final_model.pkl')

    results = {}

    # Analyze WHT-trained
    if wht_path.exists():
        results['wht'] = analyze_single_checkpoint(
            wht_path,
            model_type='wht',
            name="WHT-Trained (Expected: Healthy)"
        )
    else:
        print(f"\n✗ WHT checkpoint not found: {wht_path}")
        return

    # Analyze original
    if orig_path.exists():
        results['original'] = analyze_single_checkpoint(
            orig_path,
            model_type='original',
            name="Original (Expected: Collapsed)"
        )
    else:
        print(f"\n⚠ Original checkpoint not found: {orig_path}")
        print(f"  Skipping comparison (WHT-only analysis)")

    # Comparison
    if 'original' in results:
        print("\n" * 2)
        print("=" * 70)
        print("COMPARATIVE RESULTS")
        print("=" * 70)

        print(f"\n{'Metric':<40} {'WHT':<20} {'Original':<20} {'Verdict'}")
        print("-" * 90)

        # Volumetric Intelligence
        V_wht = results['wht']['volumetric_intelligence']
        V_orig = results['original']['volumetric_intelligence']
        verdict_V = "WHT Wins ✓" if V_wht > V_orig * 10 else "Similar"
        print(f"{'Volumetric Intelligence':<40} {V_wht:<20.6e} {V_orig:<20.6e} {verdict_V}")

        # M₁ Orthogonality
        orth_wht = "PASS" if results['wht']['is_m1_orthogonal'] else "FAIL"
        orth_orig = "PASS" if results['original']['is_m1_orthogonal'] else "FAIL"
        verdict_orth = "WHT Wins ✓" if results['wht']['is_m1_orthogonal'] else "Both OK"
        print(f"{'M₁ Orthogonality':<40} {orth_wht:<20} {orth_orig:<20} {verdict_orth}")

        # Average Gini
        gini_wht = np.mean(results['wht']['gini_scores'])
        gini_orig = np.mean(results['original']['gini_scores'])
        verdict_gini = "WHT Wins ✓" if gini_wht > gini_orig + 0.1 else "Similar"
        print(f"{'Average Gini (Sparsity)':<40} {gini_wht:<20.4f} {gini_orig:<20.4f} {verdict_gini}")

        # Average Effective Rank
        rank_wht = np.mean([a['effective_rank'] for a in results['wht']['eigenvalue_analyses']])
        rank_orig = np.mean([a['effective_rank'] for a in results['original']['eigenvalue_analyses']])
        verdict_rank = "WHT Wins ✓" if rank_wht > rank_orig + 100 else "Similar"
        print(f"{'Average Effective Rank':<40} {rank_wht:<20.1f} {rank_orig:<20.1f} {verdict_rank}")

        print("\n" + "=" * 70)
        print("INTERPRETATION")
        print("=" * 70)

        if V_wht > 1e-6 and V_orig < 1e-6:
            print("\n✓ CONFIRMED: WHT steering prevented catastrophic eigenspace collapse")
            print("  WHT acts as the 'strut holding cognitive space open'")
        elif V_wht > V_orig * 10:
            print("\n✓ CONFIRMED: WHT significantly improves eigenspace volume")
        else:
            print("\n⚠ UNEXPECTED: Both models have similar volumetric intelligence")

        if rank_wht > 700 and rank_orig < 100:
            print("\n✓ CONFIRMED: WHT preserved full-rank eigenspaces")
            print(f"  Original model collapsed to low-rank ({rank_orig:.0f}/768)")
        else:
            print(f"\n⚠ Effective ranks: WHT={rank_wht:.0f}, Original={rank_orig:.0f}")

    return results


if __name__ == "__main__":
    compare_checkpoints()

    print("\n" * 2)
    print("=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print("\nNext steps:")
    print("1. If V > 1e-6 and rank > 700: ✓ Proceed to extract eigenvectors")
    print("2. If V < 1e-6 or rank < 100: ✗ Eigenspace collapse - investigate")
    print("3. Review M₁ orthogonality scores for Gram-Schmidt constraint")
    print("=" * 70)
