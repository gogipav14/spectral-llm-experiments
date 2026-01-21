"""
Data-Driven WHT Analysis for Expert Placement
==============================================

Examines trained mother layers in both standard and WHT space to:
1. Identify sparse vs dense hotspots
2. Determine optimal number and placement of experts
3. Compare Options 1, 2, 3 based on actual data

This provides empirical evidence for architectural decisions.
"""

import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path
import json
from fast_hadamard_jax import fwht
from steering_loss import analyze_spectrum


def load_mother_eigenvectors():
    """Load pre-extracted eigenvectors from trained mothers"""
    routing_matrix_path = Path('routing_artifacts/routing_matrix.npy')
    routing_labels_path = Path('routing_artifacts/routing_labels.npy')

    if not routing_matrix_path.exists():
        raise FileNotFoundError(
            "Routing artifacts not found. Run: python extract_routing_eigenvectors.py"
        )

    routing_matrix = np.load(routing_matrix_path)  # (768, 384)
    routing_labels = np.load(routing_labels_path)  # (384,)

    # Separate by mother
    mother_eigenvectors = []
    for mother_id in range(6):
        mask = routing_labels == mother_id
        mother_vecs = routing_matrix[:, mask]  # (768, n_vecs_for_mother)
        mother_eigenvectors.append(mother_vecs)

    return mother_eigenvectors, routing_matrix, routing_labels


def analyze_eigenvector_in_wht_space(eigenvector):
    """
    Analyze a single eigenvector in WHT space.

    Returns sparsity metrics.
    """
    # Pad to 1024 (next power of 2 from 768)
    vec_padded = jnp.pad(eigenvector[None, :], ((0, 0), (0, 256)), mode='constant')

    # Transform to WHT
    vec_wht = fwht(vec_padded)[0]  # Remove batch dim

    # Compute sparsity metrics
    abs_coeffs = jnp.abs(vec_wht)

    # Metric 1: L0 "norm" (number of significant coefficients)
    threshold = 0.01 * jnp.max(abs_coeffs)
    n_significant = jnp.sum(abs_coeffs > threshold)
    sparsity_l0 = 1.0 - (n_significant / len(vec_wht))  # Higher = more sparse

    # Metric 2: Gini coefficient (concentration)
    sorted_coeffs = jnp.sort(abs_coeffs)
    n = len(sorted_coeffs)
    indices = jnp.arange(1, n + 1)
    gini = (2 * jnp.sum(sorted_coeffs * indices)) / (n * jnp.sum(sorted_coeffs) + 1e-8) - (n + 1) / n
    sparsity_gini = 1.0 - gini  # Higher = more sparse

    # Metric 3: Energy concentration (top 10% of coefficients)
    top_10_pct = int(0.1 * n)
    top_energy = jnp.sum(sorted_coeffs[-top_10_pct:]**2)
    total_energy = jnp.sum(sorted_coeffs**2)
    energy_ratio = top_energy / (total_energy + 1e-8)  # Higher = more sparse

    return {
        'sparsity_l0': float(sparsity_l0),
        'sparsity_gini': float(sparsity_gini),
        'energy_concentration': float(energy_ratio),
        'n_significant': int(n_significant),
        'wht_coeffs': vec_wht[:768]  # Unpad
    }


def analyze_all_mothers_wht():
    """Comprehensive WHT analysis of all mother eigenvectors"""
    print("="*70)
    print("COMPREHENSIVE WHT ANALYSIS OF MOTHER EIGENVECTORS")
    print("="*70)

    mother_eigenvectors, routing_matrix, routing_labels = load_mother_eigenvectors()

    mother_names = ['M₁:Logic', 'M₂:Epistemic', 'M₃:Temporal', 'M₄:Causal', 'M₅:Domain', 'M₆:Ethics']

    # Analysis storage
    mother_analyses = []

    print("\n1. Analyzing each mother in WHT space...")
    print("-" * 70)

    for mother_id, (name, eigenvectors) in enumerate(zip(mother_names, mother_eigenvectors)):
        print(f"\n{name}:")
        print(f"  Eigenvectors: {eigenvectors.shape[1]}")

        # Analyze each eigenvector
        vec_analyses = []
        for i in range(eigenvectors.shape[1]):
            analysis = analyze_eigenvector_in_wht_space(eigenvectors[:, i])
            vec_analyses.append(analysis)

        # Aggregate statistics
        avg_sparsity_l0 = np.mean([a['sparsity_l0'] for a in vec_analyses])
        avg_sparsity_gini = np.mean([a['sparsity_gini'] for a in vec_analyses])
        avg_energy = np.mean([a['energy_concentration'] for a in vec_analyses])
        avg_significant = np.mean([a['n_significant'] for a in vec_analyses])

        # Classify sparsity profile
        if avg_energy > 0.8:
            profile = "VERY SPARSE ✓✓ (truth-aligned)"
        elif avg_energy > 0.6:
            profile = "SPARSE ✓ (mostly truth)"
        elif avg_energy > 0.4:
            profile = "MIXED (boundary)"
        else:
            profile = "DENSE ✗ (contradiction-prone)"

        print(f"  Avg sparsity (L0): {avg_sparsity_l0:.3f}")
        print(f"  Avg sparsity (Gini): {avg_sparsity_gini:.3f}")
        print(f"  Avg energy concentration: {avg_energy:.3f}")
        print(f"  Avg significant coeffs: {avg_significant:.1f} / 1024")
        print(f"  Profile: {profile}")

        mother_analyses.append({
            'mother_id': mother_id,
            'name': name,
            'n_eigenvectors': eigenvectors.shape[1],
            'avg_sparsity_l0': avg_sparsity_l0,
            'avg_sparsity_gini': avg_sparsity_gini,
            'avg_energy_concentration': avg_energy,
            'avg_significant_coeffs': avg_significant,
            'profile': profile,
            'vec_analyses': vec_analyses
        })

    # Inter-mother correlation in WHT space
    print("\n" + "="*70)
    print("2. Inter-mother correlations in WHT space")
    print("-" * 70)

    # Compute average WHT representation per mother
    mother_wht_centroids = []
    for mother_id, eigenvectors in enumerate(mother_eigenvectors):
        # Average eigenvector for this mother
        centroid = np.mean(eigenvectors, axis=1)
        centroid_padded = jnp.pad(centroid[None, :], ((0, 0), (0, 256)))
        centroid_wht = fwht(centroid_padded)[0, :768]
        mother_wht_centroids.append(centroid_wht)

    # Correlation matrix in WHT space
    print("\nWHT-space correlation matrix:")
    print("       ", "  ".join([f"{n[:4]}" for n in mother_names]))

    for i, name_i in enumerate(mother_names):
        row = [f"{name_i[:4]:6s}"]
        for j, name_j in enumerate(mother_names):
            corr = np.corrcoef(mother_wht_centroids[i], mother_wht_centroids[j])[0, 1]
            row.append(f"{corr:5.2f}")
        print("  ".join(row))

    # Identify clusters
    print("\n" + "="*70)
    print("3. Sparsity-based clustering")
    print("-" * 70)

    # Sort mothers by sparsity
    sorted_mothers = sorted(mother_analyses, key=lambda x: x['avg_energy_concentration'], reverse=True)

    print("\nMothers ranked by sparsity (high = truth-aligned):")
    for rank, m in enumerate(sorted_mothers, 1):
        print(f"{rank}. {m['name']:15s}: energy={m['avg_energy_concentration']:.3f} ({m['profile']})")

    # Determine expert placement strategy
    print("\n" + "="*70)
    print("4. EXPERT PLACEMENT RECOMMENDATIONS")
    print("="*70)

    # Count by profile
    very_sparse = sum(1 for m in mother_analyses if 'VERY SPARSE' in m['profile'])
    sparse = sum(1 for m in mother_analyses if m['profile'].startswith('SPARSE ✓'))
    mixed = sum(1 for m in mother_analyses if 'MIXED' in m['profile'])
    dense = sum(1 for m in mother_analyses if 'DENSE' in m['profile'])

    print(f"\nSparsity distribution:")
    print(f"  Very sparse (truth-aligned): {very_sparse} mothers")
    print(f"  Sparse: {sparse} mothers")
    print(f"  Mixed (boundary): {mixed} mothers")
    print(f"  Dense (contradiction-prone): {dense} mothers")

    # Recommendation logic
    print("\n" + "-"*70)
    print("OPTION 1: WHT-Guided Expert Discovery")
    print("-"*70)

    if very_sparse + sparse >= 4:
        print("✓ RECOMMENDED: Data shows clear sparsity structure")
        print(f"  - Place {very_sparse + sparse} 'truth experts' on sparse mothers")
        if mixed > 0:
            print(f"  - Place {mixed} 'boundary experts' on mixed mothers")
        if dense > 0:
            print(f"  - Place {dense} 'correction experts' on dense mothers")
        print(f"  - Total: {6 + mixed + dense} experts (adaptive)")
    else:
        print("⚠ CAUTION: No clear sparsity structure")
        print("  - May need more training data or different mother initialization")

    print("\n" + "-"*70)
    print("OPTION 2: Dual-Space Routing (Standard + WHT)")
    print("-"*70)

    # Check if WHT adds information beyond standard eigenvectors
    max_corr_diff = 0
    for i in range(6):
        for j in range(i+1, 6):
            std_corr = np.corrcoef(
                mother_eigenvectors[i][:, 0],
                mother_eigenvectors[j][:, 0]
            )[0, 1]
            wht_corr = np.corrcoef(
                mother_wht_centroids[i],
                mother_wht_centroids[j]
            )[0, 1]
            max_corr_diff = max(max_corr_diff, abs(std_corr - wht_corr))

    if max_corr_diff > 0.2:
        print("✓ RECOMMENDED: WHT reveals different structure")
        print(f"  - Max correlation difference: {max_corr_diff:.3f}")
        print("  - WHT routing adds complementary information")
        print("  - Keep 6 experts, route with both spaces")
    else:
        print("⚠ NEUTRAL: WHT similar to standard space")
        print(f"  - Max correlation difference: {max_corr_diff:.3f}")
        print("  - Dual routing may be redundant")

    print("\n" + "-"*70)
    print("OPTION 3: WHT-Native Expert Architecture")
    print("-"*70)

    # Check if operating in WHT space is beneficial
    avg_overall_sparsity = np.mean([m['avg_energy_concentration'] for m in mother_analyses])

    if avg_overall_sparsity > 0.6:
        print("✓ RECOMMENDED: High overall sparsity")
        print(f"  - Average energy concentration: {avg_overall_sparsity:.3f}")
        print("  - Experts can operate directly in sparse WHT space")
        print("  - Natural for NPU deployment")
    else:
        print("⚠ CAUTION: Low overall sparsity")
        print(f"  - Average energy concentration: {avg_overall_sparsity:.3f}")
        print("  - WHT-native may not provide clear advantage")

    # Final verdict
    print("\n" + "="*70)
    print("FINAL RECOMMENDATION")
    print("="*70)

    scores = {
        'option1': 0,
        'option2': 0,
        'option3': 0
    }

    # Score Option 1
    if very_sparse + sparse >= 4:
        scores['option1'] += 2
    if mixed > 0 or dense > 0:
        scores['option1'] += 1  # Adaptive expert count is good

    # Score Option 2
    if max_corr_diff > 0.2:
        scores['option2'] += 2
    if avg_overall_sparsity > 0.5:
        scores['option2'] += 1

    # Score Option 3
    if avg_overall_sparsity > 0.6:
        scores['option3'] += 2
    if very_sparse >= 3:
        scores['option3'] += 1

    print("\nData-driven scores:")
    print(f"  Option 1 (WHT-Guided Discovery): {scores['option1']}/3")
    print(f"  Option 2 (Dual-Space Routing): {scores['option2']}/3")
    print(f"  Option 3 (WHT-Native): {scores['option3']}/3")

    best_option = max(scores, key=scores.get)
    best_score = scores[best_option]

    print(f"\n{'='*70}")
    if best_score >= 2:
        print(f"✓ STRONG RECOMMENDATION: {best_option.upper()}")
    elif best_score == 1:
        print(f"⚠ WEAK RECOMMENDATION: {best_option.upper()}")
    else:
        print("⚠ NO CLEAR WINNER - consider hybrid approach")
    print(f"{'='*70}")

    return mother_analyses, scores


if __name__ == "__main__":
    try:
        analyses, scores = analyze_all_mothers_wht()

        # Save results
        output = {
            'analyses': [
                {k: v for k, v in m.items() if k != 'vec_analyses'}
                for m in analyses
            ],
            'scores': scores,
            'timestamp': str(np.datetime64('now'))
        }

        with open('wht_expert_placement_analysis.json', 'w') as f:
            json.dump(output, f, indent=2)

        print("\n✓ Analysis saved to: wht_expert_placement_analysis.json")

    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        print("\nPlease run: python extract_routing_eigenvectors.py first")
