"""
Compare WHT Sparsity Patterns: Original vs WHT-Trained Mothers
===============================================================

This script compares the WHT sparsity patterns between:
1. Original mothers (domain-specific steering losses)
2. WHT-trained mothers (comprehensive WHT steering loss)

Goal: Determine if comprehensive WHT steering improved sparsity.
"""

import numpy as np
from pathlib import Path
from fast_hadamard_jax import fwht_iterative
import jax.numpy as jnp

MOTHER_NAMES = ['Logic', 'Epistemic', 'Temporal', 'Causal', 'Domain', 'Ethics']


def analyze_wht_sparsity(routing_matrix, routing_labels, name=""):
    """
    Analyze WHT sparsity of eigenvectors for each mother.

    Returns dict of sparsity metrics per mother.
    """
    print(f"\n{'='*70}")
    print(f"WHT SPARSITY ANALYSIS: {name}")
    print('='*70)

    results = {}

    for mother_id in range(6):
        mask = routing_labels == mother_id
        mother_eigenvecs = routing_matrix[:, mask]  # (768, 64)

        print(f"\n{MOTHER_NAMES[mother_id]}:")
        print(f"  Eigenvectors: {mother_eigenvecs.shape[1]}")

        # Pad to 1024 for WHT
        mother_eigenvecs_padded = np.pad(mother_eigenvecs, ((0, 256), (0, 0)), mode='constant')

        # Apply WHT to each eigenvector
        mother_eigenvecs_jax = jnp.array(mother_eigenvecs_padded.T)  # (64, 1024)
        wht_spectra = fwht_iterative(mother_eigenvecs_jax)  # (64, 1024)
        wht_spectra_np = np.array(wht_spectra)

        # Compute sparsity metrics per eigenvector
        energy_concentrations = []
        gini_coefficients = []
        l0_norms = []

        for i in range(wht_spectra_np.shape[0]):
            spectrum = np.abs(wht_spectra_np[i])

            # Energy concentration (top 10% of coefficients)
            sorted_spectrum = np.sort(spectrum)[::-1]
            top_10pct_count = max(1, int(0.1 * len(spectrum)))
            energy_top = np.sum(sorted_spectrum[:top_10pct_count]**2)
            energy_total = np.sum(spectrum**2)
            energy_conc = energy_top / (energy_total + 1e-10)
            energy_concentrations.append(energy_conc)

            # Gini coefficient (inequality measure)
            sorted_spectrum_asc = np.sort(spectrum)
            n = len(sorted_spectrum_asc)
            index = np.arange(1, n + 1)
            gini = (2 * np.sum(index * sorted_spectrum_asc)) / (n * np.sum(sorted_spectrum_asc)) - (n + 1) / n
            gini_coefficients.append(gini)

            # L0 norm (number of significant coefficients)
            threshold = 0.1 * np.max(spectrum)
            l0 = np.sum(spectrum > threshold)
            l0_norms.append(l0)

        # Average metrics across all eigenvectors for this mother
        avg_energy = np.mean(energy_concentrations)
        avg_gini = np.mean(gini_coefficients)
        avg_l0 = np.mean(l0_norms)

        print(f"  Energy concentration (top 10%): {avg_energy:.4f}")
        print(f"  Gini coefficient: {avg_gini:.4f}")
        print(f"  Avg significant coefficients: {avg_l0:.1f} / 1024")

        # Classify sparsity
        if avg_energy > 0.7:
            sparsity_class = "VERY SPARSE (truth-aligned)"
        elif avg_energy > 0.5:
            sparsity_class = "SPARSE"
        elif avg_energy > 0.35:
            sparsity_class = "MIXED"
        else:
            sparsity_class = "DENSE (contradiction-prone)"

        print(f"  Classification: {sparsity_class}")

        results[MOTHER_NAMES[mother_id]] = {
            'energy_concentration': avg_energy,
            'gini': avg_gini,
            'l0_norm': avg_l0,
            'classification': sparsity_class
        }

    return results


def main():
    print("=" * 70)
    print("COMPARING WHT SPARSITY: ORIGINAL VS WHT-TRAINED")
    print("=" * 70)

    # Load original routing artifacts
    print("\nLoading original mothers (domain-specific steering)...")
    orig_routing = np.load('routing_artifacts/routing_matrix.npy')
    orig_labels = np.load('routing_artifacts/routing_labels.npy')
    print(f"  ✓ Loaded: {orig_routing.shape}, {orig_labels.shape}")

    # Load WHT-trained routing artifacts
    print("\nLoading WHT-trained mothers (comprehensive WHT steering)...")
    wht_routing = np.load('routing_artifacts_wht/routing_matrix.npy')
    wht_labels = np.load('routing_artifacts_wht/routing_labels.npy')
    print(f"  ✓ Loaded: {wht_routing.shape}, {wht_labels.shape}")

    # Analyze original mothers
    orig_results = analyze_wht_sparsity(orig_routing, orig_labels, "ORIGINAL MOTHERS")

    # Analyze WHT-trained mothers
    wht_results = analyze_wht_sparsity(wht_routing, wht_labels, "WHT-TRAINED MOTHERS")

    # Comparison
    print(f"\n{'='*70}")
    print("COMPARISON SUMMARY")
    print('='*70)

    print(f"\n{'Mother':<12} {'Original Energy':<18} {'WHT-Trained Energy':<20} {'Improvement':<12} {'Result'}")
    print("-" * 70)

    improvements = []
    for mother in MOTHER_NAMES:
        orig_energy = orig_results[mother]['energy_concentration']
        wht_energy = wht_results[mother]['energy_concentration']
        improvement = wht_energy - orig_energy
        improvements.append(improvement)

        if improvement > 0.05:
            result = "✓ Better"
        elif improvement < -0.05:
            result = "✗ Worse"
        else:
            result = "~ Similar"

        print(f"{mother:<12} {orig_energy:<18.4f} {wht_energy:<20.4f} {improvement:>+.4f}      {result}")

    avg_improvement = np.mean(improvements)
    print(f"\nAverage improvement: {avg_improvement:+.4f}")

    # Classification comparison
    print(f"\n{'='*70}")
    print("SPARSITY CLASSIFICATION CHANGES")
    print('='*70)

    for mother in MOTHER_NAMES:
        orig_class = orig_results[mother]['classification']
        wht_class = wht_results[mother]['classification']

        if orig_class != wht_class:
            print(f"  {mother}: {orig_class} → {wht_class}")
        else:
            print(f"  {mother}: {orig_class} (unchanged)")

    # Overall verdict
    print(f"\n{'='*70}")
    print("VERDICT")
    print('='*70)

    if avg_improvement > 0.1:
        verdict = "✓ SIGNIFICANT IMPROVEMENT - WHT steering successfully increased sparsity!"
        recommendation = "Recommendation: Use WHT-trained eigenvectors for MoE routing"
    elif avg_improvement > 0.02:
        verdict = "~ MODEST IMPROVEMENT - Some sparsity gains observed"
        recommendation = "Recommendation: Consider using WHT-trained eigenvectors"
    elif avg_improvement > -0.02:
        verdict = "~ NO SIGNIFICANT CHANGE - Sparsity similar to original"
        recommendation = "Recommendation: Either set of eigenvectors acceptable"
    else:
        verdict = "✗ WORSE - WHT steering decreased sparsity"
        recommendation = "Recommendation: Stick with original eigenvectors"

    print(f"\n{verdict}")
    print(f"{recommendation}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
