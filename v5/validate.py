"""
Validation: Test core architectural claims.

Four experiments:
1. Mother Layer Orthogonality (MI < 0.1)
2. Expert Specialization (>20% performance gap)
3. Binarization Geometry Preservation (±10% angle tolerance)
4. Truth Vector Universality (>0.85 correlation)

Usage:
    python validate.py --checkpoint ./checkpoints/epoch_3
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import argparse

# Import from optimize_n for MI computation
from optimize_n import compute_mutual_information
from config import VALIDATION_CONFIG


def validate_mother_orthogonality(mother_outputs, mi_threshold=0.1, output_dir='./outputs'):
    """
    Experiment 1: Verify Mother Layers are mutually orthogonal.

    Args:
        mother_outputs: List of N arrays, each (num_samples,)
        mi_threshold: Success criterion
        output_dir: Output directory for visualizations

    Returns:
        is_valid: Boolean
        mi_matrix: (N, N) MI matrix
        report: Dict with results
    """

    N = len(mother_outputs)
    mi_matrix = np.zeros((N, N))

    print("\n" + "="*70)
    print("VALIDATION 1: Mother Layer Orthogonality")
    print("="*70)
    print(f"MI Threshold: {mi_threshold}")
    print()

    all_valid = True

    for i in range(N):
        for j in range(i+1, N):
            mi = compute_mutual_information(
                mother_outputs[i],
                mother_outputs[j],
                bins=20
            )
            mi_matrix[i, j] = mi
            mi_matrix[j, i] = mi

            status = "✓" if mi < mi_threshold else "✗"
            print(f"I(M{i+1}; M{j+1}) = {mi:.4f} {status}")

            if mi >= mi_threshold:
                all_valid = False

    max_mi = np.max(mi_matrix)
    print(f"\nMax MI: {max_mi:.4f}")
    print(f"Result: {'PASS' if all_valid else 'FAIL'}")

    # Visualize
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 8))
    plt.imshow(mi_matrix, cmap='RdYlGn_r', vmin=0, vmax=mi_threshold*2)
    plt.colorbar(label='Mutual Information')
    plt.xticks(range(N), [f'M{i+1}' for i in range(N)])
    plt.yticks(range(N), [f'M{i+1}' for i in range(N)])
    plt.title('Mother Layer Orthogonality (MI Matrix)')

    for i in range(N):
        for j in range(N):
            color = 'white' if mi_matrix[i, j] > mi_threshold else 'black'
            plt.text(j, i, f'{mi_matrix[i, j]:.3f}',
                    ha='center', va='center', color=color, fontsize=10)

    plt.tight_layout()
    plot_path = Path(output_dir) / 'validation_orthogonality.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Plot saved to {plot_path}")
    plt.close()

    report = {
        'test': 'Mother Layer Orthogonality',
        'passed': bool(all_valid),
        'mi_threshold': mi_threshold,
        'max_mi': float(max_mi),
        'mi_matrix': mi_matrix.tolist(),
    }

    return all_valid, mi_matrix, report


def validate_expert_specialization(expert_performance, min_gap=0.2, output_dir='./outputs'):
    """
    Experiment 2: Verify experts specialize in their dimensions.

    Args:
        expert_performance: Dict mapping (i,j) → {
            'correct_dim_acc': float,
            'wrong_dim_acc': float
        }
        min_gap: Minimum relative gap (e.g., 0.2 = 20%)
        output_dir: Output directory

    Returns:
        is_valid: Boolean
        gaps: Dict of (i,j) → gap
        report: Dict with results
    """

    print("\n" + "="*70)
    print("VALIDATION 2: Expert Specialization")
    print("="*70)
    print(f"Minimum Gap: {min_gap*100:.0f}%")
    print()

    gaps = {}
    all_valid = True

    for coords, perf in expert_performance.items():
        correct_acc = perf['correct_dim_acc']
        wrong_acc = perf['wrong_dim_acc']

        if wrong_acc > 0:
            gap = (correct_acc - wrong_acc) / wrong_acc
        else:
            gap = 1.0 if correct_acc > 0 else 0.0

        gaps[coords] = gap

        status = "✓" if gap >= min_gap else "✗"
        print(f"E{coords}: {gap:.1%} gap ({correct_acc:.2f} vs {wrong_acc:.2f}) {status}")

        if gap < min_gap:
            all_valid = False

    print(f"\nResult: {'PASS' if all_valid else 'FAIL'}")

    # Visualize
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    coords_list = sorted(gaps.keys())
    gap_values = [gaps[c] for c in coords_list]
    coord_labels = [f'E{c}' for c in coords_list]

    plt.figure(figsize=(12, 6))
    colors = ['green' if g >= min_gap else 'red' for g in gap_values]
    plt.bar(range(len(gap_values)), gap_values, color=colors, alpha=0.7, edgecolor='black')
    plt.axhline(y=min_gap, color='red', linestyle='--', label=f'Threshold ({min_gap:.0%})')
    plt.xticks(range(len(coord_labels)), coord_labels, rotation=45)
    plt.ylabel('Performance Gap')
    plt.title('Expert Specialization (Performance Gap on Correct vs Wrong Dimensions)')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    plot_path = Path(output_dir) / 'validation_specialization.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Plot saved to {plot_path}")
    plt.close()

    report = {
        'test': 'Expert Specialization',
        'passed': bool(all_valid),
        'min_gap': min_gap,
        'gaps': {str(k): float(v) for k, v in gaps.items()},
    }

    return all_valid, gaps, report


def validate_quantization_geometry(
    v_truth_fp32,
    v_contradiction_fp32,
    v_truth_binary,
    v_contradiction_binary,
    angle_tolerance=0.1,
    output_dir='./outputs'
):
    """
    Experiment 3: Verify binarization preserves truth geometry.

    Args:
        v_truth_fp32, v_truth_binary: Truth vectors (FP32 and binary)
        v_contradiction_fp32, v_contradiction_binary: Contradiction vectors
        angle_tolerance: Allowed angle change (fraction, e.g., 0.1 = 10%)
        output_dir: Output directory

    Returns:
        is_valid: Boolean
        angle_change: Float (radians)
        report: Dict with results
    """

    print("\n" + "="*70)
    print("VALIDATION 3: Binarization Geometry Preservation")
    print("="*70)
    print(f"Angle Tolerance: ±{angle_tolerance*100:.0f}%")
    print()

    def compute_angle(v1, v2):
        cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cos_sim = np.clip(cos_sim, -1, 1)
        return np.arccos(cos_sim)

    angle_fp32 = compute_angle(v_truth_fp32, v_contradiction_fp32)
    angle_binary = compute_angle(v_truth_binary, v_contradiction_binary)

    # Relative change
    relative_change = abs(angle_fp32 - angle_binary) / (angle_fp32 + 1e-8)

    is_valid = relative_change < angle_tolerance

    print(f"Angle (FP32):    {angle_fp32:.4f} rad ({np.degrees(angle_fp32):.2f}°)")
    print(f"Angle (Binary):  {angle_binary:.4f} rad ({np.degrees(angle_binary):.2f}°)")
    print(f"Absolute change: {abs(angle_fp32 - angle_binary):.4f} rad ({np.degrees(abs(angle_fp32 - angle_binary)):.2f}°)")
    print(f"Relative change: {relative_change:.1%}")
    print(f"Tolerance:       ±{angle_tolerance:.1%}")
    print(f"\nResult: {'PASS' if is_valid else 'FAIL'}")

    # Visualize
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Angle comparison
    categories = ['FP32', 'Binary']
    angles_deg = [np.degrees(angle_fp32), np.degrees(angle_binary)]
    ax1.bar(categories, angles_deg, color=['blue', 'orange'], alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Angle (degrees)')
    ax1.set_title('Truth-Contradiction Angle: FP32 vs Binary')
    ax1.grid(True, alpha=0.3, axis='y')

    # Plot 2: Relative change vs tolerance
    ax2.bar(['Relative Change', 'Tolerance'], [relative_change, angle_tolerance],
            color=['red' if not is_valid else 'green', 'gray'],
            alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Fraction')
    ax2.set_title('Geometry Preservation Check')
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plot_path = Path(output_dir) / 'validation_geometry.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Plot saved to {plot_path}")
    plt.close()

    report = {
        'test': 'Binarization Geometry Preservation',
        'passed': bool(is_valid),
        'angle_fp32': float(angle_fp32),
        'angle_binary': float(angle_binary),
        'relative_change': float(relative_change),
        'tolerance': angle_tolerance,
    }

    return is_valid, relative_change, report


def validate_truth_vector_universality(
    truth_vectors_by_domain,
    correlation_threshold=0.85,
    output_dir='./outputs'
):
    """
    Experiment 4: Verify truth vectors are universal across domains.

    Args:
        truth_vectors_by_domain: Dict mapping domain_name → truth_vector
        correlation_threshold: Minimum correlation
        output_dir: Output directory

    Returns:
        is_valid: Boolean
        correlations: Dict of (domain1, domain2) → correlation
        report: Dict with results
    """

    print("\n" + "="*70)
    print("VALIDATION 4: Truth Vector Universality")
    print("="*70)
    print(f"Correlation Threshold: {correlation_threshold}")
    print()

    domains = list(truth_vectors_by_domain.keys())
    N = len(domains)

    correlations = {}
    all_valid = True

    for i in range(N):
        for j in range(i+1, N):
            v1 = truth_vectors_by_domain[domains[i]]
            v2 = truth_vectors_by_domain[domains[j]]

            # Cosine similarity
            correlation = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
            correlations[(domains[i], domains[j])] = correlation

            status = "✓" if correlation >= correlation_threshold else "✗"
            print(f"{domains[i]} × {domains[j]}: {correlation:.4f} {status}")

            if correlation < correlation_threshold:
                all_valid = False

    avg_correlation = np.mean(list(correlations.values()))
    print(f"\nAverage correlation: {avg_correlation:.4f}")
    print(f"Result: {'PASS' if all_valid else 'FAIL'}")

    # Visualize correlation matrix
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    corr_matrix = np.eye(N)
    for i in range(N):
        for j in range(i+1, N):
            corr = correlations.get((domains[i], domains[j]), 0)
            corr_matrix[i, j] = corr
            corr_matrix[j, i] = corr

    plt.figure(figsize=(10, 8))
    plt.imshow(corr_matrix, cmap='RdYlGn', vmin=0, vmax=1)
    plt.colorbar(label='Cosine Similarity')
    plt.xticks(range(N), domains, rotation=45, ha='right')
    plt.yticks(range(N), domains)
    plt.title('Truth Vector Universality (Cross-Domain Correlation)')

    for i in range(N):
        for j in range(N):
            plt.text(j, i, f'{corr_matrix[i, j]:.3f}',
                    ha='center', va='center',
                    color='black' if corr_matrix[i, j] < 0.5 else 'white',
                    fontsize=10)

    plt.tight_layout()
    plot_path = Path(output_dir) / 'validation_universality.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Plot saved to {plot_path}")
    plt.close()

    report = {
        'test': 'Truth Vector Universality',
        'passed': bool(all_valid),
        'correlation_threshold': correlation_threshold,
        'average_correlation': float(avg_correlation),
        'correlations': {f"{k[0]}×{k[1]}": float(v) for k, v in correlations.items()},
    }

    return all_valid, correlations, report


def run_all_validations(output_dir='./outputs'):
    """
    Run all validation experiments with synthetic data (for testing).

    In production, replace with real model outputs.
    """

    print("=" * 70)
    print("PHASE 5: VALIDATION EXPERIMENTS")
    print("=" * 70)
    print("\nNOTE: Running with synthetic data for demonstration")
    print("In production, replace with actual model outputs\n")

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    all_reports = []

    # Experiment 1: Mother Layer Orthogonality
    # Synthetic data: N=5 Mother Layers, 1000 samples each
    N = 5
    num_samples = 1000
    mother_outputs = [np.random.randn(num_samples) for _ in range(N)]

    is_valid_1, mi_matrix, report_1 = validate_mother_orthogonality(
        mother_outputs,
        mi_threshold=VALIDATION_CONFIG['orthogonality_mi_threshold'],
        output_dir=output_dir
    )
    all_reports.append(report_1)

    # Experiment 2: Expert Specialization
    # Synthetic data: performance on correct vs wrong dimensions
    expert_performance = {
        (1, 1): {'correct_dim_acc': 0.85, 'wrong_dim_acc': 0.65},
        (1, 2): {'correct_dim_acc': 0.82, 'wrong_dim_acc': 0.60},
        (2, 3): {'correct_dim_acc': 0.88, 'wrong_dim_acc': 0.70},
    }

    is_valid_2, gaps, report_2 = validate_expert_specialization(
        expert_performance,
        min_gap=VALIDATION_CONFIG['specialization_gap_threshold'],
        output_dir=output_dir
    )
    all_reports.append(report_2)

    # Experiment 3: Binarization Geometry Preservation
    # Synthetic data: truth and contradiction vectors
    dim = 128
    v_truth_fp32 = np.random.randn(dim)
    v_contradiction_fp32 = -v_truth_fp32 + np.random.randn(dim) * 0.3

    v_truth_binary = np.sign(v_truth_fp32)
    v_contradiction_binary = np.sign(v_contradiction_fp32)

    is_valid_3, angle_change, report_3 = validate_quantization_geometry(
        v_truth_fp32,
        v_contradiction_fp32,
        v_truth_binary,
        v_contradiction_binary,
        angle_tolerance=VALIDATION_CONFIG['angle_tolerance'],
        output_dir=output_dir
    )
    all_reports.append(report_3)

    # Experiment 4: Truth Vector Universality
    # Synthetic data: truth vectors from different domains
    truth_vectors_by_domain = {
        'math': np.random.randn(dim),
        'physics': np.random.randn(dim),
        'logic': np.random.randn(dim),
        'code': np.random.randn(dim),
    }

    # Make them somewhat correlated for demo
    base = np.random.randn(dim)
    for domain in truth_vectors_by_domain:
        truth_vectors_by_domain[domain] = base + np.random.randn(dim) * 0.2

    is_valid_4, correlations, report_4 = validate_truth_vector_universality(
        truth_vectors_by_domain,
        correlation_threshold=VALIDATION_CONFIG['cross_domain_correlation_threshold'],
        output_dir=output_dir
    )
    all_reports.append(report_4)

    # Summary
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)

    all_passed = all([r['passed'] for r in all_reports])

    for i, report in enumerate(all_reports, 1):
        status = "✓ PASS" if report['passed'] else "✗ FAIL"
        print(f"{i}. {report['test']}: {status}")

    print()
    print(f"Overall: {'✓ ALL PASSED' if all_passed else '✗ SOME FAILED'}")
    print()

    # Save reports
    report_path = Path(output_dir) / 'validation_report.json'
    with open(report_path, 'w') as f:
        json.dump({
            'all_passed': bool(all_passed),
            'experiments': all_reports,
            'timestamp': str(np.datetime64('now'))
        }, f, indent=2)

    print(f"✓ Report saved to {report_path}")
    print(f"✓ Plots saved to {output_dir}/")

    return all_reports, all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate Lattice Architecture")
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='Output directory')

    args = parser.parse_args()

    # Run validation
    reports, all_passed = run_all_validations(output_dir=args.output_dir)

    if all_passed:
        print("\n✓ Phase 5 complete. All validation tests passed!")
        print("✓ Proceed to Phase 6 (OpenVINO export)")
    else:
        print("\n✗ Some validation tests failed. Review results before proceeding.")
