"""
Create 6x6 Expert Routing System

Splits each of the 6 cognitive dimensions into 6 sub-experts,
creating a total of 36 orthogonal experts.

Structure:
- Logic: 6 experts (Logic_0 to Logic_5)
- Epistemic: 6 experts (Epistemic_0 to Epistemic_5)
- Temporal: 6 experts (Temporal_0 to Temporal_5)
- Causal: 6 experts (Causal_0 to Causal_5)
- Domain: 6 experts (Domain_0 to Domain_5)
- Ethics: 6 experts (Ethics_0 to Ethics_5)

Each expert gets ~10-11 eigenvector directions from its mother.
"""

import numpy as np
import jax.numpy as jnp
import pickle
from pathlib import Path


MOTHER_NAMES = [
    'Logic',
    'Epistemic',
    'Temporal',
    'Causal',
    'Domain',
    'Ethics'
]


def create_6x6_expert_assignments():
    """
    Create 36 expert assignments by splitting each mother's 64 eigenvectors
    into 6 sub-groups.

    Returns:
        expert_assignments: (384,) array mapping each routing direction to expert 0-35
        expert_names: List of 36 expert names
    """
    print("="*70)
    print("CREATING 6x6 EXPERT ASSIGNMENTS")
    print("="*70)

    # Load original routing data
    routing_matrix = np.load('routing_artifacts/routing_matrix.npy')  # (768, 384)
    routing_labels = np.load('routing_artifacts/routing_labels.npy')  # (384,) - mother IDs 0-5

    print(f"\nOriginal routing matrix: {routing_matrix.shape}")
    print(f"Original labels: {routing_labels.shape}")

    # Create new expert assignments (384,) with values 0-35
    expert_assignments = np.zeros(384, dtype=int)
    expert_names = []

    expert_id = 0

    for mother_id in range(6):
        mother_name = MOTHER_NAMES[mother_id]

        # Get indices for this mother
        mask = routing_labels == mother_id
        n_dirs = np.sum(mask)
        indices = np.where(mask)[0]

        print(f"\n{mother_name}:")
        print(f"  Total directions: {n_dirs}")

        # Split into 6 sub-experts
        dirs_per_expert = n_dirs // 6

        for sub_expert_id in range(6):
            # Calculate range of eigenvectors for this sub-expert
            start_idx = sub_expert_id * dirs_per_expert
            if sub_expert_id == 5:  # Last sub-expert gets remainder
                end_idx = n_dirs
            else:
                end_idx = (sub_expert_id + 1) * dirs_per_expert

            # Assign these directions to this expert
            expert_assignments[indices[start_idx:end_idx]] = expert_id

            # Create expert name
            expert_name = f"{mother_name}_{sub_expert_id}"
            expert_names.append(expert_name)

            n_assigned = end_idx - start_idx
            print(f"  Expert {expert_id:2d} ({expert_name:15s}): {n_assigned:2d} directions (eigenvectors {start_idx:2d}-{end_idx-1:2d})")

            expert_id += 1

    print(f"\n{'='*70}")
    print(f"Total experts created: {expert_id}")
    print(f"Expert assignment range: {expert_assignments.min()} to {expert_assignments.max()}")

    return expert_assignments, expert_names, routing_matrix


def create_expert_routing_matrices(expert_assignments, routing_matrix):
    """
    Create individual routing matrices for each of the 36 experts.

    Args:
        expert_assignments: (384,) array of expert IDs
        routing_matrix: (768, 384) full routing matrix

    Returns:
        expert_matrices: List of 36 matrices, each (768, n_dirs_i)
    """
    print(f"\n{'='*70}")
    print("CREATING EXPERT ROUTING MATRICES")
    print("="*70)

    expert_matrices = []

    for expert_id in range(36):
        mask = expert_assignments == expert_id
        expert_dirs = routing_matrix[:, mask]
        expert_matrices.append(expert_dirs)

        if expert_id % 6 == 0:  # Print every 6th (start of each mother)
            print(f"\nExperts {expert_id:2d}-{expert_id+5:2d}:")
        print(f"  Expert {expert_id:2d}: {expert_dirs.shape}")

    return expert_matrices


def verify_6x6_structure(expert_assignments, expert_names):
    """Verify the 6x6 structure is correct."""
    print(f"\n{'='*70}")
    print("VERIFYING 6x6 STRUCTURE")
    print("="*70)

    # Check we have 36 experts
    assert len(expert_names) == 36, f"Expected 36 experts, got {len(expert_names)}"
    print(f"✓ Correct number of experts: 36")

    # Check each mother has 6 sub-experts
    for mother_id in range(6):
        start_expert = mother_id * 6
        end_expert = start_expert + 6
        mother_experts = expert_names[start_expert:end_expert]

        mother_name = MOTHER_NAMES[mother_id]
        expected_names = [f"{mother_name}_{i}" for i in range(6)]

        assert mother_experts == expected_names, f"Mother {mother_id} structure wrong"
        print(f"✓ {mother_name}: {len(mother_experts)} sub-experts")

    # Check all directions are assigned
    assert expert_assignments.min() == 0, "Expert IDs should start at 0"
    assert expert_assignments.max() == 35, "Expert IDs should end at 35"
    assert len(expert_assignments) == 384, "Should have 384 directions"
    print(f"✓ All 384 directions assigned to experts 0-35")

    print(f"\n{'='*70}")
    print("VERIFICATION PASSED")
    print("="*70)


def compute_expert_orthogonality(expert_matrices, expert_names):
    """
    Compute orthogonality matrix for all 36 experts.

    This will be expensive (36x36 = 1,296 comparisons) but important to verify.
    """
    print(f"\n{'='*70}")
    print("COMPUTING 36x36 EXPERT ORTHOGONALITY")
    print("="*70)

    n_experts = len(expert_matrices)
    ortho_matrix = np.zeros((n_experts, n_experts))

    for i in range(n_experts):
        for j in range(n_experts):
            P_i = expert_matrices[i]
            P_j = expert_matrices[j]

            if i == j:
                # Self-orthogonality
                gram = P_i.T @ P_i
                identity = np.eye(P_i.shape[1])
                deviation = np.linalg.norm(gram - identity, ord='fro')
                ortho_matrix[i, j] = 1.0 / (1.0 + deviation)
            else:
                # Cross-orthogonality
                cross_gram = P_i.T @ P_j
                cross_norm = np.linalg.norm(cross_gram, ord='fro')
                max_norm = np.sqrt(P_i.shape[0] * min(P_i.shape[1], P_j.shape[1]))
                ortho_matrix[i, j] = cross_norm / (max_norm + 1e-10)

    # Analyze structure
    diagonal = np.diag(ortho_matrix)
    off_diagonal_mask = ~np.eye(n_experts, dtype=bool)
    off_diagonal = ortho_matrix[off_diagonal_mask]

    print(f"\nSelf-orthogonality (diagonal):")
    print(f"  Mean: {np.mean(diagonal):.4f}")
    print(f"  Std:  {np.std(diagonal):.4f}")

    print(f"\nCross-orthogonality (off-diagonal):")
    print(f"  Mean: {np.mean(off_diagonal):.4f}")
    print(f"  Std:  {np.std(off_diagonal):.4f}")
    print(f"  Max:  {np.max(off_diagonal):.4f}")

    # Within-mother vs cross-mother orthogonality
    within_mother = []
    cross_mother = []

    for i in range(n_experts):
        for j in range(i+1, n_experts):
            mother_i = i // 6
            mother_j = j // 6

            if mother_i == mother_j:
                within_mother.append(ortho_matrix[i, j])
            else:
                cross_mother.append(ortho_matrix[i, j])

    print(f"\nWithin-mother orthogonality (same cognitive dimension):")
    print(f"  Mean: {np.mean(within_mother):.4f}")
    print(f"  Max:  {np.max(within_mother):.4f}")

    print(f"\nCross-mother orthogonality (different cognitive dimensions):")
    print(f"  Mean: {np.mean(cross_mother):.4f}")
    print(f"  Max:  {np.max(cross_mother):.4f}")

    if np.mean(cross_mother) < 0.15:
        print(f"\n✓ EXCELLENT: Cross-mother separation maintained!")

    return ortho_matrix


def save_6x6_artifacts(expert_assignments, expert_names, expert_matrices, ortho_matrix):
    """Save all 6x6 expert routing artifacts."""
    print(f"\n{'='*70}")
    print("SAVING 6x6 EXPERT ARTIFACTS")
    print("="*70)

    output_dir = Path('routing_artifacts_6x6')
    output_dir.mkdir(exist_ok=True)

    # Save expert assignments
    assignments_path = output_dir / 'expert_assignments.npy'
    np.save(assignments_path, expert_assignments)
    print(f"  ✓ Saved: {assignments_path}")

    # Save expert names
    names_path = output_dir / 'expert_names.pkl'
    with open(names_path, 'wb') as f:
        pickle.dump(expert_names, f)
    print(f"  ✓ Saved: {names_path}")

    # Save individual expert matrices
    matrices_path = output_dir / 'expert_matrices.pkl'
    with open(matrices_path, 'wb') as f:
        pickle.dump(expert_matrices, f)
    print(f"  ✓ Saved: {matrices_path}")

    # Save orthogonality matrix
    ortho_path = output_dir / 'orthogonality_36x36.npy'
    np.save(ortho_path, ortho_matrix)
    print(f"  ✓ Saved: {ortho_path}")

    # Save complete metadata
    metadata = {
        'n_experts': 36,
        'n_mothers': 6,
        'experts_per_mother': 6,
        'total_routing_directions': 384,
        'expert_names': expert_names,
        'dim': 768
    }

    metadata_path = output_dir / 'metadata.pkl'
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"  ✓ Saved: {metadata_path}")

    print(f"\n{'='*70}")
    print("All artifacts saved to: routing_artifacts_6x6/")
    print("="*70)


def visualize_6x6_structure(expert_assignments, expert_names, ortho_matrix):
    """Create visualizations of the 6x6 expert structure."""
    print(f"\n{'='*70}")
    print("CREATING VISUALIZATIONS")
    print("="*70)

    import matplotlib.pyplot as plt

    output_dir = Path('outputs')

    # Figure 1: Expert assignment structure
    fig, ax = plt.subplots(figsize=(14, 8))

    # Create a bar chart showing eigenvectors per expert
    expert_counts = np.bincount(expert_assignments)
    colors = plt.cm.tab10(np.array([i//6 for i in range(36)]))

    bars = ax.bar(range(36), expert_counts, color=colors, alpha=0.7, edgecolor='black')

    # Add vertical lines to separate mothers
    for i in range(1, 6):
        ax.axvline(x=i*6 - 0.5, color='red', linestyle='--', linewidth=2)

    # Add mother labels
    for i in range(6):
        ax.text(i*6 + 2.5, max(expert_counts)*1.05, MOTHER_NAMES[i],
                ha='center', fontsize=12, fontweight='bold')

    ax.set_xlabel('Expert ID', fontsize=12)
    ax.set_ylabel('Number of Eigenvector Directions', fontsize=12)
    ax.set_title('6x6 Expert Structure: 36 Experts (6 per cognitive dimension)', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlim(-0.5, 35.5)

    plt.tight_layout()
    path1 = output_dir / '6x6_expert_structure.png'
    plt.savefig(path1, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {path1}")
    plt.close()

    # Figure 2: 36x36 Orthogonality heatmap
    fig, ax = plt.subplots(figsize=(16, 14))

    im = ax.imshow(ortho_matrix, cmap='RdYlGn_r', vmin=0, vmax=0.5)

    ax.set_xlabel('Expert ID', fontsize=12)
    ax.set_ylabel('Expert ID', fontsize=12)
    ax.set_title('36x36 Expert Orthogonality Matrix\n(Darker = More Orthogonal)', fontsize=14)

    # Add grid lines to separate mothers
    for i in range(1, 6):
        ax.axhline(y=i*6 - 0.5, color='white', linewidth=2)
        ax.axvline(x=i*6 - 0.5, color='white', linewidth=2)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Cross-Product Magnitude', rotation=270, labelpad=20)

    # Set ticks
    ax.set_xticks(range(0, 36, 6))
    ax.set_yticks(range(0, 36, 6))

    plt.tight_layout()
    path2 = output_dir / '6x6_orthogonality_heatmap.png'
    plt.savefig(path2, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {path2}")
    plt.close()

    # Figure 3: Within vs Cross mother orthogonality distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Collect within and cross-mother values
    within_mother = []
    cross_mother = []

    for i in range(36):
        for j in range(i+1, 36):
            mother_i = i // 6
            mother_j = j // 6

            if mother_i == mother_j:
                within_mother.append(ortho_matrix[i, j])
            else:
                cross_mother.append(ortho_matrix[i, j])

    # Plot distributions
    axes[0].hist(within_mother, bins=50, alpha=0.7, edgecolor='black', color='orange')
    axes[0].set_xlabel('Orthogonality Score')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title(f'Within-Mother Orthogonality\n(Same cognitive dimension)\nMean: {np.mean(within_mother):.4f}')
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(cross_mother, bins=50, alpha=0.7, edgecolor='black', color='green')
    axes[1].set_xlabel('Orthogonality Score')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title(f'Cross-Mother Orthogonality\n(Different cognitive dimensions)\nMean: {np.mean(cross_mother):.4f}')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path3 = output_dir / '6x6_orthogonality_distributions.png'
    plt.savefig(path3, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {path3}")
    plt.close()


if __name__ == "__main__":
    print("="*70)
    print("6x6 EXPERT ROUTING SYSTEM")
    print("="*70)
    print("\nCreating 36 orthogonal experts:")
    print("  - 6 cognitive dimensions (Logic, Epistemic, Temporal, Causal, Domain, Ethics)")
    print("  - 6 sub-experts per dimension")
    print("  - Total: 36 experts\n")

    # Step 1: Create expert assignments
    expert_assignments, expert_names, routing_matrix = create_6x6_expert_assignments()

    # Step 2: Verify structure
    verify_6x6_structure(expert_assignments, expert_names)

    # Step 3: Create expert routing matrices
    expert_matrices = create_expert_routing_matrices(expert_assignments, routing_matrix)

    # Step 4: Compute orthogonality
    ortho_matrix = compute_expert_orthogonality(expert_matrices, expert_names)

    # Step 5: Save artifacts
    save_6x6_artifacts(expert_assignments, expert_names, expert_matrices, ortho_matrix)

    # Step 6: Visualize
    visualize_6x6_structure(expert_assignments, expert_names, ortho_matrix)

    print(f"\n{'='*70}")
    print("6x6 EXPERT SYSTEM COMPLETE")
    print("="*70)

    print("\nNext steps:")
    print("  1. See visualizations in outputs/")
    print("  2. Use routing_artifacts_6x6/ for MoE implementation")
    print("  3. Run truth_routing_moe_6x6.py to test 36-expert routing")
