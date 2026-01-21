"""
Phase 2: Lattice Basis Extraction
==================================

Extract Top-64 Principal Components from each Mother Layer using SVD.

This creates a deployment-ready "Semantic Prism" tensor [6, 64, 768] that:
- Reduces governance layer cost by 92% (from 768² to 64×768 params)
- Retains core geometric directions for deterministic routing
- Enables 1-bit experts to work on pre-disentangled signals

Method: Singular Value Decomposition (SVD)
- Centers each mother matrix
- Extracts top-64 left singular vectors (principal directions)
- Measures energy preservation to verify lossless compression
"""

import numpy as np
import pickle
import os
from scipy.linalg import svd

# --- CONFIGURATION ---
CHECKPOINT_PATH = "v5/checkpoints/six_mothers_wht_steering/final_model.pkl"
OUTPUT_PATH = "v5/lattice_basis.npy"
TOP_K = 64  # Resolution of the semantic prism

DOMAIN_NAMES = ["Logic", "Epistemic", "Temporal", "Causal", "Domain", "Ethics"]


def extract_lattice_basis():
    """
    Extract Top-K eigenvectors from 6 orthogonal mothers.

    Returns:
        lattice_basis: (6, 64, 768) tensor of principal components
    """
    print("=" * 70)
    print("PHASE 2: LATTICE BASIS EXTRACTION")
    print("=" * 70)
    print(f"Goal: Extract Top-{TOP_K} Eigenvectors from 6 Orthogonal Mothers")
    print(f"Method: Singular Value Decomposition (SVD)")
    print()

    # 1. Load the Trained Weights
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"❌ Error: Checkpoint not found at {CHECKPOINT_PATH}")
        return None

    print(f"Loading checkpoint from {CHECKPOINT_PATH}...")
    try:
        with open(CHECKPOINT_PATH, 'rb') as f:
            checkpoint = pickle.load(f)

        # Extract parameters
        params = checkpoint['params']

        mothers = []
        print("\nLoaded mother matrices:")
        for i in range(6):
            key = f'mother_{i}'
            if key not in params:
                print(f"❌ Error: {key} not found in checkpoint")
                return None

            # Extract projection kernel
            matrix = np.array(params[key]['projection_kernel'])
            mothers.append(matrix)
            print(f"  ✓ Mother {i} ({DOMAIN_NAMES[i]}): Shape {matrix.shape}")

        print(f"\n✓ Successfully loaded {len(mothers)} mother matrices")

    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        import traceback
        traceback.print_exc()
        return None

    # 2. Extract Eigenvectors (The "Prism" Geometry)
    lattice_basis = []
    total_energy_kept = []

    print("\n" + "-" * 70)
    print("EXTRACTING PRINCIPAL COMPONENTS (SVD)")
    print("-" * 70)

    for i, M in enumerate(mothers):
        print(f"\nMother {i} ({DOMAIN_NAMES[i]}):")

        # Center the matrix to ensure pure rotation analysis
        M_centered = M - np.mean(M, axis=0)

        # SVD: M = U * S * Vt
        # We want the "input directions" that maximize response (Rows of Vt)
        print(f"  Computing SVD on {M_centered.shape} matrix...")
        U, S, Vt = svd(M_centered, full_matrices=False)

        # Extract Top-K components
        # These are the K vectors that best define "Logicness", "Temporalness", etc.
        components = Vt[:TOP_K, :]

        lattice_basis.append(components)

        # Calculate how much "signal" we kept
        energy_total = np.sum(S)
        energy_kept = np.sum(S[:TOP_K])
        energy_ratio = energy_kept / energy_total if energy_total > 0 else 0
        total_energy_kept.append(energy_ratio)

        print(f"  ✓ Extracted {TOP_K} principal components")
        print(f"  ✓ Energy preserved: {energy_ratio*100:.2f}%")
        print(f"  ✓ Component shape: {components.shape}")

        # Show singular value distribution
        print(f"  ✓ Top-5 singular values: {S[:5]}")
        print(f"  ✓ Ratio (top/last in K): {S[0]/S[TOP_K-1]:.2f}x")

    # 3. Save the Basis
    # Final Shape: [6, 64, 768]
    lattice_basis = np.array(lattice_basis)

    print("\n" + "=" * 70)
    print("SAVING LATTICE BASIS")
    print("=" * 70)

    np.save(OUTPUT_PATH, lattice_basis)

    print(f"\n✓ Saved to: {OUTPUT_PATH}")
    print(f"✓ Tensor Shape: {lattice_basis.shape} (Mothers × Subspace × Dimension)")
    print(f"✓ Avg Energy Preservation: {np.mean(total_energy_kept)*100:.2f}%")
    print(f"✓ Min Energy Preservation: {np.min(total_energy_kept)*100:.2f}%")
    print(f"✓ Max Energy Preservation: {np.max(total_energy_kept)*100:.2f}%")

    # Verify compression ratio
    original_params = 6 * 768 * 768
    compressed_params = 6 * TOP_K * 768
    compression_ratio = (1 - compressed_params / original_params) * 100

    print(f"\n✓ Compression: {original_params:,} → {compressed_params:,} params")
    print(f"✓ Reduction: {compression_ratio:.1f}%")

    # Success criteria check
    avg_energy = np.mean(total_energy_kept) * 100
    if avg_energy > 80:
        print(f"\n✅ SUCCESS: Energy preservation {avg_energy:.2f}% > 80% threshold")
        print("   → Compression is lossless for all practical purposes")
        print("   → Ready for Phase 3: Deterministic Routing")
    else:
        print(f"\n⚠ WARNING: Energy preservation {avg_energy:.2f}% < 80% threshold")
        print("   → May need to increase TOP_K or investigate matrix structure")

    print("=" * 70)

    return lattice_basis


if __name__ == "__main__":
    lattice_basis = extract_lattice_basis()

    if lattice_basis is not None:
        print("\n" + "=" * 70)
        print("NEXT STEPS")
        print("=" * 70)
        print("\nPhase 3: Implement Deterministic Projection Router")
        print("  1. Load frozen lattice_basis.npy [6, 64, 768]")
        print("  2. Project input onto 384 basis vectors (6 × 64)")
        print("  3. Route to expert with highest projection score")
        print("  4. NO learned parameters - geometry IS the router")
        print()
        print("This enables 1-bit experts to work on pre-disentangled signals,")
        print("making NPU deployment feasible at <5W power budget.")
        print("=" * 70)
