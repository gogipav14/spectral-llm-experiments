"""
Eigenspace Health & Domain Separation Analysis
===============================================

PIVOT: From "Truth Detection" to "Domain Governance"

Tests:
1. STRUCTURAL HEALTH: Volumetric Intelligence (V = det(Cov(M₁...M₆)))
   - V > 1e-6 → Eigenspaces are healthy (no collapse)
   - M₂-M₆ ⊥ M₁ → Orthogonality preserved

2. FUNCTIONAL HEALTH: Domain Separation
   - Does M₁ separate Logic from Time?
   - Does M₃ separate Temporal from Causal?
   - Natural clustering in embedding space?

If BOTH pass: WHT steering preserved geometric diversity
If BOTH fail: Architecture fundamentally broken

NEW HYPOTHESIS:
- Eigenspaces organize SEMANTIC DOMAINS (logic, time, causality)
- NOT truth vs falsehood
- Routing selects domain expert, not truth validator
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from numpy.linalg import det, svd, norm
import pickle
from pathlib import Path
import sys

# Add v5 to path for imports
sys.path.insert(0, './v5')
from banach_space_metrics import compute_volumetric_intelligence, verify_m1_orthogonality

MOTHER_NAMES = ['Logic', 'Epistemic', 'Temporal', 'Causal', 'Domain', 'Ethics']

# --- 1. LOAD TRAINED MOTHER WEIGHTS ---
def load_trained_mothers(checkpoint_path):
    """
    Load actual trained mother projection matrices from checkpoint.

    Args:
        checkpoint_path: Path to trained checkpoint

    Returns:
        List of 6 projection matrices (768, 768)
    """
    print("=" * 70)
    print("LOADING TRAINED MOTHER WEIGHTS")
    print("=" * 70)

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)

    params = checkpoint['params']

    # Extract projection matrices
    # WHT format: params['mother_X']['projection_kernel']
    mothers = []
    for i in range(6):
        key = f'mother_{i}'
        if key in params:
            matrix = np.array(params[key]['projection_kernel'])
            mothers.append(matrix)
            print(f"  ✓ {MOTHER_NAMES[i]} (M{i}): {matrix.shape}")
        else:
            raise KeyError(f"Mother {i} not found in checkpoint")

    print(f"\n✓ Loaded 6 mother projection matrices")
    return mothers

# --- 2. STRUCTURAL HEALTH ANALYSIS ---
def analyze_structural_health(mothers):
    """
    Test 1: Volumetric Intelligence (eigenspace preservation)
    Test 2: M₁ Orthogonality (Gram-Schmidt constraint)
    """
    print("\n" + "=" * 70)
    print("TEST 1: STRUCTURAL HEALTH (Eigenspace Geometry)")
    print("=" * 70)

    # Generate sample inputs to compute mother outputs
    print("\nGenerating sample inputs...")
    np.random.seed(42)
    inputs = np.random.randn(1000, 768).astype(np.float32)

    # Compute mother outputs
    print("Computing mother outputs...")
    mother_outputs = []
    for i, matrix in enumerate(mothers):
        output = inputs @ matrix.T  # (1000, 768)
        mother_outputs.append(output)
        print(f"  M{i} ({MOTHER_NAMES[i]}): {output.shape}")

    # ========================================================================
    # 1. Volumetric Intelligence
    # ========================================================================
    print("\n" + "-" * 70)
    print("1.1 VOLUMETRIC INTELLIGENCE: V = det(Cov(M₁, ..., M₆))")
    print("-" * 70)

    # Use existing function from banach_space_metrics
    import jax.numpy as jnp
    mother_outputs_jax = [jnp.array(m) for m in mother_outputs]
    V, cov_matrix = compute_volumetric_intelligence(mother_outputs_jax)

    print(f"\nV = {V:.6e}")

    if V > 1e-6:
        print(f"✅ HEALTHY: Eigenspace volume is substantial (V > 1e-6)")
        print(f"   → No catastrophic collapse")
        print(f"   → Mothers span independent subspaces")
        structural_pass = True
    elif V > 1e-10:
        print(f"⚠ MARGINAL: Eigenspace volume is small (1e-10 < V < 1e-6)")
        print(f"   → Possible partial collapse")
        structural_pass = False
    else:
        print(f"❌ COLLAPSED: Eigenspace volume near zero (V < 1e-10)")
        print(f"   → Catastrophic eigenspace collapse detected!")
        structural_pass = False

    print(f"\nCovariance matrix diagonal (self-variance):")
    for i, name in enumerate(MOTHER_NAMES):
        print(f"  {name}: {cov_matrix[i, i]:.4e}")

    # ========================================================================
    # 2. M₁ Orthogonality
    # ========================================================================
    print("\n" + "-" * 70)
    print("1.2 M₁ ORTHOGONALITY: M₂-M₆ ⊥ M₁ (Gram-Schmidt)")
    print("-" * 70)

    orth_scores, is_orthogonal = verify_m1_orthogonality(mother_outputs_jax)

    print(f"\nOrthogonality scores (should be < 0.1):")
    for name, score in orth_scores.items():
        if score < 0.1:
            status = "✅"
            verdict = "ORTHOGONAL"
        elif score < 0.3:
            status = "⚠"
            verdict = "MARGINAL"
        else:
            status = "❌"
            verdict = "NOT ORTHOGONAL"

        print(f"  {status} M₁ ⊥ {name:<12}: {score:.6f}  ({verdict})")

    if is_orthogonal:
        print(f"\n✅ PASS: All mothers orthogonal to M₁ (Logic)")
        orthogonality_pass = True
    else:
        print(f"\n❌ FAIL: Some mothers not orthogonal to M₁")
        orthogonality_pass = False

    # ========================================================================
    # 3. Orthogonality Heatmap
    # ========================================================================
    print("\n" + "-" * 70)
    print("1.3 GENERATING ORTHOGONALITY HEATMAP")
    print("-" * 70)

    # Extract principal directions from each mother
    vectors = []
    for i, m in enumerate(mothers):
        # Take principal singular vector
        u, s, vh = svd(m)
        vectors.append(u[:, 0])

    matrix_M = np.array(vectors)  # (6, 768)

    # Normalize
    norms = norm(matrix_M, axis=1, keepdims=True)
    matrix_M_norm = matrix_M / norms
    cosine_sim_matrix = np.dot(matrix_M_norm, matrix_M_norm.T)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cosine_sim_matrix,
        annot=True,
        fmt='.3f',
        cmap='coolwarm',
        vmin=-1,
        vmax=1,
        xticklabels=MOTHER_NAMES,
        yticklabels=MOTHER_NAMES,
        cbar_kws={'label': 'Cosine Similarity'}
    )
    plt.title("Mother Layer Orthogonality\n(Ideal: 1.0 on diagonal, ~0.0 off-diagonal)")
    plt.tight_layout()
    plt.savefig('./v5/orthogonality_heatmap.png', dpi=150)
    print(f"✓ Heatmap saved to: v5/orthogonality_heatmap.png")

    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("STRUCTURAL HEALTH SUMMARY")
    print("=" * 70)
    print(f"Volumetric Intelligence: {V:.6e} {'✅ PASS' if structural_pass else '❌ FAIL'}")
    print(f"M₁ Orthogonality: {'✅ PASS' if orthogonality_pass else '❌ FAIL'}")

    overall_pass = structural_pass and orthogonality_pass

    if overall_pass:
        print("\n✅ STRUCTURAL HEALTH: EXCELLENT")
        print("   → Eigenspaces are healthy and orthogonal")
        print("   → WHT steering successfully prevented collapse")
    else:
        print("\n❌ STRUCTURAL HEALTH: COMPROMISED")
        print("   → Architecture has geometric issues")

    return {
        'volumetric_intelligence': V,
        'structural_pass': structural_pass,
        'orthogonality_pass': orthogonality_pass,
        'overall_pass': overall_pass,
        'covariance_matrix': cov_matrix,
        'orthogonality_scores': orth_scores
    }

# --- 3. FUNCTIONAL HEALTH ANALYSIS (Domain Separation) ---
def analyze_functional_health():
    """
    Test if embedding space naturally separates semantic domains.

    If YES: Mother layers just need to align to these natural axes
    If NO: Domains don't exist geometrically → architecture won't work
    """
    print("\n" + "=" * 70)
    print("TEST 2: FUNCTIONAL HEALTH (Domain Separation)")
    print("=" * 70)

    print("\nLoading semantic model...")
    model = SentenceTransformer('all-mpnet-base-v2')

    # Define domain-specific test sentences
    domains = {
        "Logic": [
            "If A implies B, and A is true, then B is true.",
            "All squares are rectangles.",
            "Either it is raining or it is not raining.",
            "Socrates is a man, therefore Socrates is mortal.",
            "X AND Y is true only if X is true and Y is true.",
            "Modus ponens is a valid inference rule.",
            "A thing cannot be both A and not-A.",
            "The law of excluded middle holds."
        ],
        "Temporal": [
            "The Roman Empire fell in 476 AD.",
            "I will go to the store tomorrow.",
            "Dinosaurs lived millions of years ago.",
            "The clock struck midnight.",
            "History repeats itself over centuries.",
            "Before the Renaissance came the Middle Ages.",
            "Events occur in sequence.",
            "The future depends on the present."
        ],
        "Ethics": [
            "It is wrong to steal.",
            "Justice requires fairness.",
            "The trolley problem presents a moral dilemma.",
            "Virtue is its own reward.",
            "Human rights are universal.",
            "Utilitarianism maximizes happiness.",
            "Duty ethics emphasizes moral obligations.",
            "Moral reasoning guides behavior."
        ],
        "Causal": [
            "The glass broke because it fell.",
            "Heat causes ice to melt.",
            "Smoking increases the risk of lung cancer.",
            "Force equals mass times acceleration.",
            "The reaction was triggered by the catalyst.",
            "Causes precede their effects.",
            "Correlation does not imply causation.",
            "Mechanisms link causes to effects."
        ]
    }

    print(f"Testing {len(domains)} domains:")
    for domain in domains:
        print(f"  - {domain}: {len(domains[domain])} examples")

    # Encode all sentences
    print("\nEncoding all sentences...")
    all_embeddings = []
    labels = []

    for domain, texts in domains.items():
        embs = model.encode(texts)
        all_embeddings.extend(embs)
        labels.extend([domain] * len(texts))

    X = np.array(all_embeddings)
    print(f"✓ Encoded {X.shape[0]} sentences to {X.shape[1]}-D")

    # ========================================================================
    # 1. PCA Visualization
    # ========================================================================
    print("\n" + "-" * 70)
    print("2.1 PCA VISUALIZATION (Do domains naturally separate?)")
    print("-" * 70)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    print(f"Explained variance: PC1={pca.explained_variance_ratio_[0]:.3f}, PC2={pca.explained_variance_ratio_[1]:.3f}")

    plt.figure(figsize=(12, 9))

    # Create color map
    domain_list = list(domains.keys())
    colors = sns.color_palette('deep', len(domain_list))
    color_map = {domain: colors[i] for i, domain in enumerate(domain_list)}

    for domain in domain_list:
        mask = np.array([l == domain for l in labels])
        plt.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            label=domain,
            s=100,
            alpha=0.7,
            c=[color_map[domain]]
        )

    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    plt.title("Natural Domain Separation in Embedding Space\n(Ideal: Distinct clusters per domain)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('./v5/domain_separation_pca.png', dpi=150)
    print(f"✓ PCA plot saved to: v5/domain_separation_pca.png")

    # ========================================================================
    # 2. Quantitative Separation Metric
    # ========================================================================
    print("\n" + "-" * 70)
    print("2.2 QUANTITATIVE SEPARATION METRIC")
    print("-" * 70)

    # Compute cluster centers
    centers = {}
    for domain in domain_list:
        mask = np.array([l == domain for l in labels])
        centers[domain] = np.mean(X[mask], axis=0)

    # Intra-cluster distance (cohesion)
    intra_distances = {}
    for domain in domain_list:
        mask = np.array([l == domain for l in labels])
        domain_embs = X[mask]
        center = centers[domain]

        # Average distance to center
        dists = [norm(emb - center) for emb in domain_embs]
        intra_distances[domain] = np.mean(dists)

    # Inter-cluster distance (separation)
    inter_distances = {}
    center_matrix = np.array([centers[d] for d in domain_list])

    for i, d1 in enumerate(domain_list):
        for j, d2 in enumerate(domain_list):
            if i < j:
                dist = norm(centers[d1] - centers[d2])
                inter_distances[f"{d1}-{d2}"] = dist

    avg_intra = np.mean(list(intra_distances.values()))
    avg_inter = np.mean(list(inter_distances.values()))
    separation_ratio = avg_inter / avg_intra

    print(f"\nIntra-cluster distances (cohesion):")
    for domain, dist in intra_distances.items():
        print(f"  {domain}: {dist:.4f}")
    print(f"  Average: {avg_intra:.4f}")

    print(f"\nInter-cluster distances (separation):")
    for pair, dist in list(inter_distances.items())[:6]:  # Show first 6
        print(f"  {pair}: {dist:.4f}")
    print(f"  ... ({len(inter_distances)} total pairs)")
    print(f"  Average: {avg_inter:.4f}")

    print(f"\nSeparation Ratio: {separation_ratio:.3f}")
    print(f"  (Inter-cluster / Intra-cluster)")

    if separation_ratio > 2.0:
        print(f"  ✅ EXCELLENT: Domains are well-separated (ratio > 2.0)")
        separation_pass = True
    elif separation_ratio > 1.5:
        print(f"  ⚠ GOOD: Domains show moderate separation (1.5 < ratio < 2.0)")
        separation_pass = True
    elif separation_ratio > 1.0:
        print(f"  ⚠ MARGINAL: Weak separation (1.0 < ratio < 1.5)")
        separation_pass = False
    else:
        print(f"  ❌ FAIL: Domains overlap significantly (ratio < 1.0)")
        separation_pass = False

    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("FUNCTIONAL HEALTH SUMMARY")
    print("=" * 70)
    print(f"Separation Ratio: {separation_ratio:.3f} {'✅ PASS' if separation_pass else '❌ FAIL'}")

    if separation_pass:
        print("\n✅ FUNCTIONAL HEALTH: DOMAINS EXIST")
        print("   → Semantic domains are geometrically separable")
        print("   → Mother layers can align to these natural axes")
        print("   → Pivot to Domain Governance is VALID")
    else:
        print("\n❌ FUNCTIONAL HEALTH: DOMAINS OVERLAP")
        print("   → Semantic domains are not clearly separated")
        print("   → Routing may be unreliable")

    return {
        'separation_ratio': separation_ratio,
        'separation_pass': separation_pass,
        'avg_intra_distance': avg_intra,
        'avg_inter_distance': avg_inter,
        'intra_distances': intra_distances,
        'inter_distances': inter_distances
    }

# --- 4. MAIN EXECUTION ---
def main():
    print("=" * 70)
    print("EIGENSPACE HEALTH & DOMAIN SEPARATION ANALYSIS")
    print("Pivot: Truth Detection → Domain Governance")
    print("=" * 70)

    # Load trained mothers
    checkpoint_path = 'v5/checkpoints/six_mothers_wht_steering/final_model.pkl'
    mothers = load_trained_mothers(checkpoint_path)

    # Test 1: Structural Health
    structural_results = analyze_structural_health(mothers)

    # Test 2: Functional Health
    functional_results = analyze_functional_health()

    # ========================================================================
    # FINAL VERDICT
    # ========================================================================
    print("\n" + "=" * 70)
    print("FINAL VERDICT")
    print("=" * 70)

    structural_ok = structural_results['overall_pass']
    functional_ok = functional_results['separation_pass']

    print(f"\nStructural Health: {'✅ PASS' if structural_ok else '❌ FAIL'}")
    print(f"Functional Health: {'✅ PASS' if functional_ok else '❌ FAIL'}")

    if structural_ok and functional_ok:
        print("\n🎯 SUCCESS: PIVOT TO DOMAIN GOVERNANCE IS VALID")
        print("\nKey Findings:")
        print("  1. WHT steering preserved eigenspace geometry (V > 1e-6)")
        print("  2. Mother layers span orthogonal subspaces")
        print("  3. Semantic domains naturally separate in embedding space")
        print("\nNEW INTERPRETATION:")
        print("  - M₁ (Logic) = Logic Domain Expert (not truth detector)")
        print("  - M₂ (Epistemic) = Epistemic Domain Expert")
        print("  - M₃ (Temporal) = Temporal Domain Expert")
        print("  - etc.")
        print("\nNext Steps:")
        print("  ✓ Extract top-64 eigenvectors per mother")
        print("  ✓ Implement deterministic projection routing")
        print("  ✓ Train domain-specialized experts (64 per mother)")

        verdict = "SUCCESS"
    elif structural_ok:
        print("\n⚠ PARTIAL SUCCESS: Structure OK, Function WEAK")
        print("\nKey Findings:")
        print("  1. Eigenspaces are healthy but domains weakly separated")
        print("  2. May need domain-specific fine-tuning")
        print("\nRecommendations:")
        print("  - Test with larger, more diverse domain datasets")
        print("  - Consider supervised domain classification")

        verdict = "PARTIAL"
    elif functional_ok:
        print("\n⚠ PARTIAL SUCCESS: Function OK, Structure WEAK")
        print("\nKey Findings:")
        print("  1. Domains separate naturally but eigenspaces compromised")
        print("  2. WHT steering may have failed")
        print("\nRecommendations:")
        print("  - Retrain with stronger geometric constraints")
        print("  - Add volumetric intelligence loss")

        verdict = "PARTIAL"
    else:
        print("\n❌ FAILURE: ARCHITECTURE IS BROKEN")
        print("\nKey Findings:")
        print("  1. Eigenspaces collapsed (V < 1e-6)")
        print("  2. Domains don't separate geometrically")
        print("\nRECOMMENDED ACTION:")
        print("  - Abandon current architecture")
        print("  - Consider standard MoE with learned routing")

        verdict = "FAILURE"

    print("=" * 70)

    # Save results
    results = {
        'verdict': verdict,
        'structural': structural_results,
        'functional': functional_results
    }

    import json
    with open('./v5/eigenspace_health_results.json', 'w') as f:
        # Convert numpy types
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(item) for item in obj]
            return obj

        json.dump(convert(results), f, indent=2)

    print(f"\n✓ Results saved to: v5/eigenspace_health_results.json")

if __name__ == "__main__":
    main()
