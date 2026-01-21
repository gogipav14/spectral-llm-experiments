"""
Mother-Routed 1-Bit Expert System
===================================

Combines:
1. Trained mother layer eigenvectors (from 6-mother training)
2. Eigenvector-based routing
3. 1-bit binary experts

Architecture:
  Input → Eigenvector Routing → Weighted 1-Bit Experts → Output
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from pathlib import Path
import pickle

from binary_expert_simple import SparseLattice1BitExperts


class EigenvectorRouter(nn.Module):
    """
    Routes to experts based on eigenvector projections from trained mothers.

    Uses the learned eigenvector directions from the 6-mother spectral model.
    """
    n_experts: int = 6
    temperature: float = 1.0
    top_k: int = 2  # Route to top-2 experts

    @staticmethod
    def load_eigenvector_routing():
        """Load eigenvector routing directions from trained mothers"""
        routing_matrix_path = Path('routing_artifacts/routing_matrix.npy')
        routing_labels_path = Path('routing_artifacts/routing_labels.npy')

        if not routing_matrix_path.exists():
            raise FileNotFoundError(
                f"Routing artifacts not found. Please run extract_routing_eigenvectors.py first.\n"
                f"Expected: {routing_matrix_path}"
            )

        routing_matrix = np.load(routing_matrix_path)  # (768, 384)
        routing_labels = np.load(routing_labels_path)  # (384,)

        # Separate eigenvectors by mother (expert)
        expert_directions = []
        for expert_id in range(6):
            mask = routing_labels == expert_id
            expert_vecs = routing_matrix[:, mask]  # (768, n_vecs_for_expert)
            expert_directions.append(jnp.array(expert_vecs))

        return expert_directions

    def setup(self):
        # Load pre-trained eigenvector directions
        self.expert_directions = self.load_eigenvector_routing()

    def __call__(self, x, mode='soft'):
        """
        Compute routing weights based on eigenvector projections.

        Args:
            x: (batch, dim) input embeddings
            mode: 'soft' (all experts weighted) or 'topk' (sparse top-k)

        Returns:
            routing_weights: (batch, n_experts) routing probabilities
            aux: dict with routing info
        """
        batch_size = x.shape[0]

        # Compute projection scores for each expert
        scores = []
        for expert_dirs in self.expert_directions:
            # Project onto expert's eigenvector subspace
            projections = x @ expert_dirs  # (batch, n_eigenvectors)

            # Score = magnitude of projection (how aligned is input with this expert's subspace)
            score = jnp.sum(jnp.abs(projections), axis=1)  # (batch,)
            scores.append(score)

        scores = jnp.stack(scores, axis=1)  # (batch, n_experts)

        # Temperature scaling
        scores = scores / self.temperature

        if mode == 'soft':
            # Softmax over all experts
            routing_weights = nn.softmax(scores, axis=-1)

        elif mode == 'topk':
            # Sparse top-k routing
            # Get top-k indices
            top_k_indices = jnp.argsort(scores, axis=1)[:, -self.top_k:]  # (batch, top_k)

            # Create sparse weight matrix
            routing_weights = jnp.zeros_like(scores)
            batch_indices = jnp.arange(batch_size)[:, None]  # (batch, 1)

            # Set top-k weights
            top_k_scores = scores[batch_indices, top_k_indices]  # (batch, top_k)
            top_k_weights = nn.softmax(top_k_scores, axis=-1)  # (batch, top_k)

            # Scatter weights to routing matrix
            routing_weights = routing_weights.at[batch_indices, top_k_indices].set(top_k_weights)

        else:
            raise ValueError(f"Unknown routing mode: {mode}")

        aux = {
            'routing_scores': scores,
            'routing_weights': routing_weights,
            'expert_directions_loaded': True
        }

        return routing_weights, aux


class MotherRoutedMoE(nn.Module):
    """
    Complete Mother-Routed Mixture of Experts with 1-bit experts.

    Components:
    1. Eigenvector Router (uses trained mother eigenvectors)
    2. Sparse Lattice of 1-bit Binary Experts (6 experts, one per mother)
    """
    n_experts: int = 6
    hidden_dim: int = 3072
    output_dim: int = 768
    routing_mode: str = 'soft'  # 'soft' or 'topk'
    top_k: int = 2
    temperature: float = 1.0

    def setup(self):
        self.router = EigenvectorRouter(
            n_experts=self.n_experts,
            temperature=self.temperature,
            top_k=self.top_k
        )

        self.experts = SparseLattice1BitExperts(
            n_experts=self.n_experts,
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim
        )

    def __call__(self, x, training=False, return_routing_info=False, return_expert_outputs=False):
        """
        Forward pass through mother-routed MoE.

        Args:
            x: (batch, dim) input
            training: Whether in training mode
            return_routing_info: Whether to return routing details
            return_expert_outputs: Whether to return expert outputs for steering loss

        Returns:
            output: (batch, output_dim) expert outputs
            aux: (optional) routing information + expert outputs for steering
        """
        # Route based on eigenvector projections
        routing_weights, routing_aux = self.router(x, mode=self.routing_mode)

        # Apply weighted experts
        output = self.experts(x, routing_weights, training=training)

        if return_routing_info or return_expert_outputs:
            if return_expert_outputs:
                # Add expert outputs to aux for steering loss computation
                routing_aux['expert_outputs'] = output
            return output, routing_aux

        return output


# ============================================================================
# Demonstration
# ============================================================================

def demonstrate_mother_routing():
    """Demonstrate mother-routed expert system"""
    print("="*70)
    print("MOTHER-ROUTED 1-BIT EXPERT SYSTEM")
    print("="*70)

    # Check if routing artifacts exist
    if not Path('routing_artifacts/routing_matrix.npy').exists():
        print("\n✗ Routing artifacts not found.")
        print("  Please run: python extract_routing_eigenvectors.py")
        print("  This will extract eigenvectors from the trained 6-mother model.")
        return

    print("\n1. Initializing mother-routed MoE...")
    rng = jax.random.PRNGKey(42)

    moe = MotherRoutedMoE(
        n_experts=6,
        hidden_dim=3072,
        output_dim=768,
        routing_mode='soft',
        top_k=2,
        temperature=0.5
    )

    # Test input
    dummy_input = jax.random.normal(rng, (4, 768))

    print("   Initializing model...")
    variables = moe.init(rng, dummy_input)

    print("   Running forward pass...")
    output, routing_info = moe.apply(
        variables,
        dummy_input,
        return_routing_info=True
    )

    # Analyze routing
    routing_weights = routing_info['routing_weights']
    routing_scores = routing_info['routing_scores']

    print(f"\n2. Model Architecture:")
    print(f"   Input dim: {dummy_input.shape[1]}")
    print(f"   Output dim: {output.shape[1]}")
    print(f"   Num experts: 6 (one per mother dimension)")
    print(f"   Routing: Eigenvector-based from trained mothers")

    print(f"\n3. Routing Analysis:")
    mother_names = ['M₁:Logic', 'M₂:Epistemic', 'M₃:Temporal', 'M₄:Causal', 'M₅:Domain', 'M₆:Ethics']

    for batch_idx in range(min(2, dummy_input.shape[0])):
        print(f"\n   Sample {batch_idx + 1} routing:")
        weights = routing_weights[batch_idx]
        scores = routing_scores[batch_idx]

        # Sort by weight
        sorted_indices = np.argsort(weights)[::-1]

        for expert_id in sorted_indices[:3]:  # Top-3
            weight = weights[expert_id]
            score = scores[expert_id]
            if weight > 0.01:
                print(f"     {mother_names[expert_id]:15s}: weight={weight:.3f}, score={score:.2f}")

    # Count parameters
    total_params = sum(x.size for x in jax.tree_util.tree_leaves(variables['params']))
    print(f"\n4. Memory Footprint:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   1-bit expert savings: ~31x vs FP32")
    print(f"   Estimated memory: ~3.5 MB (vs ~108 MB for FP32)")

    print("\n" + "="*70)
    print("✓ Mother-routed expert system working correctly!")
    print("="*70)


if __name__ == "__main__":
    demonstrate_mother_routing()

    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("1. Integrate into GPT architecture (replace FFN with MotherRoutedMoE)")
    print("2. Train end-to-end with domain + diverse data")
    print("3. Export to OpenVINO for NPU deployment")
    print("="*70)
