"""
Truth-Based 6x6 Mixture of Experts (36 Total Experts)

Uses learned eigenvector directions from 6-mother model with 6 sub-experts per dimension.

Structure:
- 6 cognitive dimensions: Logic, Epistemic, Temporal, Causal, Domain, Ethics
- 6 sub-experts per dimension
- Total: 36 orthogonal experts

Routing is based on projection onto learned eigenvector subspaces.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import pickle
import numpy as np
from pathlib import Path
from typing import Tuple


class TruthBasedRouter6x6(nn.Module):
    """
    Router for 36 experts using learned eigenvector directions.

    Each of the 6 cognitive dimensions has 6 sub-experts, allowing
    more fine-grained routing within each dimension.
    """
    n_experts: int = 36
    temperature: float = 1.0
    top_k: int = 4  # Route to top-4 experts (can span multiple dimensions)

    @staticmethod
    def load_routing_matrices():
        """Load pre-computed 6x6 routing matrices."""
        expert_matrices_path = Path('routing_artifacts_6x6/expert_matrices.pkl')

        if not expert_matrices_path.exists():
            raise FileNotFoundError(
                f"6x6 routing artifacts not found at {expert_matrices_path}\n"
                "Please run create_6x6_expert_routing.py first"
            )

        with open(expert_matrices_path, 'rb') as f:
            expert_matrices = pickle.load(f)

        # Convert to JAX arrays
        expert_matrices_jax = [jnp.array(m) for m in expert_matrices]

        return expert_matrices_jax

    def compute_routing_scores(self, x, expert_routing_matrices):
        """
        Compute routing scores for all 36 experts.

        Args:
            x: (batch, dim) input vectors
            expert_routing_matrices: List of 36 expert routing matrices

        Returns:
            scores: (batch, 36) routing scores
        """
        scores = []

        for expert_dirs in expert_routing_matrices:
            # Project input onto this expert's eigenvector directions
            # (batch, dim) @ (dim, n_dirs) = (batch, n_dirs)
            projections = x @ expert_dirs

            # Sum of absolute projection magnitudes
            expert_score = jnp.sum(jnp.abs(projections), axis=1)
            scores.append(expert_score)

        # Stack into (batch, 36)
        scores = jnp.stack(scores, axis=1)

        return scores

    def soft_routing(self, scores):
        """Soft routing: All experts contribute, weighted by softmax."""
        logits = scores / self.temperature
        weights = jax.nn.softmax(logits, axis=-1)
        return weights

    def top_k_routing(self, scores):
        """Top-k routing: Only top-k experts activated."""
        # Get top-k expert indices
        top_k_indices = jnp.argsort(scores, axis=-1)[:, -self.top_k:]

        # Create sparse weight matrix
        batch_size = scores.shape[0]
        weights = jnp.zeros_like(scores)

        # Compute softmax over only top-k experts
        for i in range(batch_size):
            top_scores = scores[i, top_k_indices[i]]
            top_weights = jax.nn.softmax(top_scores / self.temperature)
            weights = weights.at[i, top_k_indices[i]].set(top_weights)

        return weights, top_k_indices

    def hierarchical_routing(self, scores):
        """
        Hierarchical routing: First select mother, then sub-expert.

        This is more structured than pure top-k and respects the 6x6 hierarchy.
        """
        batch_size = scores.shape[0]

        # Reshape to (batch, 6 mothers, 6 sub-experts)
        scores_hierarchical = scores.reshape(batch_size, 6, 6)

        # Aggregate scores by mother (sum across sub-experts)
        mother_scores = jnp.sum(scores_hierarchical, axis=2)  # (batch, 6)

        # Select top-2 mothers
        top_mothers = jnp.argsort(mother_scores, axis=-1)[:, -2:]  # (batch, 2)

        # For each selected mother, select top-2 sub-experts
        weights = jnp.zeros_like(scores)

        for batch_idx in range(batch_size):
            for mother_idx in top_mothers[batch_idx]:
                # Get sub-expert scores for this mother
                start_expert = mother_idx * 6
                end_expert = start_expert + 6
                sub_expert_scores = scores[batch_idx, start_expert:end_expert]

                # Select top-2 sub-experts
                top_sub_experts = jnp.argsort(sub_expert_scores)[-2:]

                # Compute weights for these sub-experts
                sub_weights = jax.nn.softmax(sub_expert_scores[top_sub_experts] / self.temperature)

                # Assign weights
                for j, sub_idx in enumerate(top_sub_experts):
                    expert_idx = start_expert + sub_idx
                    weights = weights.at[batch_idx, expert_idx].set(sub_weights[j])

        # Normalize weights
        weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + 1e-10)

        return weights

    def __call__(self, x, mode='topk'):
        """
        Route inputs to 36 experts.

        Args:
            x: (batch, dim) input vectors
            mode: 'soft', 'topk', or 'hierarchical'

        Returns:
            weights: (batch, 36) routing weights
            aux: Dictionary with auxiliary information
        """
        # Load routing matrices
        expert_routing_matrices = self.load_routing_matrices()

        # Compute routing scores
        scores = self.compute_routing_scores(x, expert_routing_matrices)

        # Route based on mode
        if mode == 'soft':
            weights = self.soft_routing(scores)
            aux = {
                'routing_scores': scores,
                'routing_mode': 'soft'
            }
        elif mode == 'topk':
            weights, top_indices = self.top_k_routing(scores)
            aux = {
                'routing_scores': scores,
                'routing_mode': 'topk',
                'top_k_indices': top_indices
            }
        elif mode == 'hierarchical':
            weights = self.hierarchical_routing(scores)
            aux = {
                'routing_scores': scores,
                'routing_mode': 'hierarchical'
            }
        else:
            raise ValueError(f"Unknown routing mode: {mode}")

        return weights, aux


class ExpertLayer(nn.Module):
    """A simple expert network (feed-forward)."""
    hidden_dim: int = 3072
    output_dim: int = 768

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.gelu(x)
        x = nn.Dense(self.output_dim)(x)
        return x


class TruthRoutedMoE6x6(nn.Module):
    """
    Mixture of 36 Experts with Truth-Based 6x6 Routing.

    Uses learned eigenvector directions from the 6-mother model
    with 6 sub-experts per cognitive dimension.
    """
    n_experts: int = 36
    hidden_dim: int = 3072
    output_dim: int = 768
    routing_mode: str = 'topk'  # 'soft', 'topk', or 'hierarchical'
    top_k: int = 4
    temperature: float = 1.0

    def setup(self):
        # Router
        self.router = TruthBasedRouter6x6(
            n_experts=self.n_experts,
            top_k=self.top_k,
            temperature=self.temperature
        )

        # 36 Experts
        self.experts = [
            ExpertLayer(
                hidden_dim=self.hidden_dim,
                output_dim=self.output_dim,
                name=f'expert_{i}'
            )
            for i in range(self.n_experts)
        ]

    def __call__(self, x, training=False):
        """
        Forward pass through 6x6 MoE layer.

        Args:
            x: (batch, dim) input vectors
            training: Whether in training mode

        Returns:
            output: (batch, output_dim) mixed expert outputs
            aux: Dictionary with routing information
        """
        batch_size = x.shape[0]

        # Get routing weights
        routing_weights, aux = self.router(x, mode=self.routing_mode)

        # Run all experts
        expert_outputs = []
        for expert in self.experts:
            expert_out = expert(x)  # (batch, output_dim)
            expert_outputs.append(expert_out)

        # Stack expert outputs: (batch, n_experts, output_dim)
        expert_outputs = jnp.stack(expert_outputs, axis=1)

        # Mix expert outputs using routing weights
        routing_weights_expanded = routing_weights[:, :, None]
        mixed_output = jnp.sum(expert_outputs * routing_weights_expanded, axis=1)

        # Analyze expert usage by mother
        routing_weights_reshaped = routing_weights.reshape(batch_size, 6, 6)
        mother_usage = jnp.sum(routing_weights_reshaped, axis=2)  # (batch, 6)
        avg_mother_usage = jnp.mean(mother_usage, axis=0)  # (6,)

        # Add routing information to aux
        aux['routing_weights'] = routing_weights
        aux['expert_usage'] = jnp.mean(routing_weights, axis=0)  # Average per expert
        aux['mother_usage'] = avg_mother_usage  # Average per mother

        return mixed_output, aux


def demonstrate_6x6_routing():
    """Demonstrate the 6x6 routing system."""
    print("="*70)
    print("6x6 TRUTH-BASED ROUTING DEMONSTRATION (36 EXPERTS)")
    print("="*70)

    # Check if routing artifacts exist
    artifacts_path = Path('routing_artifacts_6x6/metadata.pkl')
    if not artifacts_path.exists():
        print("\n✗ 6x6 routing artifacts not found!")
        print("  Please run create_6x6_expert_routing.py first")
        return

    # Load expert names
    with open('routing_artifacts_6x6/expert_names.pkl', 'rb') as f:
        expert_names = pickle.load(f)

    print(f"\nLoaded {len(expert_names)} expert names")

    # Initialize model
    print("\nInitializing 6x6 Truth-Routed MoE...")
    model = TruthRoutedMoE6x6(
        n_experts=36,
        hidden_dim=3072,
        output_dim=768,
        routing_mode='topk',
        top_k=4,
        temperature=0.5
    )

    # Initialize parameters
    key = jax.random.PRNGKey(0)
    dummy_input = jnp.ones((4, 768))

    params = model.init(key, dummy_input)
    print("✓ Model initialized")

    # Test with random inputs
    print("\n" + "="*70)
    print("TESTING 36-EXPERT ROUTING")
    print("="*70)

    test_key = jax.random.PRNGKey(42)
    test_inputs = jax.random.normal(test_key, (8, 768))

    output, aux = model.apply(params, test_inputs)

    print(f"\nInput shape: {test_inputs.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Routing mode: {aux['routing_mode']}")

    if 'top_k_indices' in aux:
        print(f"\nTop-{model.top_k} expert assignments (first 3 inputs):")
        for i in range(min(3, test_inputs.shape[0])):
            experts = aux['top_k_indices'][i]
            weights = aux['routing_weights'][i]
            print(f"\n  Input {i}:")
            for expert_id in experts:
                weight = weights[expert_id]
                print(f"    Expert {expert_id:2d} ({expert_names[expert_id]:15s}): {weight:.4f}")

    print(f"\nMother usage (average across batch):")
    mother_names = ['Logic', 'Epistemic', 'Temporal', 'Causal', 'Domain', 'Ethics']
    for i, usage in enumerate(aux['mother_usage']):
        print(f"  {mother_names[i]:12s}: {usage:.4f} ({usage*100:.1f}%)")

    print(f"\nTop 5 most-used individual experts:")
    expert_usage = aux['expert_usage']
    top_experts = np.argsort(expert_usage)[::-1][:5]
    for expert_id in top_experts:
        usage = expert_usage[expert_id]
        print(f"  Expert {expert_id:2d} ({expert_names[expert_id]:15s}): {usage:.4f} ({usage*100:.1f}%)")

    print("\n" + "="*70)
    print("DEMONSTRATION COMPLETE")
    print("="*70)

    print("\nKey Insights:")
    print("  1. 36 experts = 6 cognitive dimensions × 6 sub-experts each")
    print("  2. Finer-grained routing within each cognitive dimension")
    print("  3. Can route across dimensions (e.g., Logic_2 + Ethics_4)")
    print("  4. Hierarchical structure maintained: mother → sub-expert")
    print("  5. Perfect orthogonality within mothers, excellent separation across")


def compare_routing_modes():
    """Compare different routing modes."""
    print("\n" + "="*70)
    print("COMPARING ROUTING MODES")
    print("="*70)

    # Load expert names
    with open('routing_artifacts_6x6/expert_names.pkl', 'rb') as f:
        expert_names = pickle.load(f)

    # Test input
    key = jax.random.PRNGKey(42)
    test_input = jax.random.normal(key, (1, 768))

    modes = ['soft', 'topk', 'hierarchical']

    for mode in modes:
        print(f"\n{mode.upper()} Routing:")

        model = TruthRoutedMoE6x6(
            routing_mode=mode,
            top_k=4,
            temperature=0.5
        )

        params = model.init(jax.random.PRNGKey(0), test_input)
        _, aux = model.apply(params, test_input)

        weights = aux['routing_weights'][0]
        active_experts = np.where(weights > 0.001)[0]

        print(f"  Active experts: {len(active_experts)}")
        print(f"  Top 5 experts:")
        for expert_id in np.argsort(weights)[::-1][:5]:
            if weights[expert_id] > 0.001:
                print(f"    Expert {expert_id:2d} ({expert_names[expert_id]:15s}): {weights[expert_id]:.4f}")


if __name__ == "__main__":
    demonstrate_6x6_routing()
    compare_routing_modes()

    print("\n" + "="*70)
    print("USAGE EXAMPLE")
    print("="*70)
    print("""
# In your transformer model:

from truth_routing_moe_6x6 import TruthRoutedMoE6x6

# Replace standard FFN with 6x6 truth-routed MoE
class TransformerBlock(nn.Module):
    def __call__(self, x):
        # Self-attention
        attn_out = self.attention(x)
        x = x + attn_out

        # 6x6 Truth-routed MoE (36 experts)
        moe_out, routing_aux = self.moe(x)
        x = x + moe_out

        return x, routing_aux

# Initialize 6x6 MoE layer
moe = TruthRoutedMoE6x6(
    n_experts=36,
    hidden_dim=3072,
    output_dim=768,
    routing_mode='hierarchical',  # or 'topk', 'soft'
    top_k=4,
    temperature=0.5
)

# Hierarchical mode:
#   - Selects top-2 mothers (e.g., Logic, Ethics)
#   - Then top-2 sub-experts within each (e.g., Logic_2, Logic_4, Ethics_0, Ethics_3)
#   - Total: 4 experts activated per input
    """)
