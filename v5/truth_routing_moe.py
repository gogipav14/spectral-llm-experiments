"""
Truth-Based Mixture of Experts using Learned Eigenvector Routing

This demonstrates how to use the extracted eigenvectors from the 6-mother model
as routing directions for a truth-based expert system.

The routing works by:
1. Projecting input vectors onto the learned eigenvector directions
2. Computing scores for each expert based on projection magnitudes
3. Using these scores for soft routing (weighted mixture) or hard routing (top-k)
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import pickle
import numpy as np
from pathlib import Path
from typing import Tuple


class TruthBasedRouter(nn.Module):
    """
    Router that uses learned eigenvector directions to assign inputs to experts.

    Each expert specializes in one of the 6 cognitive dimensions:
    - Logic, Epistemic, Temporal, Causal, Domain, Ethics

    The routing is based on which eigenvector directions the input aligns with most strongly.
    """
    n_experts: int = 6
    temperature: float = 1.0  # For softmax routing
    top_k: int = 2  # Number of experts to route to

    @staticmethod
    def load_routing_matrices():
        """Load and preprocess routing matrices."""
        routing_matrix = np.load('routing_artifacts/routing_matrix.npy')  # (768, 384)
        routing_labels = np.load('routing_artifacts/routing_labels.npy')  # (384,)

        # Precompute routing matrices for each expert
        expert_routing_matrices = []
        for expert_id in range(6):
            mask = routing_labels == expert_id
            expert_dirs = routing_matrix[:, mask]
            expert_routing_matrices.append(jnp.array(expert_dirs))

        return expert_routing_matrices

    def compute_routing_scores(self, x, expert_routing_matrices):
        """
        Compute routing scores based on projection onto eigenvector directions.

        Args:
            x: (batch, dim) input vectors
            expert_routing_matrices: List of routing matrices for each expert

        Returns:
            scores: (batch, n_experts) routing scores
        """
        batch_size = x.shape[0]
        scores = []

        for expert_dirs in expert_routing_matrices:
            # Project input onto this expert's eigenvector directions
            # (batch, dim) @ (dim, n_dirs) = (batch, n_dirs)
            projections = x @ expert_dirs

            # Sum of absolute projection magnitudes
            # (batch, n_dirs) -> (batch,)
            expert_score = jnp.sum(jnp.abs(projections), axis=1)
            scores.append(expert_score)

        # Stack into (batch, n_experts)
        scores = jnp.stack(scores, axis=1)

        return scores

    def soft_routing(self, scores):
        """
        Soft routing: All experts contribute, weighted by softmax scores.

        Args:
            scores: (batch, n_experts) routing scores

        Returns:
            weights: (batch, n_experts) normalized routing weights
        """
        # Apply temperature scaling and softmax
        logits = scores / self.temperature
        weights = jax.nn.softmax(logits, axis=-1)

        return weights

    def top_k_routing(self, scores):
        """
        Top-k routing: Only top-k experts are activated.

        Args:
            scores: (batch, n_experts) routing scores

        Returns:
            weights: (batch, n_experts) routing weights (sparse)
            indices: (batch, top_k) indices of selected experts
        """
        # Get top-k expert indices
        # (batch, n_experts) -> (batch, top_k)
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

    def __call__(self, x, mode='soft'):
        """
        Route inputs to experts.

        Args:
            x: (batch, dim) input vectors
            mode: 'soft' for soft routing, 'topk' for top-k routing

        Returns:
            weights: (batch, n_experts) routing weights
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


class TruthRoutedMoE(nn.Module):
    """
    Mixture of Experts with Truth-Based Routing.

    Uses learned eigenvector directions from the 6-mother model
    to route inputs to specialized experts.
    """
    n_experts: int = 6
    hidden_dim: int = 3072
    output_dim: int = 768
    routing_mode: str = 'soft'  # 'soft' or 'topk'
    top_k: int = 2
    temperature: float = 1.0

    def setup(self):
        # Router
        self.router = TruthBasedRouter(
            n_experts=self.n_experts,
            top_k=self.top_k,
            temperature=self.temperature
        )

        # Experts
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
        Forward pass through MoE layer.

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
        # (batch, n_experts, 1) * (batch, n_experts, output_dim)
        routing_weights_expanded = routing_weights[:, :, None]
        mixed_output = jnp.sum(expert_outputs * routing_weights_expanded, axis=1)

        # Add routing information to aux
        aux['routing_weights'] = routing_weights
        aux['expert_usage'] = jnp.mean(routing_weights, axis=0)  # Average usage per expert

        return mixed_output, aux


def demonstrate_routing():
    """Demonstrate the truth-based routing system."""
    print("="*70)
    print("TRUTH-BASED ROUTING DEMONSTRATION")
    print("="*70)

    # Check if routing artifacts exist
    routing_matrix_path = Path('routing_artifacts/routing_matrix.npy')
    if not routing_matrix_path.exists():
        print("\n✗ Routing artifacts not found!")
        print("  Please run extract_routing_eigenvectors.py first")
        return

    # Initialize model
    print("\nInitializing Truth-Routed MoE...")
    model = TruthRoutedMoE(
        n_experts=6,
        hidden_dim=3072,
        output_dim=768,
        routing_mode='topk',
        top_k=2,
        temperature=0.5
    )

    # Initialize parameters
    key = jax.random.PRNGKey(0)
    dummy_input = jnp.ones((4, 768))

    params = model.init(key, dummy_input)
    print("\n✓ Model initialized")

    # Test with random inputs
    print("\n" + "="*70)
    print("TESTING ROUTING")
    print("="*70)

    test_key = jax.random.PRNGKey(42)
    test_inputs = jax.random.normal(test_key, (8, 768))

    output, aux = model.apply(params, test_inputs)

    print(f"\nInput shape: {test_inputs.shape}")
    print(f"Output shape: {output.shape}")
    print(f"\nRouting mode: {aux['routing_mode']}")

    if 'top_k_indices' in aux:
        print(f"\nTop-{model.top_k} expert assignments:")
        expert_names = ['Logic', 'Epistemic', 'Temporal', 'Causal', 'Domain', 'Ethics']
        for i in range(min(3, test_inputs.shape[0])):
            experts = aux['top_k_indices'][i]
            weights = aux['routing_weights'][i]
            print(f"\n  Input {i}:")
            for j, expert_id in enumerate(experts):
                weight = weights[expert_id]
                print(f"    Expert {expert_id} ({expert_names[expert_id]}): {weight:.4f}")

    print(f"\nExpert usage (average across batch):")
    expert_names = ['Logic', 'Epistemic', 'Temporal', 'Causal', 'Domain', 'Ethics']
    for i, usage in enumerate(aux['expert_usage']):
        print(f"  {expert_names[i]}: {usage:.4f} ({usage*100:.1f}%)")

    print("\n" + "="*70)
    print("DEMONSTRATION COMPLETE")
    print("="*70)

    print("\nKey Insights:")
    print("  1. Routing is based on learned eigenvector directions from training")
    print("  2. Each expert specializes in a cognitive dimension (Logic, Ethics, etc.)")
    print("  3. Top-k routing ensures sparse expert activation for efficiency")
    print("  4. Routing weights sum to 1.0 across selected experts")
    print("  5. This creates a 'truth vector' routing mechanism based on learned subspaces")


def save_routing_visualization(params, model, n_samples=100):
    """
    Create visualizations of routing behavior.

    Args:
        params: Model parameters
        model: TruthRoutedMoE model
        n_samples: Number of random samples to test
    """
    print("\n" + "="*70)
    print("CREATING ROUTING VISUALIZATIONS")
    print("="*70)

    import matplotlib.pyplot as plt

    # Generate random inputs
    key = jax.random.PRNGKey(123)
    test_inputs = jax.random.normal(key, (n_samples, 768))

    # Get routing decisions
    _, aux = model.apply(params, test_inputs)
    routing_weights = np.array(aux['routing_weights'])

    # Plot routing weight distribution
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    expert_names = ['Logic', 'Epistemic', 'Temporal', 'Causal', 'Domain', 'Ethics']

    for i in range(6):
        axes[i].hist(routing_weights[:, i], bins=30, alpha=0.7, edgecolor='black')
        axes[i].set_xlabel('Routing Weight')
        axes[i].set_ylabel('Frequency')
        axes[i].set_title(f'{expert_names[i]} Expert')
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = Path('outputs') / 'routing_weight_distributions.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved: {output_path}")
    plt.close()

    # Plot expert usage heatmap
    fig, ax = plt.subplots(figsize=(10, 6))

    im = ax.imshow(routing_weights.T, aspect='auto', cmap='viridis')
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Expert')
    ax.set_yticks(range(6))
    ax.set_yticklabels(expert_names)
    ax.set_title(f'Routing Weights Heatmap ({n_samples} samples)')

    plt.colorbar(im, ax=ax, label='Routing Weight')
    plt.tight_layout()

    output_path = Path('outputs') / 'routing_heatmap.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()


if __name__ == "__main__":
    demonstrate_routing()

    print("\n" + "="*70)
    print("USAGE EXAMPLE")
    print("="*70)
    print("""
# In your transformer model:

from truth_routing_moe import TruthRoutedMoE

# Replace standard FFN with truth-routed MoE
class TransformerBlock(nn.Module):
    def __call__(self, x):
        # Self-attention
        attn_out = self.attention(x)
        x = x + attn_out

        # Truth-routed MoE instead of standard FFN
        moe_out, routing_aux = self.moe(x)
        x = x + moe_out

        return x, routing_aux

# Initialize MoE layer
moe = TruthRoutedMoE(
    n_experts=6,
    hidden_dim=3072,
    output_dim=768,
    routing_mode='topk',  # or 'soft'
    top_k=2,
    temperature=0.5
)
    """)
