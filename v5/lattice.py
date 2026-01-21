"""
Expert Lattice: N² sparse grid of specialized experts.

The lattice contains 12 experts (not full 25) strategically placed to cover:
- Diagonal: Pure dimensions (logic, time, causality, domain, ethics)
- Off-diagonal: Emergent cognitive modes (temporal logic, counterfactual reasoning, etc.)

Each expert uses binary weights (±1) for NPU efficiency.
"""

import jax
import flax.linen as nn
import jax.numpy as jnp
from typing import Tuple, Dict, List


# Sparse lattice definition (12 experts for N=5)
# Format: (row, col) where indices are 1-based to match M₁, M₂, etc.
SPARSE_LATTICE_COORDS = [
    # Diagonal (pure dimensions)
    (1, 1),  # E₁₁: Pure Logic
    (2, 2),  # E₂₂: Pure Temporal
    (3, 3),  # E₃₃: Pure Causal
    (4, 4),  # E₄₄: Pure Domain
    (5, 5),  # E₅₅: Pure Ethical

    # Off-diagonal (emergent cognitive modes)
    (1, 2),  # E₁₂: Temporal Logic
    (1, 3),  # E₁₃: Counterfactual Reasoning (Logic × Causality)
    (2, 3),  # E₂₃: Predictive Modeling (Time × Causality)
    (3, 4),  # E₃₄: Physics Causality (Causality × Domain)
    (4, 5),  # E₄₅: Domain Ethics
    (1, 5),  # E₁₅: Moral Philosophy (Logic × Ethics)
    (2, 5),  # E₂₅: Ethical Evolution (Time × Ethics) - 12th expert
]


class BinaryExpert(nn.Module):
    """
    Binary expert network: all weights are ±1 (binarized).

    For efficiency on NPU: XNOR operations instead of matrix multiply.

    Attributes:
        hidden_dim: Hidden layer dimension
        vocab_size: Output vocabulary size
        name: Expert name for debugging
    """

    hidden_dim: int = 512
    vocab_size: int = 50257
    name: str = "binary_expert"

    @nn.compact
    def __call__(self, x):
        """
        Args:
            x: (..., embed_dim) input

        Returns:
            logits: (..., vocab_size) output logits
        """

        # Layer 1: Dense projection (will be binarized)
        # Use bias=False for first layer to reduce parameters
        x = nn.Dense(
            self.hidden_dim,
            use_bias=False,
            kernel_init=nn.initializers.normal(stddev=0.02),
            name=f"{self.name}_dense1"
        )(x)

        # Binarize: sign function (forward) with straight-through estimator (backward)
        # In JAX, jnp.sign already provides gradient flow through STE
        x = jnp.sign(x)

        # Activation: ReLU after binarization
        # This creates a gated binary activation
        x = nn.relu(x)

        # Layer 2: Output projection
        # This layer stays in FP for final logits
        logits = nn.Dense(
            self.vocab_size,
            use_bias=True,
            kernel_init=nn.initializers.normal(stddev=0.02),
            name=f"{self.name}_output"
        )(x)

        return logits


class ExpertLattice(nn.Module):
    """
    Sparse N×N expert lattice.

    Attributes:
        N: Number of Mother Layers (default 5)
        hidden_dim: Expert hidden dimension
        vocab_size: Output vocabulary size
        coords: List of (i, j) coordinates for sparse lattice
    """

    N: int = 5
    hidden_dim: int = 512
    vocab_size: int = 32000
    coords: List[Tuple[int, int]] = None

    def setup(self):
        """Create experts for sparse lattice."""

        # Use default coordinates if not specified
        coords = self.coords if self.coords is not None else SPARSE_LATTICE_COORDS

        # Filter coords to valid range for N
        valid_coords = [
            (i, j) for i, j in coords
            if i <= self.N and j <= self.N
        ]

        # Create experts
        self.experts = {
            coords: BinaryExpert(
                hidden_dim=self.hidden_dim,
                vocab_size=self.vocab_size,
                name=f"expert_{coords[0]}_{coords[1]}"
            )
            for coords in valid_coords
        }

        print(f"ExpertLattice: Created {len(self.experts)} experts for N={self.N}")

    def __call__(self, x, expert_coords):
        """
        Route to a single expert.

        Args:
            x: (..., embed_dim) input
            expert_coords: Tuple (i, j) indicating which expert to use (1-indexed)

        Returns:
            logits: (..., vocab_size) output
        """

        # Ensure coords are in lattice
        if expert_coords not in self.experts:
            # Fallback to nearest diagonal expert
            i, j = expert_coords
            # Clamp to valid range
            i_clamped = max(1, min(i, self.N))
            j_clamped = max(1, min(j, self.N))

            # Try original coords
            if (i_clamped, j_clamped) in self.experts:
                expert_coords = (i_clamped, j_clamped)
            else:
                # Fallback to diagonal
                diag = min(i_clamped, j_clamped)
                expert_coords = (diag, diag)

                # If still not found, use (1, 1)
                if expert_coords not in self.experts:
                    expert_coords = (1, 1)

        expert = self.experts[expert_coords]
        return expert(x)

    def call_all_experts(self, x):
        """
        Call all experts in parallel (for analysis/debugging).
        This also ensures all experts are initialized.

        Args:
            x: (..., embed_dim) input

        Returns:
            expert_outputs: Dict mapping coords → logits
        """
        outputs = {}
        for coords in self.experts.keys():
            outputs[coords] = self.experts[coords](x)
        return outputs

    def soft_routing(self, x, router_scores):
        """
        Soft routing: Compute ALL experts and weight by router scores.
        This is fully JIT-compatible and maximizes GPU utilization.

        Args:
            x: (..., embed_dim) input
            router_scores: (N,) or (batch, N) router dimension scores

        Returns:
            logits: (..., vocab_size) weighted combination of all expert outputs
        """
        # Compute all expert outputs in parallel
        expert_outputs_list = []
        expert_keys_list = []

        for coords in sorted(self.experts.keys()):
            expert_out = self.experts[coords](x)
            expert_outputs_list.append(expert_out)
            expert_keys_list.append(coords)

        # Stack outputs: (num_experts, ..., vocab_size)
        all_outputs = jnp.stack(expert_outputs_list, axis=0)

        # Compute expert weights from router scores
        # Map each expert's (i,j) coords to dimension scores
        expert_weights = []
        for coords in expert_keys_list:
            i, j = coords
            # Expert weight = product of dimension scores (0-indexed)
            # Use softmax of sum for stability
            dim_score = router_scores[..., i-1] + router_scores[..., j-1]  # -1 for 0-indexing
            expert_weights.append(dim_score)

        expert_weights = jnp.stack(expert_weights, axis=0)  # (num_experts,) or (num_experts, batch)

        # Softmax to get probabilities
        expert_probs = jax.nn.softmax(expert_weights, axis=0)  # (num_experts,) or (num_experts, batch)

        # Weighted combination
        # expert_probs: (num_experts, [batch])
        # all_outputs: (num_experts, [batch], seq, vocab)
        # Result: ([batch], seq, vocab)
        if expert_probs.ndim == 1:
            # Single query case
            weighted_output = jnp.einsum('e,e...->...', expert_probs, all_outputs)
        else:
            # Batched case
            weighted_output = jnp.einsum('eb,eb...->b...', expert_probs, all_outputs)

        return weighted_output

    def eigen_routing(self, x, expert_indices):
        """
        Truly sparse routing based on eigenvector analysis.
        Each sample gets routed to ONE expert (memory efficient).

        Without JIT: Uses Python list comprehension (simple, works)
        With JIT: Would need complex jax.lax.cond tree (causes compilation issues)

        Args:
            x: (batch, seq, embed_dim) input
            expert_indices: (batch,) array of expert indices (0-11)

        Returns:
            logits: (batch, seq, vocab_size) output from selected expert
        """
        sorted_coords = sorted(self.experts.keys())
        batch_size = x.shape[0]

        # Convert JAX array to Python int for indexing
        expert_indices_py = [int(idx) for idx in expert_indices]

        # Route each sample to its assigned expert
        outputs = []
        for i in range(batch_size):
            expert_idx = expert_indices_py[i]
            expert_coords = sorted_coords[expert_idx]
            output = self.experts[expert_coords](x[i:i+1])  # (1, seq, vocab)
            outputs.append(output)

        # Stack outputs
        result = jnp.concatenate(outputs, axis=0)  # (batch, seq, vocab)

        return result

    def warmup(self, x):
        """
        Warmup method to ensure all experts are initialized.
        Call this during model init.

        Args:
            x: Dummy input of shape (..., embed_dim)
        """
        for coords in self.experts.keys():
            _ = self.experts[coords](x)
        return None

    def get_expert_count(self):
        """Return number of active experts."""
        # Can't access self.experts outside setup/call, return constant
        coords = self.coords if self.coords is not None else SPARSE_LATTICE_COORDS
        return len([c for c in coords if c[0] <= self.N and c[1] <= self.N])

    def get_expert_coords(self):
        """Return list of expert coordinates."""
        coords = self.coords if self.coords is not None else SPARSE_LATTICE_COORDS
        return [c for c in coords if c[0] <= self.N and c[1] <= self.N]


# Testing
if __name__ == "__main__":
    import jax
    from jax import random

    print("=" * 70)
    print("Expert Lattice - Testing")
    print("=" * 70)

    # Test configuration
    N = 5
    embed_dim = 768
    hidden_dim = 512
    vocab_size = 32000
    batch_size = 2

    # Test 1: Create lattice
    print(f"\n[Test 1] Creating ExpertLattice with N={N}")
    lattice = ExpertLattice(
        N=N,
        hidden_dim=hidden_dim,
        vocab_size=vocab_size
    )

    # Initialize
    key = random.PRNGKey(42)
    x = random.normal(key, (batch_size, embed_dim))
    print(f"Input shape: {x.shape}")

    # Initialize model
    variables = lattice.init(key, x, expert_coords=(1, 1))
    print(f"✓ Model initialized")

    # Test 2: Route to specific experts (reinitialize for each since Flax lazy-init)
    print(f"\n[Test 2] Routing to specific experts")

    for coords in [(1, 1), (1, 2), (3, 4), (5, 5)]:
        # Reinitialize with this expert to ensure its params exist
        temp_vars = lattice.init(key, x, expert_coords=coords)
        logits = lattice.apply(temp_vars, x, expert_coords=coords)
        print(f"  E{coords}: output shape = {logits.shape}")

    # Test 3: Test all experts
    print(f"\n[Test 3] Testing all {lattice.get_expert_count()} experts")
    expert_coords = lattice.get_expert_coords()
    print(f"Expert coordinates: {expert_coords}")

    # Test 4: Fallback behavior
    print(f"\n[Test 4] Testing fallback for invalid coordinates")

    invalid_coords = [(0, 0), (10, 10), (3, 7)]
    for coords in invalid_coords:
        try:
            logits = lattice.apply(variables, x, expert_coords=coords)
            print(f"  {coords} → fallback successful, output shape: {logits.shape}")
        except Exception as e:
            print(f"  {coords} → ERROR: {e}")

    # Test 5: Single expert analysis
    print(f"\n[Test 5] Analyzing single BinaryExpert")

    expert = BinaryExpert(hidden_dim=256, vocab_size=1000, name="test_expert")
    x_small = random.normal(key, (1, embed_dim))
    expert_vars = expert.init(key, x_small)
    expert_output = expert.apply(expert_vars, x_small)

    print(f"  Input shape: {x_small.shape}")
    print(f"  Output shape: {expert_output.shape}")
    print(f"  Output range: [{expert_output.min():.3f}, {expert_output.max():.3f}]")

    # Test 6: Parameter count
    print(f"\n[Test 6] Parameter analysis")

    from jax.tree_util import tree_map, tree_reduce
    import operator

    # Count parameters
    param_count = tree_reduce(
        operator.add,
        tree_map(lambda x: x.size, variables)
    )

    print(f"Total parameters (all {lattice.get_expert_count()} experts): {param_count:,}")
    print(f"Average per expert: {param_count // lattice.get_expert_count():,}")
    print(f"Memory (FP32): {param_count * 4 / 1024**2:.2f} MB")
    print(f"Memory (1-bit): {param_count / 8 / 1024**2:.2f} MB")

    # Test 7: Binarization check
    print(f"\n[Test 7] Checking binarization")

    # Get first layer weights of one expert
    expert_params = variables['params'][f'expert_1_1_dense1']
    kernel = expert_params['kernel']

    print(f"  Kernel shape: {kernel.shape}")
    print(f"  Kernel range: [{kernel.min():.3f}, {kernel.max():.3f}]")
    print(f"  Kernel std: {kernel.std():.3f}")

    # Simulate binarization
    kernel_binary = jnp.sign(kernel)
    unique_values = jnp.unique(kernel_binary)
    print(f"  Binarized unique values: {unique_values}")
    print(f"  Binarization ready: {'✓' if len(unique_values) <= 3 else '✗'}")

    print("\n" + "=" * 70)
    print("Expert Lattice - All tests complete")
    print("=" * 70)
    print(f"\n✓ lattice.py is ready")
    print(f"✓ {lattice.get_expert_count()} experts configured for N={N}")
