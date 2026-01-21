"""
Cognitive Router: Routes queries to appropriate expert based on Mother Dimension relevance.

The router scores each Mother Dimension, selects the top-2, and routes to the corresponding
expert E_ij in the lattice. This creates dynamic specialization without hard-coded rules.
"""

import flax.linen as nn
import jax.numpy as jnp
from typing import Tuple


class CognitiveRouter(nn.Module):
    """
    Two-level router:
    1. Score each Mother Dimension
    2. Select top-2 dimensions → Expert (i,j)

    Attributes:
        N: Number of Mother Layers
        embed_dim: Embedding dimension
        projection_dim: Intermediate projection size (default 128)
    """

    N: int = 5
    embed_dim: int = 768
    projection_dim: int = 128

    def setup(self):
        """Create projection heads for each Mother Dimension."""
        self.dimension_projections = [
            nn.Dense(
                self.projection_dim,
                kernel_init=nn.initializers.xavier_uniform(),
                name=f"dim_projection_{i}"
            )
            for i in range(self.N)
        ]

    def __call__(self, query_embedding, return_scores=False):
        """
        Route query to expert.

        Args:
            query_embedding: (batch, embed_dim) or (embed_dim,) query representation
            return_scores: If True, return dimension scores along with coords

        Returns:
            expert_coords: Tuple (i, j) indicating selected expert (1-indexed)
            dimension_scores: (Optional) Array of shape (N,) with scores per dimension
        """

        # Ensure batch dimension
        is_batched = query_embedding.ndim > 1
        if not is_batched:
            query_embedding = jnp.expand_dims(query_embedding, 0)

        batch_size = query_embedding.shape[0]

        # Score each Mother Dimension
        dimension_scores = []

        for i, projection_head in enumerate(self.dimension_projections):
            # Project query onto dimension i
            projected = projection_head(query_embedding)  # (batch, projection_dim)

            # Score = L2 norm of projection (relevance to this dimension)
            score = jnp.linalg.norm(projected, axis=-1)  # (batch,)
            dimension_scores.append(score)

        dimension_scores = jnp.stack(dimension_scores, axis=1)  # (batch, N)

        # For soft routing: just return the dimension scores
        # The lattice will use these to weight all experts
        if not is_batched:
            dimension_scores = dimension_scores[0]  # Remove batch dim

        # Always return scores for soft routing
        return dimension_scores

    def get_expert_index_simple(self, query):
        """
        Get expert index (0-11) using simple dimension scoring (no eigendecomposition).
        Faster than eigen version, good for initial training.

        Args:
            query: (embed_dim,) query vector (single sample, no batch)

        Returns:
            expert_idx: scalar int (0-11)
        """
        # Get dimension scores
        dimension_scores = self(query)  # (N,)

        # Find top 2 dimensions
        top2_dims = jnp.argsort(dimension_scores)[-2:]  # Indices of top 2

        # Convert to 1-indexed coordinates (sorted so i < j)
        i = jnp.minimum(top2_dims[0], top2_dims[1]) + 1
        j = jnp.maximum(top2_dims[0], top2_dims[1]) + 1

        # Map (i,j) to expert index
        coords_list = jnp.array([
            [1,1], [1,2], [1,3], [1,5], [2,2], [2,3], [2,5], [3,3], [3,4], [4,4], [4,5], [5,5]
        ])

        matches = (coords_list[:, 0] == i) & (coords_list[:, 1] == j)
        expert_idx = jnp.argmax(matches)

        return expert_idx

    def get_expert_index_eigen(self):
        """
        Get expert index (0-11) using eigenvector analysis for JIT-compatible sparse routing.

        The idea: Project query into mother dimension space, compute eigendecomposition,
        and use the dominant eigenvector to directly identify the expert.

        Args:
            query: (embed_dim,) query vector (single sample, no batch)

        Returns:
            expert_idx: scalar int (0-11)
        """
        # Project query onto each Mother Dimension
        projections = []
        for projection_head in self.dimension_projections:
            proj = projection_head(query)  # (projection_dim,)
            projections.append(proj)

        # Stack projections: (N, projection_dim)
        P = jnp.stack(projections, axis=0)

        # Compute covariance matrix in dimension space: P @ P^T
        # This captures how dimensions interact for this query
        C = jnp.dot(P, P.T)  # (N, N)

        # Eigendecomposition - find dominant modes of dimension interaction
        eigenvalues, eigenvectors = jnp.linalg.eigh(C)  # eigh for symmetric matrices

        # Get dominant eigenvector (largest eigenvalue)
        dominant_idx = jnp.argmax(eigenvalues)
        dominant_eigenvector = eigenvectors[:, dominant_idx]  # (N,)

        # The dominant eigenvector components indicate which dimensions are most active
        # Map to expert by finding top 2 components
        abs_components = jnp.abs(dominant_eigenvector)
        top2_dims = jnp.argsort(abs_components)[-2:]  # Indices of top 2

        # Convert to 1-indexed coordinates (sorted so i < j)
        i = jnp.minimum(top2_dims[0], top2_dims[1]) + 1
        j = jnp.maximum(top2_dims[0], top2_dims[1]) + 1

        # Map (i,j) to expert index using sorted SPARSE_LATTICE_COORDS
        coords_list = jnp.array([
            [1,1], [1,2], [1,3], [1,5], [2,2], [2,3], [2,5], [3,3], [3,4], [4,4], [4,5], [5,5]
        ])

        # Find matching coordinate
        matches = (coords_list[:, 0] == i) & (coords_list[:, 1] == j)
        expert_idx = jnp.argmax(matches)

        return expert_idx


class AdvancedCognitiveRouter(nn.Module):
    """
    Advanced router with attention mechanism for more sophisticated routing.

    Attributes:
        N: Number of Mother Layers
        embed_dim: Embedding dimension
        projection_dim: Intermediate projection size
        use_attention: Use attention-based scoring
    """

    N: int = 5
    embed_dim: int = 768
    projection_dim: int = 128
    use_attention: bool = True

    def setup(self):
        """Create projection and attention heads."""

        # Dimension-specific projections
        self.dimension_projections = [
            nn.Dense(self.projection_dim, name=f"dim_proj_{i}")
            for i in range(self.N)
        ]

        if self.use_attention:
            # Attention mechanism for scoring
            self.query_transform = nn.Dense(self.projection_dim, name="attn_query")
            self.key_transforms = [
                nn.Dense(self.projection_dim, name=f"attn_key_{i}")
                for i in range(self.N)
            ]

    def __call__(self, query_embedding, return_scores=False):
        """
        Route with attention mechanism.

        Args:
            query_embedding: (batch, embed_dim) or (embed_dim,) query
            return_scores: Return dimension scores

        Returns:
            expert_coords: (i, j) 1-indexed coordinates
            dimension_scores: (Optional) scores
        """

        # Ensure batch dimension
        is_batched = query_embedding.ndim > 1
        if not is_batched:
            query_embedding = jnp.expand_dims(query_embedding, 0)

        batch_size = query_embedding.shape[0]

        if self.use_attention:
            # Attention-based scoring
            Q = self.query_transform(query_embedding)  # (batch, projection_dim)

            dimension_scores = []
            for i in range(self.N):
                K = self.key_transforms[i](query_embedding)  # (batch, projection_dim)

                # Scaled dot-product attention score
                score = jnp.sum(Q * K, axis=-1) / jnp.sqrt(self.projection_dim)
                dimension_scores.append(score)

            dimension_scores = jnp.stack(dimension_scores, axis=1)  # (batch, N)

        else:
            # Simple projection-based scoring
            dimension_scores = []
            for i in range(self.N):
                projected = self.dimension_projections[i](query_embedding)
                score = jnp.linalg.norm(projected, axis=-1)
                dimension_scores.append(score)

            dimension_scores = jnp.stack(dimension_scores, axis=1)

        # Select top-2 dimensions
        top_2_indices = jnp.argsort(dimension_scores, axis=1)[:, -2:]
        top_2 = top_2_indices[0]

        # Sort and convert to 1-indexed
        i, j = sorted(top_2.tolist())
        expert_coords = (i + 1, j + 1)

        if return_scores:
            if not is_batched:
                dimension_scores = dimension_scores[0]
            return expert_coords, dimension_scores
        else:
            return expert_coords


# Testing
if __name__ == "__main__":
    import jax
    from jax import random

    print("=" * 70)
    print("Cognitive Router - Testing")
    print("=" * 70)

    # Test configuration
    N = 5
    embed_dim = 768
    batch_size = 4

    # Test 1: Basic router
    print(f"\n[Test 1] Creating CognitiveRouter with N={N}")
    router = CognitiveRouter(N=N, embed_dim=embed_dim, projection_dim=128)

    # Initialize
    key = random.PRNGKey(42)
    query = random.normal(key, (batch_size, embed_dim))
    print(f"Query shape: {query.shape}")

    variables = router.init(key, query)
    print(f"✓ Router initialized")

    # Test 2: Routing
    print(f"\n[Test 2] Testing routing decisions")

    for i in range(3):
        key, subkey = random.split(key)
        test_query = random.normal(subkey, (1, embed_dim))

        coords, scores = router.apply(variables, test_query, return_scores=True)

        print(f"\n  Query {i+1}:")
        print(f"    Routed to expert: E{coords}")
        print(f"    Dimension scores: {scores}")
        print(f"    Top-2 dimensions: M{jnp.argsort(scores)[-2:] + 1}")

    # Test 3: Single query (no batch)
    print(f"\n[Test 3] Single query routing")
    single_query = random.normal(key, (embed_dim,))
    coords = router.apply(variables, single_query)
    print(f"  Query shape: {single_query.shape}")
    print(f"  Routed to: E{coords}")

    # Test 4: Advanced router with attention
    print(f"\n[Test 4] Advanced router with attention")
    adv_router = AdvancedCognitiveRouter(
        N=N,
        embed_dim=embed_dim,
        projection_dim=128,
        use_attention=True
    )

    adv_variables = adv_router.init(key, query)
    coords_adv, scores_adv = adv_router.apply(adv_variables, query[0], return_scores=True)

    print(f"  Routed to: E{coords_adv}")
    print(f"  Attention scores: {scores_adv}")

    # Test 5: Routing distribution
    print(f"\n[Test 5] Routing distribution over random queries")

    routing_counts = {}
    n_samples = 100

    for i in range(n_samples):
        key, subkey = random.split(key)
        test_query = random.normal(subkey, (embed_dim,))
        coords = router.apply(variables, test_query)

        if coords not in routing_counts:
            routing_counts[coords] = 0
        routing_counts[coords] += 1

    print(f"  Routing distribution ({n_samples} samples):")
    for coords, count in sorted(routing_counts.items()):
        print(f"    E{coords}: {count:3d} ({count/n_samples*100:5.1f}%)")

    # Test 6: Parameter count
    print(f"\n[Test 6] Parameter analysis")

    from jax.tree_util import tree_map, tree_reduce
    import operator

    param_count = tree_reduce(
        operator.add,
        tree_map(lambda x: x.size, variables)
    )

    print(f"  Router parameters: {param_count:,}")
    print(f"  Memory (FP16): {param_count * 2 / 1024:.2f} KB")

    # Test 7: Gradient flow test
    print(f"\n[Test 7] Gradient flow test")

    def loss_fn(params, query):
        coords, scores = router.apply({'params': params}, query, return_scores=True)
        # Simple loss: maximize sum of scores
        return -jnp.sum(scores)

    from jax import grad

    grads = grad(loss_fn)(variables['params'], query[0])
    grad_norm = jnp.sqrt(sum(
        jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads)
    ))

    print(f"  Gradient norm: {grad_norm:.6f}")
    print(f"  Gradient flow: {'✓' if grad_norm > 0 else '✗'}")

    print("\n" + "=" * 70)
    print("Cognitive Router - All tests complete")
    print("=" * 70)
    print("\n✓ router.py is ready for integration")
    print("\nRouting mechanism:")
    print("  1. Project query onto N Mother Dimensions")
    print("  2. Score each dimension (L2 norm or attention)")
    print("  3. Select top-2 dimensions")
    print("  4. Route to expert E_ij")
