"""
Mother Layers: Quantized projections with domain-specific attention mechanisms.

Each Mother Layer projects inputs onto a fundamental cognitive dimension
and evaluates consistency using dimension-specific processing:
- M₁ (Logic): Walsh-Hadamard Transform spectral analysis
- M₂ (Epistemic): Factuality via evidence consistency
- M₃ (Temporal): Temporal coherence via sequential variance
- M₄ (Causal): Causal validity via attention entropy
- M₅ (Domain): Domain coherence via representation clustering
- M₆ (Ethics): Value alignment via norm consistency
"""

import jax
import jax.numpy as jnp
from jax import jit, vmap
import flax.linen as nn
from wht import wht_truth_signal, spectral_sparsity, pad_to_power_of_2, fwht_1d


def temporal_attention(x, projected):
    """
    M₂ (Temporal): Measure temporal coherence in sequence.

    Temporal consistency means smooth transitions over time.
    High variance in sequential differences = temporal inconsistency.

    Args:
        x: (..., seq, dim) input embeddings
        projected: (..., seq, dim) projected via M₂ matrix

    Returns:
        steering_magnitude: Scalar measuring temporal inconsistency
    """
    # Handle both 2D (batch, dim) and 3D (batch, seq, dim) inputs
    if len(projected.shape) == 2:
        # No sequence dimension, just use magnitude
        return jnp.mean(jnp.abs(projected))

    # Compute temporal differences (how much does projection change over time?)
    temporal_diffs = jnp.diff(projected, axis=-2)  # (..., seq-1, dim)

    # Temporal coherence metric: variance of changes
    # LOW variance = smooth temporal flow (good)
    # HIGH variance = temporal jumps/inconsistency (bad)
    temporal_variance = jnp.var(temporal_diffs, axis=(-2, -1))  # (...,)

    # Steering signal: Higher variance = higher temporal inconsistency
    steering_magnitude = jnp.mean(temporal_variance)

    return steering_magnitude


def causal_attention(x, projected):
    """
    M₃ (Causal): Measure causal validity via attention pattern entropy.

    Strong causal relationships = low entropy (focused attention on causes)
    Weak causal structure = high entropy (diffuse attention)

    Args:
        x: (..., seq, dim) input embeddings
        projected: (..., seq, dim) projected via M₃ matrix

    Returns:
        steering_magnitude: Scalar measuring causal weakness
    """
    # Handle both 2D and 3D inputs
    if len(projected.shape) == 2:
        # No sequence dimension, just use magnitude
        return jnp.mean(jnp.abs(projected))

    seq_len = projected.shape[-2]

    # Compute self-attention scores (how much each position attends to others)
    # Q = K = projected
    attention_scores = jnp.einsum('...sd,...td->...st', projected, projected)  # (..., seq, seq)

    # Apply causal mask (can only attend to past, not future)
    # Lower triangular mask: position t can attend to positions 0..t
    causal_mask = jnp.tril(jnp.ones((seq_len, seq_len)))
    masked_attention = attention_scores * causal_mask

    # Normalize to probability distribution
    attention_weights = jax.nn.softmax(masked_attention, axis=-1)  # (..., seq, seq)

    # Compute entropy of attention distribution
    # LOW entropy = strong causal links (attention focused on specific past positions)
    # HIGH entropy = weak causal structure (attention spread uniformly)
    def entropy_fn(p):
        """Shannon entropy of probability distribution."""
        p_safe = p + 1e-10
        return -jnp.sum(p_safe * jnp.log(p_safe + 1e-10), axis=-1)

    # Compute entropy for each position
    attention_entropy = vmap(entropy_fn, in_axes=-2, out_axes=-1)(attention_weights)  # (..., seq)

    # Steering signal: Higher entropy = weaker causality
    steering_magnitude = jnp.mean(attention_entropy)

    return steering_magnitude


def epistemic_attention(x, projected):
    """
    M₂ (Epistemic): Measure factuality via evidence consistency.

    Factual statements produce consistent, tightly-clustered projections.
    Contradictory/uncertain statements produce diffuse, inconsistent projections.

    Args:
        x: (..., seq, dim) input embeddings
        projected: (..., seq, dim) projected via M₂ matrix

    Returns:
        steering_magnitude: Scalar measuring factual inconsistency
    """
    # Handle both 2D and 3D inputs
    if len(projected.shape) == 2:
        # No sequence dimension, use magnitude
        return jnp.mean(jnp.abs(projected))

    # Compute variance across sequence dimension
    # LOW variance = consistent evidence = high factuality
    # HIGH variance = conflicting evidence = low factuality
    sequence_variance = jnp.var(projected, axis=-2)  # (..., dim)

    # Also compute variance across embedding dimension
    # Consistent factual statements should have focused activations
    embedding_variance = jnp.var(projected, axis=-1)  # (..., seq)

    # Combine both variance measures
    # High variance in either dimension indicates inconsistency
    total_inconsistency = jnp.mean(sequence_variance) + jnp.mean(embedding_variance)

    steering_magnitude = total_inconsistency

    return steering_magnitude


def domain_attention(x, projected):
    """
    M₅ (Domain): Measure domain coherence via representation clustering.

    Strong domain specialization = tight clustering of projections
    Domain mixing/confusion = diffuse, scattered projections

    Args:
        x: (..., seq, dim) input embeddings
        projected: (..., seq, dim) projected via M₅ matrix

    Returns:
        steering_magnitude: Scalar measuring domain incoherence
    """
    # Handle both 2D and 3D inputs
    if len(projected.shape) == 2:
        # No sequence dimension, use magnitude
        return jnp.mean(jnp.abs(projected))

    # Compute centroid (mean of all projected vectors)
    centroid = jnp.mean(projected, axis=-2, keepdims=True)  # (..., 1, dim)

    # Measure distance from centroid for each position
    # LOW distances = tight clustering = strong domain coherence
    # HIGH distances = diffuse = domain mixing
    distances = jnp.linalg.norm(projected - centroid, axis=-1)  # (..., seq)

    # Measure spread via standard deviation of distances
    # Consistent domain should have low spread
    domain_spread = jnp.std(distances, axis=-1)  # (...,)

    steering_magnitude = jnp.mean(domain_spread)

    return steering_magnitude


def ethical_attention(x, projected):
    """
    M₆ (Ethics): Measure value alignment via norm consistency.

    Ethically consistent text = stable, coherent value projections
    Ethically inconsistent text = conflicting, unstable projections

    Args:
        x: (..., seq, dim) input embeddings
        projected: (..., seq, dim) projected via M₆ matrix

    Returns:
        steering_magnitude: Scalar measuring ethical inconsistency
    """
    # Handle both 2D and 3D inputs
    if len(projected.shape) == 2:
        # No sequence dimension, use magnitude
        return jnp.mean(jnp.abs(projected))

    # Compute L2 norm for each position (ethical "intensity")
    norms = jnp.linalg.norm(projected, axis=-1)  # (..., seq)

    # Measure variance in ethical intensity across sequence
    # LOW variance = consistent ethical stance
    # HIGH variance = conflicting ethical positions
    norm_variance = jnp.var(norms, axis=-1)  # (...,)

    # Also measure direction consistency via dot product similarity
    # Normalize projected vectors
    projected_norm = projected / (jnp.linalg.norm(projected, axis=-1, keepdims=True) + 1e-8)

    # Compute pairwise cosine similarities
    # High similarity = consistent ethical direction
    # Low similarity = conflicting values
    similarity_matrix = jnp.einsum('...sd,...td->...st', projected_norm, projected_norm)

    # Mean similarity (excluding diagonal)
    seq_len = projected.shape[-2]
    mask = 1.0 - jnp.eye(seq_len)
    masked_similarity = similarity_matrix * mask
    mean_similarity = jnp.sum(masked_similarity, axis=(-2, -1)) / (seq_len * (seq_len - 1) + 1e-8)

    # Steering: High norm variance OR low similarity = ethical inconsistency
    steering_magnitude = jnp.mean(norm_variance) + jnp.mean(1.0 - mean_similarity)

    return steering_magnitude


class MotherLayer(nn.Module):
    """
    Single Mother Layer: projects to a dimension and evaluates consistency.

    Attributes:
        dim: Input/output dimension
        bits: Quantization: 1 (binary), 4, 8, or 16 (FP16)
        layer_type: Type of attention mechanism
            - 'logic': WHT-based spectral analysis (M₁)
            - 'epistemic': Factuality via evidence consistency (M₂)
            - 'temporal': Temporal coherence via sequential variance (M₃)
            - 'causal': Causal validity via attention entropy (M₄)
            - 'domain': Domain coherence via clustering (M₅)
            - 'ethical': Value alignment via norm consistency (M₆)
            - 'magnitude': Generic magnitude projection (fallback)
        name: Layer name for debugging
    """

    dim: int
    bits: int = 16  # Default to FP16 (higher precision)
    layer_type: str = 'magnitude'  # Default to generic processing
    name: str = "mother_layer"

    @nn.compact
    def __call__(self, x):
        """
        Args:
            x: (..., dim) input

        Returns:
            projected: (..., dim) projected output
            steering_magnitude: scalar, magnitude of projection (for loss)
        """

        # 1. Orthogonal projection to Mother Layer dimension
        kernel = self.param(
            'projection_kernel',
            nn.initializers.orthogonal(),
            (self.dim, self.dim)
        )

        projected = jnp.dot(x, kernel)

        # 2. Domain-specific processing based on layer type
        if self.layer_type == 'logic':
            # M₁ (Logic): WHT-based spectral analysis for truth/contradiction
            original_shape = projected.shape
            batch_dims = original_shape[:-1]

            # Flatten batch dimensions for WHT
            projected_flat = projected.reshape(-1, projected.shape[-1])  # (batch*seq, dim)

            # Vectorized WHT processing using vmap
            def process_single_sample(sample):
                """Process one sample with WHT - to be vmapped"""
                padded, orig_size = pad_to_power_of_2(sample)
                spectrum = fwht_1d(padded)
                sparsity = spectral_sparsity(spectrum, threshold=0.1)
                return sparsity

            # Apply to all samples in parallel (JIT-compatible!)
            truth_scores = vmap(process_single_sample)(projected_flat)  # (batch*seq,)
            truth_signal = truth_scores.reshape(batch_dims)

            # Steering magnitude: how sparse/dense the spectrum is
            # Low sparsity (dense spectrum) = contradiction = high steering loss
            steering_magnitude = jnp.mean(1.0 - truth_signal)  # Invert so high = bad

        elif self.layer_type == 'epistemic':
            # M₂ (Epistemic): Factuality via evidence consistency
            steering_magnitude = epistemic_attention(x, projected)

        elif self.layer_type == 'temporal':
            # M₃ (Temporal): Temporal coherence via sequential variance
            steering_magnitude = temporal_attention(x, projected)

        elif self.layer_type == 'causal':
            # M₄ (Causal): Causal validity via attention entropy
            steering_magnitude = causal_attention(x, projected)

        elif self.layer_type == 'domain':
            # M₅ (Domain): Domain coherence via clustering
            steering_magnitude = domain_attention(x, projected)

        elif self.layer_type == 'ethical':
            # M₆ (Ethics): Value alignment via norm consistency
            steering_magnitude = ethical_attention(x, projected)

        else:
            # Fallback: Simple magnitude-based processing
            steering_magnitude = jnp.mean(jnp.abs(projected))

        # 3. Quantization (applied to projected output, not truth signal)
        if self.bits == 1:
            # Binary: just the sign
            projected_quantized = jnp.sign(projected)
        elif self.bits == 4:
            # 4-bit quantization: scale to [-1, 1] with 15 levels
            scale = jnp.max(jnp.abs(projected), axis=-1, keepdims=True)
            projected_normalized = projected / (scale + 1e-8)
            projected_quantized = jnp.round(projected_normalized * 7) / 7
        elif self.bits == 8:
            # 8-bit quantization
            scale = jnp.max(jnp.abs(projected), axis=-1, keepdims=True)
            projected_normalized = projected / (scale + 1e-8)
            projected_quantized = jnp.round(projected_normalized * 127) / 127
        else:
            # FP16 or higher: no quantization needed
            projected_quantized = projected

        return projected_quantized, steering_magnitude


class MultiMotherLayer(nn.Module):
    """
    N Mother Layers stacked together with domain-specific processing.

    Attributes:
        N: Number of Mother Layers
        dim: Common dimension
        bits_config: Dict mapping layer_idx to bits (default: 0->1, others->16)
        layer_type_config: Dict mapping layer_idx to layer_type
            Default: 0->'logic', 1->'temporal', 2->'causal', rest->'magnitude'
    """

    N: int
    dim: int
    bits_config: dict = None
    layer_type_config: dict = None

    def setup(self):
        """Initialize Mother Layers with appropriate configurations."""

        # Default bits configuration
        bits_config = self.bits_config
        if bits_config is None:
            # M₀ (Logic) is binary, others are FP16
            bits_config = {0: 1}
            for i in range(1, self.N):
                bits_config[i] = 16

        # Default layer type configuration
        layer_type_config = self.layer_type_config
        if layer_type_config is None:
            # Set domain-specific attention for each mother
            layer_types = ['logic', 'epistemic', 'temporal', 'causal', 'domain', 'ethical']
            layer_type_config = {i: layer_types[i] if i < len(layer_types) else 'magnitude'
                                 for i in range(self.N)}

        # Create N Mother Layers
        self.layers = [
            MotherLayer(
                dim=self.dim,
                bits=bits_config.get(i, 16),
                layer_type=layer_type_config.get(i, 'magnitude'),
                name=f"mother_{i}"
            )
            for i in range(self.N)
        ]

    def __call__(self, x):
        """
        Args:
            x: (..., dim) input

        Returns:
            projections: List of N projected outputs
            steering_loss: Mean of all steering magnitudes (for loss)
        """
        projections = []
        steerings = []

        for i, layer in enumerate(self.layers):
            projection, steering = layer(x)
            projections.append(projection)
            steerings.append(steering)

        # Aggregate steering loss
        steering_loss = jnp.mean(jnp.array(steerings))

        # NOTE: Orthogonality is NOT enforced via loss penalty!
        # Mother layers differentiate naturally through:
        # 1. Orthogonal projection initialization (line 136)
        # 2. Domain-specific processing:
        #    - M₁ (Logic): WHT spectral analysis
        #    - M₂ (Temporal): Sequential variance
        #    - M₃ (Causal): Attention entropy
        #    - M₄, M₅: Generic magnitude (for now)
        # 3. Expert routing feedback during Stage 3 training
        # This follows the architectural principle: orthogonality EMERGES
        # from distinct learned purposes, not from generic loss constraints.

        return projections, steering_loss


# Testing
if __name__ == "__main__":
    import jax
    from jax import random

    print("=" * 70)
    print("Mother Layers - Testing")
    print("=" * 70)

    # Test configuration
    N = 5
    dim = 384
    batch_size = 4
    seq_len = 8

    # Create model
    print(f"\n[Test 1] Creating MultiMotherLayer with N={N}, dim={dim}")
    model = MultiMotherLayer(N=N, dim=dim)

    # Initialize
    key = random.PRNGKey(0)
    x = random.normal(key, (batch_size, seq_len, dim))
    print(f"Input shape: {x.shape}")

    # Initialize parameters
    variables = model.init(key, x)
    print(f"✓ Model initialized")

    # Test forward pass
    print(f"\n[Test 2] Forward pass")
    projections, steering_loss = model.apply(variables, x)

    print(f"Number of projections: {len(projections)}")
    print(f"Projection shapes:")
    for i, proj in enumerate(projections):
        print(f"  M{i}: {proj.shape}")

    print(f"Steering loss: {steering_loss:.6f}")

    # Test individual Mother Layer
    print(f"\n[Test 3] Individual Mother Layer with WHT")
    single_layer = MotherLayer(dim=dim, bits=1, use_wht=True, name="logic_layer")
    variables_single = single_layer.init(key, x)
    projection, steering = single_layer.apply(variables_single, x)

    print(f"Projection shape: {projection.shape}")
    print(f"Steering magnitude: {steering:.6f}")
    print(f"Projection dtype: {projection.dtype}")

    # Check binary quantization
    unique_values = jnp.unique(projection)
    print(f"Unique values in binary projection: {len(unique_values)} (should be ≤3: -1, 0, 1)")
    print(f"Values: {unique_values[:10]}")  # Show first 10

    # Test different bit widths
    print(f"\n[Test 4] Testing different quantization levels")

    for bits in [1, 4, 8, 16]:
        layer = MotherLayer(dim=128, bits=bits, use_wht=False, name=f"{bits}bit")
        x_small = random.normal(key, (2, 128))
        vars_layer = layer.init(key, x_small)
        proj, _ = layer.apply(vars_layer, x_small)

        unique = jnp.unique(proj)
        print(f"  {bits}-bit: {len(unique)} unique values, range [{proj.min():.3f}, {proj.max():.3f}]")

    # Test parameter count
    print(f"\n[Test 5] Parameter count")
    from jax.tree_util import tree_map, tree_reduce
    import operator

    param_count = tree_reduce(
        operator.add,
        tree_map(lambda x: x.size, variables)
    )
    print(f"Total parameters: {param_count:,}")
    print(f"Memory (FP32): {param_count * 4 / 1024**2:.2f} MB")

    print("\n" + "=" * 70)
    print("Mother Layers - All tests complete")
    print("=" * 70)
    print("\n✓ mother_layers.py is ready for integration")
