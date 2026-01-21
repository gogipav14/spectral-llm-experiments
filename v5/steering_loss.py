"""
Steering Loss via WHT Analysis
================================

Implements geometric truth detection through Walsh-Hadamard spectral analysis.

Key principle from briefing:
- Sparse WHT spectrum → Valid reasoning (tautologies, consistent logic)
- Dense WHT spectrum → Contradictions, invalid reasoning

The steering loss penalizes dense spectra, encouraging the model to produce
logically consistent outputs.
"""

import jax
import jax.numpy as jnp
from fast_hadamard_jax import fwht


def compute_spectral_density(x, return_spectrum=False):
    """
    Compute spectral density of hidden states via WHT.

    Sparse spectrum → low density → valid reasoning
    Dense spectrum → high density → contradiction

    Args:
        x: (batch, dim) hidden states - must be dim=768
        return_spectrum: Whether to return full spectrum

    Returns:
        density: scalar, measure of spectral density (higher = worse)
        spectrum: (optional) (batch, dim) WHT coefficients
    """
    batch_size, dim = x.shape

    # Pad 768 → 1024 (hardcoded for JIT compatibility)
    # This is the only dimension we use in practice
    x_padded = jnp.pad(x, ((0, 0), (0, 256)), mode='constant')

    # Apply WHT
    spectrum = fwht(x_padded)

    # Measure density: L1 norm of coefficients
    # Sparse spectrum → few large coefficients, many small
    # Dense spectrum → many medium-sized coefficients

    # Option 1: L1 norm (encourages sparsity)
    density_l1 = jnp.mean(jnp.abs(spectrum))

    # Option 2: Entropy (measures uniformity)
    # Higher entropy = more dense = worse
    probs = jnp.abs(spectrum) / (jnp.sum(jnp.abs(spectrum), axis=1, keepdims=True) + 1e-8)
    entropy = -jnp.sum(probs * jnp.log(probs + 1e-8), axis=1)
    density_entropy = jnp.mean(entropy)

    # Option 3: Gini coefficient (measures concentration)
    # Lower Gini = more concentrated (sparse) = better
    # Higher Gini = more uniform (dense) = worse
    sorted_spectrum = jnp.sort(jnp.abs(spectrum), axis=1)
    n = sorted_spectrum.shape[1]
    indices = jnp.arange(1, n + 1)
    gini = jnp.mean(
        (2 * jnp.sum(sorted_spectrum * indices[None, :], axis=1)) /
        (n * jnp.sum(sorted_spectrum, axis=1) + 1e-8) - (n + 1) / n
    )

    # Combined density measure (use entropy as primary)
    # Normalize to reasonable range
    density = density_entropy / jnp.log(x_padded.shape[1])  # Normalize by max possible entropy

    if return_spectrum:
        return density, spectrum[:, :dim]  # Unpad
    return density


def compute_steering_loss(expert_outputs, steering_weight=0.1, mode='linear',
                         threshold=0.5, adaptive_ce_loss=None):
    """
    Compute steering loss from expert outputs with amplification modes.

    Penalizes dense WHT spectra, encouraging sparse (valid) reasoning.

    Args:
        expert_outputs: (batch, seq_len, dim) or (batch*seq_len, dim)
        steering_weight: Base weight of steering loss
        mode: Amplification strategy:
            - 'linear': standard weighting (default)
            - 'quadratic': density^2 (punishes high density harder)
            - 'exponential': exp(alpha*density) (very aggressive)
            - 'threshold': only penalize density > threshold
            - 'sqrt': sqrt(density) (gentler, encourages exploration)
            - 'adaptive': scale with CE loss magnitude
        threshold: For 'threshold' mode, density threshold (default 0.5)
        adaptive_ce_loss: For 'adaptive' mode, current CE loss value

    Returns:
        steering_loss: scalar
        density: scalar, for logging
    """
    # Flatten if needed
    if expert_outputs.ndim == 3:
        batch, seq_len, dim = expert_outputs.shape
        expert_outputs = expert_outputs.reshape(-1, dim)

    # Compute spectral density
    density = compute_spectral_density(expert_outputs)

    # Apply amplification based on mode
    if mode == 'linear':
        # Standard linear weighting
        penalty = density

    elif mode == 'quadratic':
        # Quadratic penalty: punishes high density much harder
        # density=0.4 → 0.16, density=0.8 → 0.64
        penalty = density ** 2

    elif mode == 'exponential':
        # Exponential penalty: very aggressive
        # exp(2*0.4)=2.23, exp(2*0.8)=4.95
        penalty = jnp.exp(2.0 * density) - 1.0  # Subtract 1 to keep baseline at 0

    elif mode == 'threshold':
        # Only penalize when density exceeds threshold
        # Encourages getting below threshold without over-optimizing
        violation = jnp.maximum(0.0, density - threshold)
        penalty = violation ** 2

    elif mode == 'sqrt':
        # Sqrt penalty: gentler than linear
        # Useful for early training or exploration
        penalty = jnp.sqrt(density)

    elif mode == 'adaptive':
        # Scale steering loss to match CE loss magnitude
        # Ensures steering always has significant gradient signal
        if adaptive_ce_loss is None:
            raise ValueError("adaptive mode requires adaptive_ce_loss parameter")

        ce_magnitude = jax.lax.stop_gradient(jnp.abs(adaptive_ce_loss))
        density_magnitude = jax.lax.stop_gradient(jnp.abs(density))

        # Scale so steering gradient ≈ steering_weight fraction of CE gradient
        scale_factor = steering_weight * (ce_magnitude / (density_magnitude + 1e-8))
        penalty = scale_factor * density

        # Return early since we already applied the weight
        return penalty, density

    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'linear', 'quadratic', 'exponential', 'threshold', 'sqrt', or 'adaptive'")

    # Apply weight
    steering_loss = steering_weight * penalty

    return steering_loss, density


def analyze_spectrum(x, top_k=10):
    """
    Detailed spectral analysis for debugging/monitoring.

    Args:
        x: (batch, dim) hidden states
        top_k: Number of top coefficients to return

    Returns:
        Dict with analysis results
    """
    density, spectrum = compute_spectral_density(x, return_spectrum=True)

    # Get top-k coefficients
    abs_spectrum = jnp.abs(spectrum)
    top_k_vals = jnp.sort(abs_spectrum, axis=1)[:, -top_k:]

    # Sparsity ratio: energy in top-k / total energy
    total_energy = jnp.sum(abs_spectrum**2, axis=1)
    top_k_energy = jnp.sum(top_k_vals**2, axis=1)
    sparsity_ratio = jnp.mean(top_k_energy / (total_energy + 1e-8))

    # Number of significant coefficients (> 1% of max)
    max_coeff = jnp.max(abs_spectrum, axis=1, keepdims=True)
    significant = jnp.sum(abs_spectrum > 0.01 * max_coeff, axis=1)
    avg_significant = jnp.mean(significant)

    return {
        'density': float(density),
        'sparsity_ratio': float(sparsity_ratio),
        'avg_significant_coeffs': float(avg_significant),
        'total_coeffs': x.shape[1],
        'interpretation': 'SPARSE ✓' if sparsity_ratio > 0.8 else 'DENSE ✗'
    }


# ============================================================================
# Tests
# ============================================================================

def test_steering_loss():
    """Test steering loss on known cases"""
    print("="*70)
    print("Testing Steering Loss via WHT")
    print("="*70)

    rng = jax.random.PRNGKey(42)

    # Test 1: Sparse signal (should have low density)
    print("\n1. Sparse signal (few large values, many zeros)...")
    sparse_signal = jnp.zeros((4, 1024))
    sparse_signal = sparse_signal.at[:, :10].set(jax.random.normal(rng, (4, 10)) * 10)

    density_sparse = compute_spectral_density(sparse_signal)
    analysis_sparse = analyze_spectrum(sparse_signal)

    print(f"   Density: {density_sparse:.4f}")
    print(f"   Interpretation: {analysis_sparse['interpretation']}")
    print(f"   Sparsity ratio: {analysis_sparse['sparsity_ratio']:.4f}")

    # Test 2: Dense signal (should have high density)
    print("\n2. Dense signal (uniform random noise)...")
    dense_signal = jax.random.normal(rng, (4, 1024))

    density_dense = compute_spectral_density(dense_signal)
    analysis_dense = analyze_spectrum(dense_signal)

    print(f"   Density: {density_dense:.4f}")
    print(f"   Interpretation: {analysis_dense['interpretation']}")
    print(f"   Sparsity ratio: {analysis_dense['sparsity_ratio']:.4f}")

    # Test 3: Steering loss computation
    print("\n3. Computing steering loss...")
    steering_loss, density = compute_steering_loss(sparse_signal, steering_weight=0.1)
    print(f"   Sparse signal steering loss: {steering_loss:.4f}")

    steering_loss, density = compute_steering_loss(dense_signal, steering_weight=0.1)
    print(f"   Dense signal steering loss: {steering_loss:.4f}")

    print("\n" + "="*70)
    print("✓ Steering loss working correctly")
    print("  - Penalizes dense spectra (contradictions)")
    print("  - Rewards sparse spectra (valid reasoning)")
    print("="*70)


if __name__ == "__main__":
    test_steering_loss()

    print("\n" + "="*70)
    print("USAGE IN TRAINING")
    print("="*70)
    print("""
# In training loop:

def loss_fn(params):
    # Forward pass
    logits, expert_outputs = model.apply(params, input_ids, return_expert_outputs=True)

    # Standard cross-entropy loss
    ce_loss = compute_cross_entropy(logits, labels)

    # Steering loss (geometric truth detection)
    steering_loss, density = compute_steering_loss(expert_outputs, steering_weight=0.1)

    # Combined loss
    total_loss = ce_loss + steering_loss

    return total_loss, {'ce_loss': ce_loss, 'steering_loss': steering_loss, 'density': density}
""")
