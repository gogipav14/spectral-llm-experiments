#!/usr/bin/env python3
"""
Minimal Binary LLM - Built from Scratch with Gradient Stability

Design principles:
1. Variance scaling built into EVERY layer (not patched afterward)
2. Minimal architecture (fewer moving parts = fewer failure points)
3. Test each component individually
4. No fancy features until basics work

Architecture:
    Embeddings (variance scaled)
    ↓
    N × TransformerBlock
        - LayerNorm
        - Self-Attention (variance scaled)
        - LayerNorm
        - FFN (variance scaled, binary weights)
    ↓
    LayerNorm
    ↓
    Output head (variance scaled)
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional
import sys
from pathlib import Path

# Import CFD gradient control components
sys.path.insert(0, str(Path(__file__).parent.parent / 'phase1_foundation' / 'core'))
from binary_ops import binary_activation


class VarianceScaledEmbed(nn.Module):
    """Embedding with built-in 1/sqrt(d) scaling."""
    num_embeddings: int
    features: int

    @nn.compact
    def __call__(self, x):
        embed = nn.Embed(
            num_embeddings=self.num_embeddings,
            features=self.features,
            embedding_init=nn.initializers.normal(stddev=0.02)
        )(x)
        # Variance scaling
        return embed / jnp.sqrt(self.features)


class VarianceScaledDense(nn.Module):
    """Dense layer with built-in 1/sqrt(in_dim) scaling."""
    features: int
    use_bias: bool = True

    @nn.compact
    def __call__(self, x):
        in_features = x.shape[-1]

        # Initialize weights
        kernel = self.param(
            'kernel',
            nn.initializers.normal(stddev=0.02),
            (in_features, self.features)
        )

        # Matrix multiply
        y = jnp.dot(x, kernel)

        # Variance scaling
        y = y / jnp.sqrt(in_features)

        # Bias
        if self.use_bias:
            bias = self.param('bias', nn.initializers.zeros, (self.features,))
            y = y + bias

        return y


class BinaryDense(nn.Module):
    """Binary dense with variance scaling AND binary quantization."""
    features: int

    @nn.compact
    def __call__(self, x):
        in_features = x.shape[-1]

        # FP32 weights for training
        kernel = self.param(
            'kernel',
            nn.initializers.normal(stddev=0.02),
            (in_features, self.features)
        )

        # Learned scale (per output feature)
        scale = self.param(
            'scale',
            nn.initializers.ones,
            (self.features,)
        )

        # Binarize weights
        kernel_binary = binary_activation(kernel)

        # Binary matmul with variance scaling
        y = jnp.dot(x, kernel_binary) / jnp.sqrt(in_features)

        # Apply learned scale
        y = y * scale

        return y


class SimpleAttention(nn.Module):
    """Minimal self-attention with variance scaling."""
    num_heads: int
    head_dim: int

    @nn.compact
    def __call__(self, x, mask=None):
        batch_size, seq_len, hidden_dim = x.shape

        # Q, K, V projections (variance scaled)
        q = VarianceScaledDense(self.num_heads * self.head_dim, use_bias=False)(x)
        k = VarianceScaledDense(self.num_heads * self.head_dim, use_bias=False)(x)
        v = VarianceScaledDense(self.num_heads * self.head_dim, use_bias=False)(x)

        # Reshape to (batch, num_heads, seq_len, head_dim)
        q = q.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Scaled dot-product attention
        # Scale by 1/sqrt(head_dim) for stability
        scores = jnp.matmul(q, k.transpose(0, 1, 3, 2)) / jnp.sqrt(self.head_dim)

        # Apply causal mask
        if mask is not None:
            scores = jnp.where(mask, scores, -1e10)

        # Softmax
        attn_weights = jax.nn.softmax(scores, axis=-1)

        # Apply attention to values
        out = jnp.matmul(attn_weights, v)

        # Reshape back
        out = out.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.num_heads * self.head_dim)

        # Output projection (variance scaled)
        out = VarianceScaledDense(hidden_dim, use_bias=False)(out)

        return out


class TransformerBlock(nn.Module):
    """Single transformer block with binary FFN."""
    hidden_dim: int
    num_heads: int
    head_dim: int
    ffn_dim: int

    @nn.compact
    def __call__(self, x, mask=None):
        # Pre-norm architecture (more stable)

        # Attention block
        h = nn.LayerNorm()(x)
        h = SimpleAttention(self.num_heads, self.head_dim)(h, mask=mask)
        x = x + h  # Residual

        # FFN block (binary)
        h = nn.LayerNorm()(x)
        h = BinaryDense(self.ffn_dim)(h)
        h = jax.nn.gelu(h)
        h = BinaryDense(self.hidden_dim)(h)
        x = x + h  # Residual

        return x


class MinimalBinaryLLM(nn.Module):
    """
    Minimal binary LLM with gradient stability.

    Args:
        vocab_size: Vocabulary size
        hidden_dim: Hidden dimension
        num_layers: Number of transformer blocks
        num_heads: Number of attention heads
        max_seq_len: Maximum sequence length
    """
    vocab_size: int = 50257
    hidden_dim: int = 512
    num_layers: int = 6
    num_heads: int = 8
    max_seq_len: int = 512

    @nn.compact
    def __call__(self, input_ids, training=True):
        batch_size, seq_len = input_ids.shape

        # Token embeddings (variance scaled)
        x = VarianceScaledEmbed(self.vocab_size, self.hidden_dim)(input_ids)

        # Positional embeddings (variance scaled)
        pos = jnp.arange(seq_len)
        pos_emb = VarianceScaledEmbed(self.max_seq_len, self.hidden_dim)(pos)
        pos_emb = jnp.broadcast_to(pos_emb, (batch_size, seq_len, self.hidden_dim))

        x = x + pos_emb

        # Causal mask
        mask = jnp.tril(jnp.ones((seq_len, seq_len)))
        mask = mask.reshape(1, 1, seq_len, seq_len)
        mask = jnp.broadcast_to(mask, (batch_size, self.num_heads, seq_len, seq_len))

        # Transformer blocks
        head_dim = self.hidden_dim // self.num_heads
        ffn_dim = 4 * self.hidden_dim

        for i in range(self.num_layers):
            x = TransformerBlock(
                self.hidden_dim,
                self.num_heads,
                head_dim,
                ffn_dim,
                name=f'block_{i}'
            )(x, mask=mask)

        # Final layer norm
        x = nn.LayerNorm()(x)

        # Output head (variance scaled)
        logits = VarianceScaledDense(self.vocab_size, use_bias=False)(x)

        return logits


# ============================================================================
# TESTING
# ============================================================================

def test_minimal_llm():
    """Test the minimal LLM."""
    print("="*80)
    print(" TESTING MINIMAL BINARY LLM")
    print("="*80)

    # Small config for testing
    model = MinimalBinaryLLM(
        vocab_size=1000,
        hidden_dim=128,
        num_layers=2,
        num_heads=4,
        max_seq_len=64
    )

    # Initialize
    key = jax.random.PRNGKey(42)
    batch_size, seq_len = 2, 16
    input_ids = jax.random.randint(key, (batch_size, seq_len), 0, 1000)

    print(f"\n[1/4] Initializing model...")
    print(f"  Input shape: {input_ids.shape}")
    variables = model.init(key, input_ids)

    # Count parameters
    param_count = sum(x.size for x in jax.tree_util.tree_leaves(variables['params']))
    print(f"  Parameters: {param_count:,}")

    # Forward pass
    print(f"\n[2/4] Testing forward pass...")
    logits = model.apply(variables, input_ids)
    print(f"  Logits shape: {logits.shape}")
    assert logits.shape == (batch_size, seq_len, 1000)
    print(f"  ✓ Forward pass successful")

    # Compute gradients
    print(f"\n[3/4] Testing gradient computation...")

    def loss_fn(params, input_ids):
        logits = model.apply({'params': params}, input_ids)
        # Simple loss
        return jnp.mean(logits ** 2)

    grads = jax.grad(loss_fn)(variables['params'], input_ids)

    # Compute gradient norm
    grad_norms = jax.tree_util.tree_map(lambda x: jnp.linalg.norm(x), grads)
    total_grad_norm = float(jnp.sqrt(sum(
        jax.tree_util.tree_leaves(
            jax.tree_util.tree_map(lambda x: jnp.sum(x**2), grad_norms)
        )
    )))

    print(f"  Total gradient norm: {total_grad_norm:.2f}")

    # Check for explosion
    if total_grad_norm > 10000:
        print(f"  ✗ GRADIENT EXPLOSION! (norm > 10k)")
        return False
    elif total_grad_norm < 1e-6:
        print(f"  ✗ GRADIENT VANISHING! (norm < 1e-6)")
        return False
    else:
        print(f"  ✓ Gradients in reasonable range")

    # Test training loop
    print(f"\n[4/4] Testing 10-step training...")
    import optax

    optimizer = optax.adam(1e-4)
    opt_state = optimizer.init(variables['params'])
    params = variables['params']

    @jax.jit
    def loss_fn_ce(params, x, y):
        logits = model.apply({'params': params}, x)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, y)
        return jnp.mean(loss)

    @jax.jit
    def train_step(params, opt_state, x, y):
        loss, grads = jax.value_and_grad(loss_fn_ce)(params, x, y)
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss, grads

    grad_norms = []
    for step in range(10):
        # Generate random data
        key, subkey = jax.random.split(key)
        x = jax.random.randint(subkey, (batch_size, seq_len), 0, 1000)
        y = jax.random.randint(subkey, (batch_size, seq_len), 0, 1000)

        # Training step
        params, opt_state, loss, grads = train_step(params, opt_state, x, y)

        # Compute gradient norm
        grad_norms_tree = jax.tree_util.tree_map(lambda x: jnp.linalg.norm(x), grads)
        total_grad_norm = float(jnp.sqrt(sum(
            jax.tree_util.tree_leaves(
                jax.tree_util.tree_map(lambda x: jnp.sum(x**2), grad_norms_tree)
            )
        )))
        grad_norms.append(total_grad_norm)

        if step < 3 or step == 9:
            print(f"    Step {step}: loss={float(loss):.4f}, grad_norm={total_grad_norm:.2f}")

    # Check stability
    initial_grad = grad_norms[0]
    final_grad = grad_norms[-1]
    max_grad = max(grad_norms)

    print(f"\n  Initial gradient: {initial_grad:.2f}")
    print(f"  Final gradient: {final_grad:.2f}")
    print(f"  Max gradient: {max_grad:.2f}")
    print(f"  Growth factor: {final_grad/initial_grad:.2f}×")

    # Success criteria
    no_explosion = max_grad < 10000
    no_nan = not any(jnp.isnan(g) for g in grad_norms)
    reasonable_growth = (final_grad / initial_grad) < 100

    success = no_explosion and no_nan and reasonable_growth

    print(f"\n  {'='*76}")
    if success:
        print("  ✓ ALL TESTS PASSED")
        print("  Model is stable and ready for training!")
    else:
        print("  ✗ TESTS FAILED")
        if not no_explosion:
            print("    - Gradient explosion detected")
        if not no_nan:
            print("    - NaN in gradients")
        if not reasonable_growth:
            print("    - Excessive gradient growth")

    return success


if __name__ == "__main__":
    success = test_minimal_llm()
    sys.exit(0 if success else 1)
