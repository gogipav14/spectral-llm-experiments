#!/usr/bin/env python3
"""
Spectral Binary LLM V3
Clean implementation combining:
- Variance-scaled binary weights (v2 innovation)
- Optional WHT spectral processing (phase1 innovation)
- Standard transformer architecture

Key Features:
- Binary weights with 1/sqrt(N) variance scaling
- Orthogonal WHT transforms for spectral processing
- Stable gradients (0.1-0.3 range)
- 32x compression after training
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional

from variance_scaled_binary import VarianceScaledBinaryDense, VarianceScaledBinaryDenseNoBias
from wht_transform import fwht, ifwht


class SpectralBinaryAttention(nn.Module):
    """
    Multi-head self-attention with binary weights and variance scaling.

    Optional spectral processing:
    - use_spectral=False: Standard binary attention
    - use_spectral=True: Q/K/V processed in WHT domain

    Args:
        hidden_dim: Model dimension
        num_heads: Number of attention heads
        use_spectral: Whether to use WHT spectral processing
        dtype: Computation dtype
    """
    hidden_dim: int
    num_heads: int
    use_spectral: bool = False
    dtype: jnp.dtype = jnp.float32

    def setup(self):
        self.head_dim = self.hidden_dim // self.num_heads
        assert self.hidden_dim == self.num_heads * self.head_dim

        # Binary Q, K, V projections with variance scaling
        self.q_proj = VarianceScaledBinaryDenseNoBias(self.hidden_dim, dtype=self.dtype)
        self.k_proj = VarianceScaledBinaryDenseNoBias(self.hidden_dim, dtype=self.dtype)
        self.v_proj = VarianceScaledBinaryDenseNoBias(self.hidden_dim, dtype=self.dtype)
        self.out_proj = VarianceScaledBinaryDense(self.hidden_dim, dtype=self.dtype)

    @nn.compact
    def __call__(self, x: jnp.ndarray, mask: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        """
        Binary self-attention forward pass.

        Args:
            x: Input (batch, seq_len, hidden_dim)
            mask: Optional attention mask

        Returns:
            Attention output (batch, seq_len, hidden_dim)
        """
        batch_size, seq_len, _ = x.shape

        # Q, K, V projections with binary weights
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Optional: Process in spectral domain
        if self.use_spectral:
            q = fwht(q)
            k = fwht(k)
            v = fwht(v)

        # Reshape for multi-head attention
        q = q.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        k = k.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        v = v.reshape(batch_size, seq_len, self.num_heads, self.head_dim)

        # Transpose to (batch, num_heads, seq_len, head_dim)
        q = jnp.transpose(q, (0, 2, 1, 3))
        k = jnp.transpose(k, (0, 2, 1, 3))
        v = jnp.transpose(v, (0, 2, 1, 3))

        # Scaled dot-product attention
        scores = jnp.matmul(q, jnp.transpose(k, (0, 1, 3, 2))) / jnp.sqrt(self.head_dim)

        # Apply causal mask
        if mask is not None:
            scores = jnp.where(mask, scores, -1e10)

        # Softmax and weighted sum
        attn_weights = jax.nn.softmax(scores, axis=-1)
        attn_output = jnp.matmul(attn_weights, v)

        # Reshape back
        attn_output = jnp.transpose(attn_output, (0, 2, 1, 3))
        attn_output = attn_output.reshape(batch_size, seq_len, self.hidden_dim)

        # Optional: Transform back from spectral domain
        if self.use_spectral:
            attn_output = ifwht(attn_output)

        # Output projection
        return self.out_proj(attn_output)


class SpectralBinaryFFN(nn.Module):
    """
    Feed-forward network with binary weights and variance scaling.

    Architecture:
        x -> Binary(4*hidden_dim) -> GELU -> Binary(hidden_dim) -> output

    Args:
        hidden_dim: Model dimension
        expansion_factor: FFN expansion ratio (default: 4)
        use_spectral: Whether to use WHT processing
        dtype: Computation dtype
    """
    hidden_dim: int
    expansion_factor: int = 4
    use_spectral: bool = False
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Binary FFN forward pass.

        Args:
            x: Input (batch, seq_len, hidden_dim)

        Returns:
            FFN output (batch, seq_len, hidden_dim)
        """
        ffn_dim = self.hidden_dim * self.expansion_factor

        # Optional: Process in spectral domain
        if self.use_spectral:
            x = fwht(x)

        # Up projection (binary with variance scaling)
        x = VarianceScaledBinaryDense(ffn_dim, dtype=self.dtype)(x)
        x = jax.nn.gelu(x)

        # Down projection
        x = VarianceScaledBinaryDense(self.hidden_dim, dtype=self.dtype)(x)

        # Optional: Transform back
        if self.use_spectral:
            x = ifwht(x)

        return x


class SpectralBinaryTransformerBlock(nn.Module):
    """
    Transformer block with binary weights and variance scaling.

    Architecture:
        x -> LayerNorm -> Binary Attention -> Residual
          -> LayerNorm -> Binary FFN -> Residual

    Args:
        hidden_dim: Model dimension
        num_heads: Number of attention heads
        use_spectral: Whether to use WHT processing
        dtype: Computation dtype
    """
    hidden_dim: int
    num_heads: int
    use_spectral: bool = False
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray, mask: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        """
        Transformer block forward pass.

        Args:
            x: Input (batch, seq_len, hidden_dim)
            mask: Optional attention mask

        Returns:
            Block output (batch, seq_len, hidden_dim)
        """
        # Self-attention with residual
        residual = x
        x = nn.LayerNorm(dtype=self.dtype)(x)
        x = SpectralBinaryAttention(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            use_spectral=self.use_spectral,
            dtype=self.dtype
        )(x, mask)
        x = residual + x

        # FFN with residual
        residual = x
        x = nn.LayerNorm(dtype=self.dtype)(x)
        x = SpectralBinaryFFN(
            hidden_dim=self.hidden_dim,
            use_spectral=self.use_spectral,
            dtype=self.dtype
        )(x)
        x = residual + x

        return x


class SpectralBinaryLLM(nn.Module):
    """
    Spectral Binary Language Model V3.

    Combines:
    - Variance-scaled binary weights (0.1-0.3 gradient norms)
    - Optional WHT spectral processing
    - Standard transformer architecture

    Args:
        vocab_size: Vocabulary size
        hidden_dim: Model dimension
        num_layers: Number of transformer blocks
        num_heads: Number of attention heads per layer
        max_seq_len: Maximum sequence length
        use_spectral: Whether to use WHT processing (default: False for simplicity)
        dtype: Computation dtype
    """
    vocab_size: int
    hidden_dim: int
    num_layers: int
    num_heads: int
    max_seq_len: int
    use_spectral: bool = False  # Start simple, can enable later
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, input_ids: jnp.ndarray, training: bool = True) -> jnp.ndarray:
        """
        Forward pass.

        Args:
            input_ids: Token IDs (batch, seq_len)
            training: Whether in training mode

        Returns:
            Logits (batch, seq_len, vocab_size)
        """
        batch_size, seq_len = input_ids.shape

        # Token embedding (FP32)
        x = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.hidden_dim,
            dtype=self.dtype
        )(input_ids)

        # Positional embedding (FP32)
        pos_embed = self.param(
            'pos_embed',
            nn.initializers.normal(stddev=0.02),
            (self.max_seq_len, self.hidden_dim),
            self.dtype
        )
        x = x + pos_embed[:seq_len]

        # Causal mask
        mask = jnp.tril(jnp.ones((seq_len, seq_len)))[None, None, :, :]

        # Transformer blocks with binary weights
        for i in range(self.num_layers):
            x = SpectralBinaryTransformerBlock(
                hidden_dim=self.hidden_dim,
                num_heads=self.num_heads,
                use_spectral=self.use_spectral,
                dtype=self.dtype,
                name=f'block_{i}'
            )(x, mask)

        # Final layer norm
        x = nn.LayerNorm(dtype=self.dtype)(x)

        # Output projection to vocabulary (FP32 for stability)
        logits = nn.Dense(
            self.vocab_size,
            dtype=self.dtype,
            kernel_init=nn.initializers.normal(stddev=0.02)
        )(x)

        return logits
