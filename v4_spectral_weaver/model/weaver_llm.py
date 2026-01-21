"""
Spectral Weaver LLM V4.1
124M Parameter Transformer using SpectralWeaverLayer.

Key improvements:
- Reduced padding overhead by using SpectralWeaverLayerLite for smaller dims
- Weight tying between embedding and output projection
- Cleaner memory management
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional

from v4_spectral_weaver.core.weaver_layer import SpectralWeaverLayer, SpectralWeaverLayerLite


class WeaverAttention(nn.Module):
    """Causal Self-Attention with standard dense layers."""
    num_heads: int
    head_dim: int
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x, mask=None, deterministic=True):
        batch, seq_len, embed_dim = x.shape
        
        # Q, K, V projections (standard dense for stability)
        qkv = nn.Dense(3 * self.num_heads * self.head_dim, use_bias=False)(x)
        qkv = qkv.reshape(batch, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        
        # Attention scores
        scale = 1.0 / jnp.sqrt(self.head_dim)
        attn_logits = jnp.einsum('bqhd,bkhd->bhqk', q, k) * scale
        
        # Causal mask
        if mask is not None:
            attn_logits = jnp.where(mask, attn_logits, -1e9)
        
        attn_weights = nn.softmax(attn_logits, axis=-1)
        attn_weights = nn.Dropout(self.dropout_rate)(attn_weights, deterministic=deterministic)
        
        # Weighted sum
        out = jnp.einsum('bhqk,bkhd->bqhd', attn_weights, v)
        out = out.reshape(batch, seq_len, self.num_heads * self.head_dim)
        
        # Output projection
        out = nn.Dense(embed_dim, use_bias=False)(out)
        return out


class WeaverMLP(nn.Module):
    """MLP Block using SpectralWeaverLayerLite (faster, no WHT overhead)."""
    hidden_dim: int
    out_dim: int
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x, deterministic=True):
        # Use Lite version for MLP (no padding overhead)
        x = SpectralWeaverLayerLite(features=self.hidden_dim)(x)
        x = nn.gelu(x)
        x = SpectralWeaverLayerLite(features=self.out_dim)(x)
        x = nn.Dropout(self.dropout_rate)(x, deterministic=deterministic)
        return x


class WeaverBlock(nn.Module):
    """Transformer Block with Pre-LN architecture."""
    num_heads: int
    head_dim: int
    mlp_dim: int
    dropout_rate: float = 0.1
    deterministic: bool = True

    @nn.compact
    def __call__(self, x, mask=None):
        # Attention
        residual = x
        x = nn.LayerNorm()(x)
        x = WeaverAttention(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            dropout_rate=self.dropout_rate
        )(x, mask=mask, deterministic=self.deterministic)
        x = nn.Dropout(self.dropout_rate)(x, deterministic=self.deterministic)
        x = residual + x
        
        # MLP
        residual = x
        x = nn.LayerNorm()(x)
        x = WeaverMLP(
            hidden_dim=self.mlp_dim,
            out_dim=residual.shape[-1],
            dropout_rate=self.dropout_rate
        )(x, deterministic=self.deterministic)
        x = residual + x
        
        return x


class WeaverLLM(nn.Module):
    """
    Spectral Weaver LLM - 124M Parameters.
    
    Architecture:
    - 12 layers, 12 heads, 768 embedding dim
    - Binary MLP weights with STE
    - Gradient checkpointing for memory efficiency
    """
    vocab_size: int = 50257
    num_layers: int = 12
    num_heads: int = 12
    embed_dim: int = 768
    dropout_rate: float = 0.1
    max_len: int = 1024
    use_remat: bool = False  # Set to True for memory savings (but slow compilation)

    @nn.compact
    def __call__(self, x, train: bool = False):
        batch, seq_len = x.shape
        deterministic = not train
        
        # Token embeddings
        embed = nn.Embed(self.vocab_size, self.embed_dim)
        tok_embed = embed(x)
        
        # Positional embeddings (learned)
        pos_embed = self.param(
            'pos_embedding',
            nn.initializers.normal(stddev=0.02),
            (1, self.max_len, self.embed_dim)
        )
        
        x = tok_embed + pos_embed[:, :seq_len, :]
        x = nn.Dropout(self.dropout_rate)(x, deterministic=deterministic)
        
        # Causal mask (True = attend, False = mask)
        causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))
        causal_mask = causal_mask[None, None, :, :]  # (1, 1, seq, seq)
        
        # Transformer blocks (conditionally use remat for memory savings)
        for i in range(self.num_layers):
            if self.use_remat:
                # Gradient checkpointing - saves memory but slows compilation
                block = nn.remat(WeaverBlock)(
                    num_heads=self.num_heads,
                    head_dim=self.embed_dim // self.num_heads,
                    mlp_dim=self.embed_dim * 4,
                    dropout_rate=self.dropout_rate,
                    deterministic=deterministic,
                    name=f'block_{i}'
                )
            else:
                # Standard (faster compilation, more memory)
                block = WeaverBlock(
                    num_heads=self.num_heads,
                    head_dim=self.embed_dim // self.num_heads,
                    mlp_dim=self.embed_dim * 4,
                    dropout_rate=self.dropout_rate,
                    deterministic=deterministic,
                    name=f'block_{i}'
                )
            x = block(x, mask=causal_mask)
        
        # Output
        x = nn.LayerNorm()(x)
        
        # Weight-tied output projection (reuse embedding weights)
        logits = embed.attend(x)  # Equivalent to x @ embed.embedding.T
        
        return logits


def count_params(params):
    """Count total parameters."""
    return sum(x.size for x in jax.tree_util.tree_leaves(params))


if __name__ == "__main__":
    import time
    
    print("Testing WeaverLLM...")
    
    model = WeaverLLM(max_len=128)
    
    # Initialize
    rng = jax.random.PRNGKey(0)
    dummy_input = jnp.ones((1, 128), dtype=jnp.int32)
    
    start = time.time()
    params = model.init(rng, dummy_input, train=False)
    print(f"Init time: {time.time() - start:.2f}s")
    
    print(f"Total parameters: {count_params(params['params']):,}")
    
    # Forward pass
    start = time.time()
    logits = model.apply(params, dummy_input, train=False)
    logits.block_until_ready()
    print(f"First forward (compile): {time.time() - start:.2f}s")
    
    start = time.time()
    for _ in range(10):
        logits = model.apply(params, dummy_input, train=False)
    logits.block_until_ready()
    print(f"10 forwards: {time.time() - start:.2f}s")
    
    print(f"Output shape: {logits.shape}")
    print("✓ Model test passed!")
