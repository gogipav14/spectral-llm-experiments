"""
Complete GPT Language Model with 36-Expert (6x6) Truth-Routed MoE
=================================================================

Full transformer language model replacing FFN layers with truth-based MoE.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Optional, Tuple
from dataclasses import dataclass

from truth_routing_moe_6x6 import TruthRoutedMoE6x6


@dataclass
class GPTMoEConfig:
    """Configuration for GPT with 6x6 MoE"""
    vocab_size: int = 50257
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    n_experts: int = 36
    expert_hidden_dim: int = 3072
    top_k: int = 4
    routing_mode: str = 'topk'  # 'topk', 'hierarchical', or 'soft'
    block_size: int = 128
    dropout: float = 0.1
    temperature: float = 1.0


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention"""
    n_embd: int
    n_head: int
    dropout: float = 0.1

    def setup(self):
        assert self.n_embd % self.n_head == 0
        self.head_dim = self.n_embd // self.n_head

        self.c_attn = nn.Dense(3 * self.n_embd)
        self.c_proj = nn.Dense(self.n_embd)
        self.attn_dropout = nn.Dropout(self.dropout)
        self.resid_dropout = nn.Dropout(self.dropout)

    def __call__(self, x, training=False):
        B, T, C = x.shape

        # QKV projection
        qkv = self.c_attn(x)
        q, k, v = jnp.split(qkv, 3, axis=-1)

        # Reshape to multi-head
        q = q.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

        # Attention scores
        scores = (q @ k.transpose(0, 1, 3, 2)) / jnp.sqrt(self.head_dim)

        # Causal mask
        causal_mask = jnp.tril(jnp.ones((T, T)))
        scores = jnp.where(causal_mask, scores, -1e10)

        # Attention weights
        attn = nn.softmax(scores, axis=-1)
        attn = self.attn_dropout(attn, deterministic=not training)

        # Apply attention to values
        out = attn @ v  # (B, n_head, T, head_dim)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, C)

        # Output projection
        out = self.c_proj(out)
        out = self.resid_dropout(out, deterministic=not training)

        return out


class TransformerBlock(nn.Module):
    """Transformer block with MoE replacing FFN"""
    n_embd: int
    n_head: int
    n_experts: int
    expert_hidden_dim: int
    top_k: int
    routing_mode: str
    dropout: float
    temperature: float

    def setup(self):
        self.ln_1 = nn.LayerNorm()
        self.attn = CausalSelfAttention(
            n_embd=self.n_embd,
            n_head=self.n_head,
            dropout=self.dropout
        )
        self.ln_2 = nn.LayerNorm()
        self.moe = TruthRoutedMoE6x6(
            n_experts=self.n_experts,
            hidden_dim=self.expert_hidden_dim,
            output_dim=self.n_embd,
            routing_mode=self.routing_mode,
            top_k=self.top_k,
            temperature=self.temperature
        )

    def __call__(self, x, training=False, return_routing_info=False):
        # Self-attention with residual
        attn_out = self.attn(self.ln_1(x), training=training)
        x = x + attn_out

        # MoE with residual
        # Reshape for MoE: (B, T, C) -> (B*T, C)
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)
        x_norm = self.ln_2(x_flat)

        moe_out, routing_aux = self.moe(x_norm, training=training)

        # Reshape back: (B*T, C) -> (B, T, C)
        moe_out = moe_out.reshape(B, T, C)
        x = x + moe_out

        if return_routing_info:
            return x, routing_aux
        return x


class GPTMoE6x6(nn.Module):
    """GPT Language Model with 36-Expert (6x6) Truth-Routed MoE"""
    config: GPTMoEConfig

    def setup(self):
        self.wte = nn.Embed(self.config.vocab_size, self.config.n_embd)
        self.wpe = nn.Embed(self.config.block_size, self.config.n_embd)
        self.drop = nn.Dropout(self.config.dropout)

        self.blocks = [
            TransformerBlock(
                n_embd=self.config.n_embd,
                n_head=self.config.n_head,
                n_experts=self.config.n_experts,
                expert_hidden_dim=self.config.expert_hidden_dim,
                top_k=self.config.top_k,
                routing_mode=self.config.routing_mode,
                dropout=self.config.dropout,
                temperature=self.config.temperature
            )
            for _ in range(self.config.n_layer)
        ]

        self.ln_f = nn.LayerNorm()
        self.lm_head = nn.Dense(self.config.vocab_size, use_bias=False)

    def __call__(
        self,
        idx,
        training=False,
        return_expert_indices=False
    ):
        """
        Forward pass through GPT-MoE.

        Args:
            idx: (B, T) token indices
            training: Whether in training mode
            return_expert_indices: Whether to return expert routing indices

        Returns:
            logits: (B, T, vocab_size) next-token predictions
            expert_indices: (optional) Expert activation indices for monitoring
        """
        B, T = idx.shape
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block size {self.config.block_size}"

        # Token + position embeddings
        pos = jnp.arange(0, T)[None, :]
        tok_emb = self.wte(idx)
        pos_emb = self.wpe(pos)
        x = self.drop(tok_emb + pos_emb, deterministic=not training)

        # Transformer blocks
        all_expert_indices = []
        for block in self.blocks:
            if return_expert_indices:
                x, routing_aux = block(x, training=training, return_routing_info=True)
                # Collect expert indices from routing
                if 'expert_indices' in routing_aux:
                    all_expert_indices.append(routing_aux['expert_indices'])
            else:
                x = block(x, training=training)

        # Final layer norm + language modeling head
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if return_expert_indices and all_expert_indices:
            # Concatenate expert indices from all layers
            expert_indices = jnp.concatenate(all_expert_indices, axis=0)
            return logits, expert_indices

        return logits


# ============================================================================
# Standalone test
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("GPT-MoE 6x6 Architecture Test")
    print("="*70)

    # Create config
    config = GPTMoEConfig(
        vocab_size=50257,
        n_embd=768,
        n_layer=12,
        n_head=12,
        n_experts=36,
        expert_hidden_dim=3072,
        top_k=4,
        routing_mode='topk',
        block_size=128,
    )

    # Initialize model
    model = GPTMoE6x6(config=config)

    # Test forward pass
    rng = jax.random.PRNGKey(42)
    dummy_input = jnp.ones((2, 128), dtype=jnp.int32)

    print("\nInitializing model...")
    variables = model.init(rng, dummy_input)
    params = variables['params']

    print("\nForward pass...")
    logits = model.apply(variables, dummy_input)

    # Count parameters
    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))

    print(f"\n✓ Model initialized successfully")
    print(f"✓ Parameters: {param_count:,}")
    print(f"✓ Input shape: {dummy_input.shape}")
    print(f"✓ Output shape: {logits.shape}")
    print(f"✓ Expected: (batch={dummy_input.shape[0]}, seq_len={dummy_input.shape[1]}, vocab={config.vocab_size})")

    print("\n" + "="*70)
    print("Architecture Summary")
    print("="*70)
    print(f"Embedding dim: {config.n_embd}")
    print(f"Layers: {config.n_layer}")
    print(f"Heads: {config.n_head}")
    print(f"Experts: {config.n_experts} (6x6 truth-routed)")
    print(f"Expert hidden: {config.expert_hidden_dim}")
    print(f"Top-k: {config.top_k}")
    print(f"Routing: {config.routing_mode}")
    print(f"Block size: {config.block_size}")
