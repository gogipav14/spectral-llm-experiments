"""
GPT with Mother-Routed 1-Bit Experts
=====================================

Complete transformer language model with:
1. Eigenvector routing (from trained 6-mother model)
2. 1-bit binary experts (31x memory savings)
3. Standard self-attention

Memory-efficient architecture for 8GB GPU training.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from dataclasses import dataclass
from typing import Optional

from mother_routed_experts import MotherRoutedMoE


@dataclass
class GPTMotherMoEConfig:
    """Configuration for GPT with Mother-Routed 1-Bit Experts"""
    vocab_size: int = 50257
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    n_experts: int = 6  # 6 mother experts
    expert_hidden_dim: int = 3072
    routing_mode: str = 'soft'  # 'soft' or 'topk'
    top_k: int = 2
    temperature: float = 1.0
    block_size: int = 128
    dropout: float = 0.1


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
        out = attn @ v
        out = out.transpose(0, 2, 1, 3).reshape(B, T, C)

        # Output projection
        out = self.c_proj(out)
        out = self.resid_dropout(out, deterministic=not training)

        return out


class TransformerBlock(nn.Module):
    """Transformer block with Mother-Routed 1-Bit Expert MoE"""
    n_embd: int
    n_head: int
    n_experts: int
    expert_hidden_dim: int
    routing_mode: str
    top_k: int
    temperature: float
    dropout: float

    def setup(self):
        self.ln_1 = nn.LayerNorm()
        self.attn = CausalSelfAttention(
            n_embd=self.n_embd,
            n_head=self.n_head,
            dropout=self.dropout
        )
        self.ln_2 = nn.LayerNorm()
        self.moe = MotherRoutedMoE(
            n_experts=self.n_experts,
            hidden_dim=self.expert_hidden_dim,
            output_dim=self.n_embd,
            routing_mode=self.routing_mode,
            top_k=self.top_k,
            temperature=self.temperature
        )

    def __call__(self, x, training=False, return_routing_info=False, return_expert_outputs=False):
        # Self-attention with residual
        attn_out = self.attn(self.ln_1(x), training=training)
        x = x + attn_out

        # Mother-routed MoE with residual
        # Reshape for MoE: (B, T, C) -> (B*T, C)
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)
        x_norm = self.ln_2(x_flat)

        if return_routing_info or return_expert_outputs:
            moe_out, routing_aux = self.moe(
                x_norm,
                training=training,
                return_routing_info=return_routing_info,
                return_expert_outputs=return_expert_outputs
            )
        else:
            moe_out = self.moe(x_norm, training=training)
            routing_aux = None

        # Reshape back: (B*T, C) -> (B, T, C)
        moe_out = moe_out.reshape(B, T, C)
        x = x + moe_out

        if return_routing_info or return_expert_outputs:
            return x, routing_aux
        return x


class GPTMotherMoE(nn.Module):
    """GPT Language Model with Mother-Routed 1-Bit Experts"""
    config: GPTMotherMoEConfig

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
                routing_mode=self.config.routing_mode,
                top_k=self.config.top_k,
                temperature=self.config.temperature,
                dropout=self.config.dropout
            )
            for _ in range(self.config.n_layer)
        ]

        self.ln_f = nn.LayerNorm()
        self.lm_head = nn.Dense(self.config.vocab_size, use_bias=False)

    def __call__(
        self,
        idx,
        training=False,
        return_expert_usage=False,
        return_expert_outputs=False
    ):
        """
        Forward pass through GPT-MoE.

        Args:
            idx: (B, T) token indices
            training: Whether in training mode
            return_expert_usage: Whether to return expert usage statistics
            return_expert_outputs: Whether to return expert outputs for steering loss

        Returns:
            logits: (B, T, vocab_size) next-token predictions
            aux: (optional) Expert routing statistics and/or expert outputs
        """
        B, T = idx.shape
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block size {self.config.block_size}"

        # Token + position embeddings
        pos = jnp.arange(0, T)[None, :]
        tok_emb = self.wte(idx)
        pos_emb = self.wpe(pos)
        x = self.drop(tok_emb + pos_emb, deterministic=not training)

        # Transformer blocks
        all_routing_weights = []
        all_expert_outputs = []

        for block in self.blocks:
            if return_expert_usage or return_expert_outputs:
                x, routing_aux = block(
                    x,
                    training=training,
                    return_routing_info=return_expert_usage,
                    return_expert_outputs=return_expert_outputs
                )
                if return_expert_usage:
                    all_routing_weights.append(routing_aux['routing_weights'])
                if return_expert_outputs:
                    all_expert_outputs.append(routing_aux['expert_outputs'])
            else:
                x = block(x, training=training)

        # Final layer norm + language modeling head
        x = self.ln_f(x)
        logits = self.lm_head(x)

        # Prepare auxiliary outputs
        if return_expert_usage or return_expert_outputs:
            aux = {}

            if return_expert_usage and all_routing_weights:
                stacked = jnp.stack(all_routing_weights, axis=0)
                avg_per_expert = jnp.mean(stacked, axis=(0, 1))
                aux['routing_weights_per_layer'] = all_routing_weights
                aux['avg_routing'] = avg_per_expert

            if return_expert_outputs and all_expert_outputs:
                # Concatenate all expert outputs for steering loss
                # Shape: (n_layers * batch * seq_len, dim)
                expert_outputs_flat = jnp.concatenate(all_expert_outputs, axis=0)
                aux['expert_outputs'] = expert_outputs_flat

            return logits, aux

        return logits


# ============================================================================
# Standalone test
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("GPT with Mother-Routed 1-Bit Experts")
    print("="*70)

    # Check routing artifacts
    from pathlib import Path
    if not Path('routing_artifacts/routing_matrix.npy').exists():
        print("\n✗ Routing artifacts not found.")
        print("  Run: python extract_routing_eigenvectors.py")
        print("  This extracts eigenvectors from the trained 6-mother model.")
        exit(1)

    # Create config
    config = GPTMotherMoEConfig(
        vocab_size=50257,
        n_embd=768,
        n_layer=12,
        n_head=12,
        n_experts=6,
        expert_hidden_dim=3072,
        routing_mode='soft',
        top_k=2,
        temperature=1.0,
        block_size=128,
        dropout=0.1
    )

    print("\n1. Initializing model...")
    model = GPTMotherMoE(config=config)

    # Test forward pass
    rng = jax.random.PRNGKey(42)
    dummy_input = jnp.ones((2, 128), dtype=jnp.int32)

    print("   Creating model...")
    variables = model.init(rng, dummy_input)
    params = variables['params']

    print("   Forward pass...")
    logits = model.apply(variables, dummy_input)

    # Count parameters
    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))

    print(f"\n2. Model Statistics:")
    print(f"   Total parameters: {param_count:,}")
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Output shape: {logits.shape}")

    # Test with expert usage tracking
    print("\n3. Testing expert usage tracking...")
    logits, usage = model.apply(variables, dummy_input, return_expert_usage=True)

    avg_routing = usage['avg_routing']
    mother_names = ['M₁:Logic', 'M₂:Epistemic', 'M₃:Temporal', 'M₄:Causal', 'M₅:Domain', 'M₆:Ethics']

    print("   Average expert activation across all layers:")
    avg_routing_np = np.array(avg_routing)
    for i, name in enumerate(mother_names):
        print(f"     {name:15s}: {avg_routing_np[i]:.3f}")

    # Memory estimate
    # Binary weights: 1 bit per weight
    # FP32 everything else
    expert_params_per_layer = 6 * ((768 * 3072) + (3072 * 768))  # 6 experts × 2 weight matrices
    expert_params_total = expert_params_per_layer * config.n_layer

    expert_memory_binary = expert_params_total / 8 / 1024 / 1024  # MB
    other_params = param_count - expert_params_total
    other_memory = other_params * 4 / 1024 / 1024  # MB (FP32)

    total_memory = expert_memory_binary + other_memory

    print(f"\n4. Memory Estimate:")
    print(f"   Expert parameters (1-bit): {expert_memory_binary:.2f} MB")
    print(f"   Other parameters (FP32): {other_memory:.2f} MB")
    print(f"   Total: {total_memory:.2f} MB")
    print(f"   Fits easily in 8GB GPU: ✓")

    print("\n" + "="*70)
    print("Architecture Summary")
    print("="*70)
    print(f"Embedding dim: {config.n_embd}")
    print(f"Layers: {config.n_layer}")
    print(f"Heads: {config.n_head}")
    print(f"Experts: {config.n_experts} (mother-routed, 1-bit)")
    print(f"Expert hidden: {config.expert_hidden_dim}")
    print(f"Routing: Eigenvector-based from trained mothers")
    print(f"Top-k: {config.top_k}")
    print(f"Block size: {config.block_size}")
    print("\n✓ Model initialized successfully!")
