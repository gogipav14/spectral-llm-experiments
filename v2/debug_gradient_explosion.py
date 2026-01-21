#!/usr/bin/env python3
"""
Debug Gradient Explosion

Systematically identify which layer is causing the gradient explosion.
"""

import sys
from pathlib import Path

# Setup paths
sys.path.insert(0, str(Path(__file__).parent.parent / 'phase1_foundation' / 'core'))
sys.path.insert(0, str(Path(__file__).parent.parent / 'phase3_training'))

# Patch BEFORE imports
from variance_scaled_dense import patch_flax_dense
patch_flax_dense()

import jax
import jax.numpy as jnp
from spectral_llm import SpectralLLM
from config import SpectralLLMConfig


def analyze_layer_gradients():
    """Analyze gradient norms for each layer."""
    print("="*80)
    print(" GRADIENT EXPLOSION DEBUG")
    print("="*80)

    # Create model
    config = SpectralLLMConfig()
    model = SpectralLLM(config=config)

    # Initialize
    key = jax.random.PRNGKey(42)
    batch_size, seq_len = 2, 64
    input_ids = jax.random.randint(key, (batch_size, seq_len), 0, config.vocab_size)

    print(f"\nInitializing SpectralLLM...")
    variables = model.init(key, input_ids)

    # Simple loss
    def loss_fn(params, input_ids):
        logits = model.apply({'params': params}, input_ids)
        return jnp.mean(logits)  # Simplest possible loss

    # Compute gradients
    print(f"Computing gradients...")
    grads = jax.grad(loss_fn)(variables['params'], input_ids)

    # Analyze each parameter
    print(f"\nGradient norms by parameter:")
    print(f"{'Parameter':<50} {'Shape':<20} {'Grad Norm':<15} {'Max Grad':<15}")
    print("-"*100)

    def flatten_dict(d, parent_key=''):
        """Flatten nested dict."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}.{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(flatten_dict(v, new_key))
            else:
                items.append((new_key, v))
        return items

    flat_grads = flatten_dict(grads)

    # Sort by gradient norm
    grad_norms = []
    for name, grad in flat_grads:
        grad_norm = float(jnp.linalg.norm(grad))
        max_grad = float(jnp.max(jnp.abs(grad)))
        grad_norms.append((name, grad.shape, grad_norm, max_grad))

    grad_norms.sort(key=lambda x: x[2], reverse=True)

    # Print top 20 worst gradients
    for name, shape, grad_norm, max_grad in grad_norms[:20]:
        print(f"{name:<50} {str(shape):<20} {grad_norm:<15.2f} {max_grad:<15.6f}")

    # Total gradient norm
    total_grad_norm = float(jnp.sqrt(sum(g[2]**2 for g in grad_norms)))
    print(f"\n{'TOTAL':<50} {'':<20} {total_grad_norm:<15.2f}")

    # Identify culprits
    print(f"\n" + "="*80)
    print(" ANALYSIS")
    print("="*80)

    # Check if output_head is the problem
    output_head_grads = [g for g in grad_norms if 'output_head' in g[0]]
    if output_head_grads:
        print(f"\nOutput head gradients:")
        for name, shape, grad_norm, max_grad in output_head_grads:
            print(f"  {name}: norm={grad_norm:.2f}, max={max_grad:.6f}")

    # Check embeddings
    embedding_grads = [g for g in grad_norms if 'embedding' in g[0].lower()]
    if embedding_grads:
        print(f"\nEmbedding gradients:")
        for name, shape, grad_norm, max_grad in embedding_grads:
            print(f"  {name}: norm={grad_norm:.2f}, max={max_grad:.6f}")

    # Check blocks
    block_grads = [g for g in grad_norms if 'block_' in g[0]]
    if block_grads:
        # Group by block number
        blocks = {}
        for name, shape, grad_norm, max_grad in block_grads:
            block_num = name.split('block_')[1].split('.')[0] if 'block_' in name else 'unknown'
            if block_num not in blocks:
                blocks[block_num] = []
            blocks[block_num].append((name, grad_norm))

        print(f"\nPer-block total gradient norms:")
        for block_num in sorted(blocks.keys()):
            block_total = jnp.sqrt(sum(g[1]**2 for g in blocks[block_num]))
            print(f"  Block {block_num}: {block_total:.2f}")


if __name__ == "__main__":
    analyze_layer_gradients()
