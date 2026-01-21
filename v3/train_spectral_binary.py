#!/usr/bin/env python3
"""
Train Spectral Binary LLM V3 on TinyStories

Uses variance-scaled binary weights for stable gradients.
Based on proven V2 configuration (71M params, 10k steps).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'core'))

import os
import time
import pickle
from datetime import datetime

import jax
import jax.numpy as jnp
import optax
from tqdm import tqdm

from spectral_binary_llm import SpectralBinaryLLM
from data_utils import TinyStoriesDataLoader


def save_checkpoint(checkpoint_dir, step, params, best_val_loss, model_config):
    """Save model checkpoint with architecture config for later loading."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint = {
        'step': step,
        'params': params,
        'best_val_loss': best_val_loss,
        'model_config': model_config,  # Save config for reconstruction
        'timestamp': datetime.now().isoformat()
    }

    # Save step checkpoint
    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_{step}.pkl')
    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint, f)

    # Save as best
    best_path = os.path.join(checkpoint_dir, 'best_checkpoint.pkl')
    with open(best_path, 'wb') as f:
        pickle.dump(checkpoint, f)

    print(f"  ✓ Checkpoint saved: {checkpoint_path}")


def load_checkpoint(checkpoint_path):
    """
    Load model checkpoint.

    Returns:
        dict with 'params', 'model_config', 'step', 'best_val_loss'
    """
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)
    return checkpoint


def main():
    print("="*80)
    print(" SPECTRAL BINARY LLM V3 TRAINING")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Configuration (proven from V2)
    vocab_size = 50257
    hidden_dim = 512
    num_layers = 6
    num_heads = 8
    max_seq_len = 512
    use_spectral = False  # Spatial mode (fast & stable)

    batch_size = 32
    num_steps = 10000
    eval_every = 500
    save_every = 2000

    learning_rate = 1e-3
    warmup_steps = 1000
    weight_decay = 0.01

    checkpoint_dir = "checkpoints"

    # Store model config for later loading
    model_config = {
        'vocab_size': vocab_size,
        'hidden_dim': hidden_dim,
        'num_layers': num_layers,
        'num_heads': num_heads,
        'max_seq_len': max_seq_len,
        'use_spectral': use_spectral,
    }

    print(f"Checkpoint dir: {checkpoint_dir}")
    print()

    # Model configuration
    print("Creating model...")
    model = SpectralBinaryLLM(**model_config)

    mode = "Spectral" if use_spectral else "Spatial"
    print(f"  ✓ Model: {num_layers} layers, {hidden_dim} dim, {mode} mode")

    # Load data
    print()
    print("Loading TinyStories dataset...")
    train_loader = TinyStoriesDataLoader(
        batch_size=batch_size,
        seq_length=max_seq_len,
        split='train',
        max_examples=None  # Use full dataset
    )

    val_loader = TinyStoriesDataLoader(
        batch_size=batch_size,
        seq_length=max_seq_len,
        split='validation',
        max_examples=1000  # Quick validation
    )
    print(f"  ✓ Train batches: {len(train_loader)}")
    print(f"  ✓ Val batches: {len(val_loader)}")

    # Initialize parameters
    print()
    print("Initializing parameters...")
    key = jax.random.PRNGKey(42)
    dummy_input = jnp.ones((1, max_seq_len), dtype=jnp.int32)
    variables = model.init(key, dummy_input, training=True)
    params = variables['params']

    # Count parameters
    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"  ✓ Parameters: {param_count:,}")

    # Pre-load data to GPU
    print()
    print("  Pre-loading data to GPU memory...")
    train_batches = []
    for i, batch in enumerate(train_loader.get_batch_iterator(shuffle=True, seed=42, use_gpu_cache=True)):
        if (i + 1) % 1000 == 0:
            print(f"    Cached {i+1}/{len(train_loader)} batches...")
        train_batches.append(batch)
    print(f"  ✓ All {len(train_batches)} batches cached on GPU")

    val_batches = []
    for batch in val_loader.get_batch_iterator(shuffle=False, use_gpu_cache=True):
        val_batches.append(batch)
    print(f"  ✓ Val batches cached: {len(val_batches)}")

    # Create optimizer
    print()
    print("Creating optimizer...")
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=num_steps,
        end_value=learning_rate * 0.1
    )
    optimizer = optax.adamw(learning_rate=schedule, weight_decay=weight_decay)
    opt_state = optimizer.init(params)
    print(f"  ✓ Peak LR: {learning_rate}, Warmup: {warmup_steps}")

    # Training loop
    print()
    print("="*80)
    print(" TRAINING")
    print("="*80)
    print()

    @jax.jit
    def train_step(params, opt_state, input_ids, target_ids):
        def loss_fn(params):
            logits = model.apply({'params': params}, input_ids, training=True)
            loss = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids)
            return jnp.mean(loss)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        # Gradient norm
        grad_norm = jnp.sqrt(sum(
            jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads)
        ))

        return params, opt_state, loss, grad_norm

    @jax.jit
    def eval_step(params, input_ids, target_ids):
        logits = model.apply({'params': params}, input_ids, training=False)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids)
        return jnp.mean(loss)

    best_val_loss = float('inf')
    step = 0

    for step in range(1, num_steps + 1):
        # Get batch
        batch_idx = (step - 1) % len(train_batches)
        batch = train_batches[batch_idx]
        input_ids = batch['input_ids']
        target_ids = jnp.roll(input_ids, -1, axis=1)

        # Train step
        params, opt_state, loss, grad_norm = train_step(
            params, opt_state, input_ids, target_ids
        )

        # Log
        if step % 100 == 0:
            print(f"[Step {step}] Loss: {float(loss):.4f}, Grad: {float(grad_norm):.2f}")

        # Evaluate
        if step % eval_every == 0:
            print(f"\nEvaluating at step {step}...")
            val_losses = []
            for val_batch in val_batches:
                val_input = val_batch['input_ids']
                val_target = jnp.roll(val_input, -1, axis=1)
                val_loss = eval_step(params, val_input, val_target)
                val_losses.append(float(val_loss))

            avg_val_loss = sum(val_losses) / len(val_losses)
            perplexity = jnp.exp(avg_val_loss)

            print(f"  Val Loss: {avg_val_loss:.4f}, Perplexity: {float(perplexity):.2f}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                print(f"  ✓ New best model!")

            print()

        # Save checkpoint
        if step % save_every == 0:
            print(f"Saving checkpoint at step {step}...")
            save_checkpoint(checkpoint_dir, step, params, best_val_loss, model_config)
            print()

    # Final save
    print("Saving final checkpoint...")
    save_checkpoint(checkpoint_dir, num_steps, params, best_val_loss, model_config)

    # Summary
    print()
    print("="*80)
    print(" TRAINING COMPLETE")
    print("="*80)
    print(f"Total steps: {num_steps}")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Best perplexity: {jnp.exp(best_val_loss):.2f}")
    print()
    print("To load the trained model:")
    print("  from train_spectral_binary import load_checkpoint")
    print("  checkpoint = load_checkpoint('checkpoints/best_checkpoint.pkl')")
    print("  params = checkpoint['params']")
    print("  config = checkpoint['model_config']")
    print()


if __name__ == "__main__":
    main()
