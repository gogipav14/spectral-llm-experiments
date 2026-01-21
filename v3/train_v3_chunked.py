#!/usr/bin/env python3
"""
V3 Training with Chunked GPU Loading
Keeps data in CPU RAM, loads 7.5GB chunks to GPU at a time
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'core'))

import os
import pickle
from datetime import datetime
import numpy as np

import jax
import jax.numpy as jnp
import optax

from spectral_binary_llm import SpectralBinaryLLM
from data_utils import TinyStoriesDataLoader


def save_checkpoint(checkpoint_dir, step, params, best_val_loss, model_config):
    """Save checkpoint with model config."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint = {
        'step': step,
        'params': params,
        'best_val_loss': best_val_loss,
        'model_config': model_config,
        'timestamp': datetime.now().isoformat()
    }

    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_{step}.pkl')
    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint, f)

    best_path = os.path.join(checkpoint_dir, 'best_checkpoint.pkl')
    with open(best_path, 'wb') as f:
        pickle.dump(checkpoint, f)


def main():
    print("="*80)
    print(" V3 SPECTRAL BINARY LLM - CHUNKED GPU TRAINING")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Config (proven from V2)
    vocab_size = 50257
    hidden_dim = 512
    num_layers = 6
    num_heads = 8
    max_seq_len = 512
    use_spectral = False

    batch_size = 32
    num_steps = 10000
    eval_every = 500
    save_every = 2000

    learning_rate = 1e-3
    warmup_steps = 1000
    weight_decay = 0.01

    checkpoint_dir = "checkpoints"

    # Chunked loading config
    # Account for model + optimizer + activations (~5-6GB)
    # Only use ~1.5GB for data chunks
    chunk_size_gb = 1.5
    bytes_per_batch = batch_size * max_seq_len * 4  # int32 = 4 bytes
    batches_per_chunk = int((chunk_size_gb * 1024**3) / bytes_per_batch)

    print(f"Checkpoint dir: {checkpoint_dir}")
    print(f"GPU chunk size: {chunk_size_gb}GB (~{batches_per_chunk} batches)")
    print()

    # Model config
    model_config = {
        'vocab_size': vocab_size,
        'hidden_dim': hidden_dim,
        'num_layers': num_layers,
        'num_heads': num_heads,
        'max_seq_len': max_seq_len,
        'use_spectral': use_spectral,
    }

    print("Creating model...")
    model = SpectralBinaryLLM(**model_config)
    print(f"  ✓ Model: {num_layers} layers, {hidden_dim} dim, Spatial mode")
    print()

    # Load data to CPU RAM
    print("Loading TinyStories dataset to CPU RAM...")
    train_loader = TinyStoriesDataLoader(
        batch_size=batch_size,
        seq_length=max_seq_len,
        split='train',
        max_examples=None
    )

    val_loader = TinyStoriesDataLoader(
        batch_size=batch_size,
        seq_length=max_seq_len,
        split='validation',
        max_examples=1000
    )

    print(f"  ✓ Train batches: {len(train_loader)}")
    print(f"  ✓ Val batches: {len(val_loader)}")
    print()

    # Pre-tokenize to CPU RAM (numpy arrays)
    print("Pre-loading all batches to CPU RAM...")
    train_batches_cpu = []
    for i, batch in enumerate(train_loader.get_batch_iterator(shuffle=True, seed=42, use_gpu_cache=False)):
        if (i + 1) % 5000 == 0:
            print(f"  Loaded {i+1}/{len(train_loader)} batches...")
        # Keep as numpy on CPU
        train_batches_cpu.append(np.array(batch['input_ids']))

    val_batches_cpu = []
    for batch in val_loader.get_batch_iterator(shuffle=False, use_gpu_cache=False):
        val_batches_cpu.append(np.array(batch['input_ids']))

    print(f"  ✓ All {len(train_batches_cpu)} train batches in CPU RAM")
    print(f"  ✓ All {len(val_batches_cpu)} val batches in CPU RAM")
    print()

    # Initialize
    print("Initializing parameters...")
    key = jax.random.PRNGKey(42)
    dummy_input = jnp.ones((1, max_seq_len), dtype=jnp.int32)
    variables = model.init(key, dummy_input, training=True)
    params = variables['params']

    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"  ✓ Parameters: {param_count:,}")
    print()

    # Optimizer
    print("Creating optimizer...")
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=num_steps,
        end_value=learning_rate * 0.1
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=schedule, weight_decay=weight_decay)
    )
    opt_state = optimizer.init(params)
    print(f"  ✓ Peak LR: {learning_rate}, Warmup: {warmup_steps}")
    print()

    # Training functions
    @jax.jit
    def train_step(params, opt_state, input_ids, target_ids):
        def loss_fn(params):
            logits = model.apply({'params': params}, input_ids, training=True)
            loss = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids)
            return jnp.mean(loss)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        grad_norm = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads)))

        return params, opt_state, loss, grad_norm

    @jax.jit
    def eval_step(params, input_ids, target_ids):
        logits = model.apply({'params': params}, input_ids, training=False)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids)
        return jnp.mean(loss)

    # Training loop
    print("="*80)
    print(" TRAINING (CHUNKED GPU LOADING)")
    print("="*80)
    print()

    best_val_loss = float('inf')
    num_chunks = (len(train_batches_cpu) + batches_per_chunk - 1) // batches_per_chunk

    for step in range(1, num_steps + 1):
        # Get batch index
        batch_idx = (step - 1) % len(train_batches_cpu)

        # Load chunk to GPU if starting new chunk
        chunk_idx = batch_idx // batches_per_chunk
        batch_in_chunk = batch_idx % batches_per_chunk

        if batch_in_chunk == 0:
            # Load new chunk to GPU
            chunk_start = chunk_idx * batches_per_chunk
            chunk_end = min(chunk_start + batches_per_chunk, len(train_batches_cpu))

            print(f"[Step {step}] Loading chunk {chunk_idx+1}/{num_chunks} to GPU ({chunk_end-chunk_start} batches)...")

            # Transfer chunk to GPU
            gpu_chunk = [jnp.array(train_batches_cpu[i]) for i in range(chunk_start, chunk_end)]

        # Get batch from current GPU chunk
        input_ids = gpu_chunk[batch_in_chunk]
        target_ids = jnp.roll(input_ids, -1, axis=1)

        # Train step
        params, opt_state, loss, grad_norm = train_step(params, opt_state, input_ids, target_ids)

        # Log
        if step % 100 == 0:
            print(f"[Step {step}] Loss: {float(loss):.4f}, Grad: {float(grad_norm):.2f}")

        # Evaluate
        if step % eval_every == 0:
            print(f"\nEvaluating at step {step}...")

            # Load val batches to GPU
            val_gpu = [jnp.array(b) for b in val_batches_cpu]

            val_losses = []
            for val_input in val_gpu:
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

    print()
    print("="*80)
    print(" TRAINING COMPLETE")
    print("="*80)
    print(f"Total steps: {num_steps}")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Best perplexity: {jnp.exp(best_val_loss):.2f}")
    print()


if __name__ == "__main__":
    main()
