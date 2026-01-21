#!/usr/bin/env python3
"""
Training with Checkpoint Saving for Generation Testing
"""

import sys
import os
from pathlib import Path
import argparse
import time
from datetime import datetime
import pickle

# Setup paths
sys.path.insert(0, str(Path(__file__).parent.parent / 'phase3_training'))

import jax
import jax.numpy as jnp
import optax
from tqdm import tqdm

# Import V3 model
sys.path.insert(0, str(Path(__file__).parent / 'core'))
from spectral_binary_llm import SpectralBinaryLLM

# Import existing TinyStories loader
from data_utils import TinyStoriesDataLoader


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train with checkpoints')

    # Model config - 71M params (PROVEN TO WORK!)
    parser.add_argument('--vocab_size', type=int, default=50257)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--num_layers', type=int, default=6)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--max_seq_len', type=int, default=512)

    # Training config - FULL 10K run for proper perplexity
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seq_length', type=int, default=128)
    parser.add_argument('--num_steps', type=int, default=10000)
    parser.add_argument('--eval_every', type=int, default=500)
    parser.add_argument('--log_every', type=int, default=100)
    parser.add_argument('--save_every', type=int, default=2000)

    # Optimization
    parser.add_argument('--peak_lr', type=float, default=1e-3)
    parser.add_argument('--warmup_steps', type=int, default=1000)
    parser.add_argument('--weight_decay', type=float, default=0.01)

    # Data - Use full dataset
    parser.add_argument('--max_examples', type=int, default=None)

    # Checkpoint
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')

    # Misc
    parser.add_argument('--seed', type=int, default=42)

    return parser.parse_args()


def save_checkpoint(checkpoint_dir, step, params, best_val_loss):
    """Save checkpoint to disk."""
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        'step': step,
        'params': params,
        'best_val_loss': best_val_loss
    }

    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_{step}.pkl')

    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint, f)

    # Also save as "best" if it's the best
    best_path = os.path.join(checkpoint_dir, 'best_checkpoint.pkl')
    with open(best_path, 'wb') as f:
        pickle.dump(checkpoint, f)

    print(f"  ✓ Checkpoint saved: {checkpoint_path}")


def create_optimizer(peak_lr, warmup_steps, total_steps, weight_decay):
    """Create optimizer with warmup schedule."""
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=peak_lr,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=peak_lr * 0.1
    )

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=schedule, weight_decay=weight_decay)
    )

    return optimizer


def train():
    """Main training function with checkpoint saving."""
    args = parse_args()

    print("="*80)
    print(" TRAINING WITH CHECKPOINT SAVING")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Checkpoint dir: {args.checkpoint_dir}")
    print()

    # Create model
    print("Creating model...")
    model = SpectralBinaryLLM(
        vocab_size=args.vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len,
        use_spectral=False  # Spatial mode (proven stable)
    )
    print(f"  ✓ Model: {args.num_layers} layers, {args.hidden_dim} dim")
    print()

    # Load data
    print("Loading TinyStories dataset...")
    train_loader = TinyStoriesDataLoader(
        batch_size=args.batch_size,
        seq_length=args.seq_length,
        split='train',
        max_examples=args.max_examples
    )

    val_loader = TinyStoriesDataLoader(
        batch_size=args.batch_size,
        seq_length=args.seq_length,
        split='validation',
        max_examples=1000
    )
    print(f"  ✓ Train batches: {len(train_loader)}")
    print(f"  ✓ Val batches: {len(val_loader)}")
    print()

    # Initialize
    print("Initializing parameters...")
    key = jax.random.PRNGKey(args.seed)
    first_batch = next(iter(train_loader.get_batch_iterator()))
    input_ids = first_batch['input_ids']

    variables = model.init(key, input_ids)
    params = variables['params']

    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"  ✓ Parameters: {param_count:,}")
    print()

    # Optimizer
    print("Creating optimizer...")
    optimizer = create_optimizer(
        peak_lr=args.peak_lr,
        warmup_steps=args.warmup_steps,
        total_steps=args.num_steps,
        weight_decay=args.weight_decay
    )
    opt_state = optimizer.init(params)
    print(f"  ✓ Peak LR: {args.peak_lr}, Warmup: {args.warmup_steps}")
    print()

    # Loss function
    @jax.jit
    def loss_fn(params, input_ids, target_ids):
        logits = model.apply({'params': params}, input_ids)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids)
        return jnp.mean(loss)

    # Training step
    @jax.jit
    def train_step(params, opt_state, input_ids, target_ids):
        loss, grads = jax.value_and_grad(loss_fn)(params, input_ids, target_ids)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss, grads

    # Training loop
    print("="*80)
    print(" TRAINING")
    print("="*80)
    print()

    start_time = time.time()
    best_val_loss = float('inf')
    step = 0
    epoch = 0

    while step < args.num_steps:
        epoch += 1

        pbar = tqdm(
            train_loader.get_batch_iterator(shuffle=True, seed=args.seed + epoch),
            desc=f"Epoch {epoch}",
            total=len(train_loader),
            ncols=100
        )

        for batch in pbar:
            if step >= args.num_steps:
                break

            # Training step
            input_ids = batch['input_ids']
            target_ids = jnp.roll(input_ids, -1, axis=1)

            params, opt_state, loss, grads = train_step(
                params, opt_state, input_ids, target_ids
            )

            # Gradient norm
            grad_norms = jax.tree_util.tree_map(lambda x: jnp.linalg.norm(x), grads)
            total_grad_norm = float(jnp.sqrt(sum(
                jax.tree_util.tree_leaves(
                    jax.tree_util.tree_map(lambda x: jnp.sum(x**2), grad_norms)
                )
            )))

            pbar.set_postfix({'loss': f"{float(loss):.4f}", 'grad': f"{total_grad_norm:.2f}"})

            # Logging
            if (step + 1) % args.log_every == 0:
                print(f"\n[Step {step+1}] Loss: {float(loss):.4f}, Grad: {total_grad_norm:.2f}")

            # Evaluation
            if (step + 1) % args.eval_every == 0:
                print(f"\nEvaluating at step {step+1}...")
                eval_losses = []

                for val_batch in val_loader.get_batch_iterator():
                    val_input = val_batch['input_ids']
                    val_target = jnp.roll(val_input, -1, axis=1)
                    val_loss = loss_fn(params, val_input, val_target)
                    eval_losses.append(float(val_loss))

                    if len(eval_losses) >= 50:
                        break

                avg_eval_loss = sum(eval_losses) / len(eval_losses)
                perplexity = jnp.exp(avg_eval_loss)

                print(f"  Val Loss: {avg_eval_loss:.4f}, Perplexity: {perplexity:.2f}")

                if avg_eval_loss < best_val_loss:
                    best_val_loss = avg_eval_loss
                    print(f"  ✓ New best model!")

            # Save checkpoint
            if (step + 1) % args.save_every == 0:
                print(f"\nSaving checkpoint at step {step+1}...")
                save_checkpoint(args.checkpoint_dir, step + 1, params, best_val_loss)

            step += 1

    # Final checkpoint
    print(f"\nSaving final checkpoint...")
    save_checkpoint(args.checkpoint_dir, step, params, best_val_loss)

    # Summary
    elapsed = time.time() - start_time
    print()
    print("="*80)
    print(" TRAINING COMPLETE")
    print("="*80)
    print(f"Total steps: {step}")
    print(f"Time: {elapsed/60:.1f} minutes")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Best perplexity: {jnp.exp(best_val_loss):.2f}")
    print()


if __name__ == "__main__":
    train()
