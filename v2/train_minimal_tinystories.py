#!/usr/bin/env python3
"""
Training Script for Minimal Binary LLM on TinyStories

This implements the Phase 3 Mission:
1. Variance scaling (already built into minimal_binary_llm.py)
2. TinyStories data loader (using existing data_utils.py)
3. Warmup schedule (optax.warmup_cosine_decay_schedule)

Expected behavior:
- Initial gradients: <1 (not 8.3M!)
- Loss: Should DECREASE (actual learning)
- Stable throughout training
"""

import sys
import os
from pathlib import Path
import argparse
import time
from datetime import datetime

# Setup paths
sys.path.insert(0, str(Path(__file__).parent.parent / 'phase3_training'))

import jax
import jax.numpy as jnp
import optax
from tqdm import tqdm

# Import our working model
from minimal_binary_llm import MinimalBinaryLLM

# Import existing TinyStories loader
from data_utils import TinyStoriesDataLoader


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Minimal Binary LLM on TinyStories')

    # Model config
    parser.add_argument('--vocab_size', type=int, default=50257, help='GPT-2 vocab size')
    parser.add_argument('--hidden_dim', type=int, default=512, help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=6, help='Number of layers')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--max_seq_len', type=int, default=512, help='Max sequence length')

    # Training config
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--seq_length', type=int, default=128, help='Sequence length')
    parser.add_argument('--num_steps', type=int, default=10000, help='Training steps')
    parser.add_argument('--eval_every', type=int, default=500, help='Eval frequency')
    parser.add_argument('--log_every', type=int, default=100, help='Log frequency')

    # Optimization (Phase 3: Warmup schedule)
    parser.add_argument('--peak_lr', type=float, default=1e-3, help='Peak learning rate')
    parser.add_argument('--warmup_steps', type=int, default=1000, help='Warmup steps')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')

    # Data
    parser.add_argument('--max_examples', type=int, default=None, help='Max examples for quick test')

    # Misc
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    return parser.parse_args()


def create_optimizer(peak_lr, warmup_steps, total_steps, weight_decay):
    """
    Create optimizer with warmup schedule (Phase 3 requirement).

    Args:
        peak_lr: Peak learning rate (1e-3 recommended)
        warmup_steps: Warmup steps (1000 recommended)
        total_steps: Total training steps
        weight_decay: Weight decay for AdamW

    Returns:
        optax optimizer with warmup + cosine decay
    """
    # Warmup + Cosine Decay schedule
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,  # Start from 0
        peak_value=peak_lr,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=peak_lr * 0.1  # Decay to 10% of peak
    )

    # Optimizer: Gradient clipping + AdamW with schedule
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),  # Clip at 1.0 (gradients already stable)
        optax.adamw(learning_rate=schedule, weight_decay=weight_decay)
    )

    return optimizer


def train():
    """Main training function."""
    args = parse_args()

    print("="*80)
    print(" TRAINING: Minimal Binary LLM on TinyStories")
    print(" Phase 3: Variance Scaling + Real Data + Warmup Schedule")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Create model
    print("Creating model...")
    model = MinimalBinaryLLM(
        vocab_size=args.vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len
    )
    print(f"  ✓ Model: {args.num_layers} layers, {args.hidden_dim} dim, {args.num_heads} heads")
    print(f"  ✓ Variance scaling: Built into every layer")
    print()

    # Load TinyStories data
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
        max_examples=1000  # Limit validation
    )
    print(f"  ✓ Train batches: {len(train_loader)}")
    print(f"  ✓ Val batches: {len(val_loader)}")
    print()

    # Initialize model
    print("Initializing parameters...")
    key = jax.random.PRNGKey(args.seed)

    # Get first batch to initialize
    first_batch = next(iter(train_loader.get_batch_iterator()))
    input_ids = first_batch['input_ids']

    variables = model.init(key, input_ids)
    params = variables['params']

    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"  ✓ Parameters: {param_count:,}")
    print()

    # Create optimizer with warmup schedule (Phase 3)
    print("Creating optimizer with warmup schedule...")
    optimizer = create_optimizer(
        peak_lr=args.peak_lr,
        warmup_steps=args.warmup_steps,
        total_steps=args.num_steps,
        weight_decay=args.weight_decay
    )
    opt_state = optimizer.init(params)
    print(f"  ✓ Peak LR: {args.peak_lr}")
    print(f"  ✓ Warmup steps: {args.warmup_steps}")
    print(f"  ✓ Total steps: {args.num_steps}")
    print()

    # Define loss function
    @jax.jit
    def loss_fn(params, input_ids, target_ids):
        """Cross-entropy loss for language modeling."""
        logits = model.apply({'params': params}, input_ids)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids)
        return jnp.mean(loss)

    # Define training step
    @jax.jit
    def train_step(params, opt_state, input_ids, target_ids):
        """Single training step."""
        loss, grads = jax.value_and_grad(loss_fn)(params, input_ids, target_ids)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss, grads

    # Training loop
    print("="*80)
    print(" STARTING TRAINING")
    print("="*80)
    print()

    start_time = time.time()
    best_val_loss = float('inf')

    step = 0
    epoch = 0

    try:
        while step < args.num_steps:
            # Training epoch
            epoch += 1
            epoch_losses = []
            epoch_grad_norms = []

            pbar = tqdm(
                train_loader.get_batch_iterator(shuffle=True, seed=args.seed + epoch),
                desc=f"Epoch {epoch}",
                total=len(train_loader),
                ncols=100
            )

            for batch in pbar:
                if step >= args.num_steps:
                    break

                # Get input and target
                input_ids = batch['input_ids']
                # Target is shifted input (next token prediction)
                target_ids = jnp.roll(input_ids, -1, axis=1)

                # Training step
                params, opt_state, loss, grads = train_step(
                    params, opt_state, input_ids, target_ids
                )

                # Compute gradient norm
                grad_norms = jax.tree_util.tree_map(lambda x: jnp.linalg.norm(x), grads)
                total_grad_norm = float(jnp.sqrt(sum(
                    jax.tree_util.tree_leaves(
                        jax.tree_util.tree_map(lambda x: jnp.sum(x**2), grad_norms)
                    )
                )))

                epoch_losses.append(float(loss))
                epoch_grad_norms.append(total_grad_norm)

                # Update progress bar
                pbar.set_postfix({
                    'loss': f"{float(loss):.4f}",
                    'grad': f"{total_grad_norm:.2f}"
                })

                # Logging
                if (step + 1) % args.log_every == 0:
                    avg_loss = sum(epoch_losses[-100:]) / min(100, len(epoch_losses))
                    avg_grad = sum(epoch_grad_norms[-100:]) / min(100, len(epoch_grad_norms))
                    print(f"\n[Step {step+1}] Loss: {avg_loss:.4f}, Grad: {avg_grad:.2f}")

                # Evaluation
                if (step + 1) % args.eval_every == 0:
                    print(f"\nEvaluating at step {step+1}...")
                    eval_losses = []

                    for val_batch in val_loader.get_batch_iterator():
                        val_input = val_batch['input_ids']
                        val_target = jnp.roll(val_input, -1, axis=1)
                        val_loss = loss_fn(params, val_input, val_target)
                        eval_losses.append(float(val_loss))

                        if len(eval_losses) >= 50:  # Limit eval batches
                            break

                    avg_eval_loss = sum(eval_losses) / len(eval_losses)
                    perplexity = jnp.exp(avg_eval_loss)

                    print(f"  Val Loss: {avg_eval_loss:.4f}")
                    print(f"  Perplexity: {perplexity:.2f}")

                    if avg_eval_loss < best_val_loss:
                        best_val_loss = avg_eval_loss
                        print(f"  ✓ New best model!")

                step += 1

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")

    # Final summary
    elapsed_time = time.time() - start_time
    print()
    print("="*80)
    print(" TRAINING COMPLETE")
    print("="*80)
    print(f"Total steps: {step}")
    print(f"Total time: {elapsed_time/3600:.2f} hours")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Best perplexity: {jnp.exp(best_val_loss):.2f}")
    print()


if __name__ == "__main__":
    train()
