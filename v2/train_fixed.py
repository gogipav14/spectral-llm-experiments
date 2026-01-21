#!/usr/bin/env python3
"""
FIXED Training Script with Variance Scaling

This version patches nn.Dense BEFORE model creation to add 1/sqrt(N) variance scaling.
This prevents the gradient explosion that occurs without proper initialization.

Key Fix:
    import sys
    sys.path.insert(0, '../phase1_foundation/core')
    from variance_scaled_dense import patch_flax_dense
    patch_flax_dense()  # <-- THIS IS CRITICAL

Then the rest is identical to train.py.
"""

import os
import sys
import time
import argparse
from pathlib import Path
from datetime import datetime
import jax
import jax.numpy as jnp
from tqdm import tqdm
import json

# CRITICAL FIX: Patch nn.Dense AND nn.Embed with variance scaling BEFORE any model imports!
sys.path.insert(0, str(Path(__file__).parent.parent / 'phase1_foundation' / 'core'))
from variance_scaled_dense import patch_flax_dense
from variance_scaled_embed import patch_flax_embed
patch_flax_dense()  # This MUST come before importing any model code!
patch_flax_embed()  # Embeddings also need variance scaling!

# Add phase directories to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'phase1_foundation' / 'core'))
sys.path.insert(0, str(Path(__file__).parent.parent / 'phase3_training'))

from spectral_llm import SpectralLLM
from config import SpectralLLMConfig
from training_utils import (
    create_train_state,
    train_step,
    eval_step,
    save_checkpoint
)
from data_utils import TinyStoriesDataLoader, get_data_stats


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Spectral-LLM-125M (FIXED)')

    # Training parameters
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size (default: 4)')
    parser.add_argument('--seq_length', type=int, default=512,
                        help='Sequence length (default: 512)')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Peak learning rate (default: 1e-4)')
    parser.add_argument('--num_epochs', type=int, default=1,
                        help='Number of epochs (default: 1)')

    # Regularization
    parser.add_argument('--lambda_separation', type=float, default=0.01,
                        help='Separation loss weight (default: 0.01)')
    parser.add_argument('--lambda_sparsity', type=float, default=0.001,
                        help='Sparsity loss weight (default: 0.001)')

    # Checkpointing
    parser.add_argument('--checkpoint_dir', type=str, default='./v2_checkpoints',
                        help='Checkpoint directory (default: ./v2_checkpoints)')
    parser.add_argument('--checkpoint_every', type=int, default=1000,
                        help='Save checkpoint every N steps (default: 1000)')
    parser.add_argument('--eval_every', type=int, default=500,
                        help='Evaluate every N steps (default: 500)')

    # Resume training
    parser.add_argument('--resume_from', type=str, default=None,
                        help='Resume from checkpoint (default: None)')

    # Training stages
    parser.add_argument('--stage1_steps', type=int, default=None,
                        help='Stage 1 steps (default: 10%% of total)')
    parser.add_argument('--stage2_steps', type=int, default=None,
                        help='Stage 2 steps (default: 30%% of total)')

    # Misc
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--log_file', type=str, default='v2_training.log',
                        help='Log file path (default: v2_training.log)')
    parser.add_argument('--max_examples', type=int, default=None,
                        help='Max examples to use for quick testing (default: None, use all)')

    return parser.parse_args()


def setup_logging(log_file):
    """Setup logging to file and console."""
    class Logger:
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.log = open(filename, 'a')

        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
            self.log.flush()

        def flush(self):
            self.terminal.flush()
            self.log.flush()

    sys.stdout = Logger(log_file)
    sys.stderr = Logger(log_file)


def print_header():
    """Print training header."""
    print("="*80)
    print(" SPECTRAL-LLM-125M TRAINING (V2 - VARIANCE SCALING FIXED)")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"JAX devices: {jax.devices()}")
    print()
    print("CRITICAL FIXES:")
    print("  ✓ Variance scaling: 1/sqrt(N) applied to ALL dense layers")
    print("  ✓ CFD gradient control: Van Leer flux limiter active")
    print("  ✓ WHT isometric normalization: Energy conservation enabled")
    print()


def print_config(args, config, train_loader, val_loader):
    """Print training configuration."""
    train_stats = get_data_stats(train_loader)
    val_stats = get_data_stats(val_loader)

    print("CONFIGURATION:")
    print(f"  Model: Spectral-LLM-125M")
    print(f"  Hidden dim: {config.hidden_dim}")
    print(f"  Layers: {config.num_layers}")
    print(f"  Vocab size: {config.vocab_size:,}")
    print()

    print("TRAINING:")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Sequence length: {args.seq_length}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Epochs: {args.num_epochs}")
    print()

    print("DATA:")
    print(f"  Train sequences: {train_stats['num_sequences']:,}")
    print(f"  Train batches: {train_stats['num_batches']:,}")
    print(f"  Train tokens: {train_stats['total_tokens']:,}")
    print(f"  Val sequences: {val_stats['num_sequences']:,}")
    print(f"  Val batches: {val_stats['num_batches']:,}")
    print()

    print("REGULARIZATION:")
    print(f"  Separation weight (λ): {args.lambda_separation}")
    print(f"  Sparsity weight (λ): {args.lambda_sparsity}")
    print()


def train_epoch(
    state,
    model,
    config,
    train_loader,
    val_loader,
    args,
    epoch,
    total_batches
):
    """
    Train for one epoch with 3-stage protocol.

    Returns:
        Updated training state
    """
    # Determine training stage based on progress
    stage1_steps = args.stage1_steps or (total_batches // 10)  # 10%
    stage2_steps = args.stage2_steps or (3 * total_batches // 10)  # 30%

    # Progress bar
    pbar = tqdm(
        train_loader.get_batch_iterator(shuffle=True, seed=args.seed + epoch),
        total=len(train_loader),
        desc=f"Epoch {epoch+1}/{args.num_epochs}",
        ncols=120
    )

    for batch_idx, batch in enumerate(pbar):
        step = state.step

        # Determine current training stage
        if step < stage1_steps:
            stage = 1
            stage_name = "Warmup"
        elif step < stage1_steps + stage2_steps:
            stage = 2
            stage_name = "Binary"
        else:
            stage = 3
            stage_name = "Refine"

        # Update state's training stage if changed
        if state.training_stage != stage:
            state = state.replace(training_stage=stage)
            print(f"\n>>> Entering Stage {stage}: {stage_name} <<<\n")

        # Training step
        state, metrics = train_step(
            state,
            batch,
            model,
            config,
            lambda_separation=args.lambda_separation,
            lambda_sparsity=args.lambda_sparsity
        )

        # Update progress bar
        pbar.set_postfix({
            'stage': stage,
            'loss': f"{metrics['loss']:.4f}",
            'ce': f"{metrics['ce_loss']:.4f}",
            'grad': f"{metrics['grad_norm']:.1f}"
        })

        # Evaluation
        if (step + 1) % args.eval_every == 0:
            eval_losses = []
            eval_pbar = tqdm(
                val_loader.get_batch_iterator(shuffle=False),
                total=min(50, len(val_loader)),  # Limit eval batches
                desc="Evaluating",
                leave=False,
                ncols=100
            )

            for eval_batch in eval_pbar:
                eval_metrics = eval_step(state, eval_batch, model)
                eval_losses.append(eval_metrics['eval_loss'])

                if len(eval_losses) >= 50:  # Limit to 50 batches
                    break

            avg_eval_loss = jnp.mean(jnp.array(eval_losses))
            avg_ppl = jnp.exp(avg_eval_loss)

            print(f"\n[Step {step+1}] Eval Loss: {avg_eval_loss:.4f}, PPL: {avg_ppl:.2f}\n")

            # Save best model
            if avg_eval_loss < state.best_val_loss:
                state = state.replace(best_val_loss=float(avg_eval_loss))
                save_checkpoint(state, args.checkpoint_dir, step=-1)  # Best model
                print(f"  ✓ New best model saved (PPL: {avg_ppl:.2f})")

        # Checkpoint saving
        if (step + 1) % args.checkpoint_every == 0:
            save_checkpoint(state, args.checkpoint_dir, step=step+1)

    return state


def main():
    """Main training function."""
    args = parse_args()

    # Setup
    setup_logging(args.log_file)
    print_header()

    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Save args
    with open(os.path.join(args.checkpoint_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Load data
    print("LOADING DATA...")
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
        max_examples=min(args.max_examples, 1000) if args.max_examples else None
    )
    print()

    # Create model
    print("CREATING MODEL...")
    config = SpectralLLMConfig()
    model = SpectralLLM(config=config)

    # Create training state
    rng = jax.random.PRNGKey(args.seed)
    state = create_train_state(
        model,
        config,
        learning_rate=args.learning_rate,
        rng=rng
    )
    print(f"  ✓ Model initialized ({state.step} steps)")
    print()

    # Print configuration
    print_config(args, config, train_loader, val_loader)

    # Calculate total steps
    total_batches = len(train_loader) * args.num_epochs
    print(f"TRAINING PLAN:")
    print(f"  Total steps: {total_batches:,}")
    print(f"  Stage 1 (Warmup): {total_batches // 10:,} steps (10%)")
    print(f"  Stage 2 (Binary): {3 * total_batches // 10:,} steps (30%)")
    print(f"  Stage 3 (Refine): {6 * total_batches // 10:,} steps (60%)")
    print()

    # Estimate training time
    tokens_per_batch = args.batch_size * args.seq_length
    total_tokens = total_batches * tokens_per_batch
    estimated_throughput = 250  # tokens/sec on RTX 5060
    estimated_hours = total_tokens / estimated_throughput / 3600

    print(f"TIME ESTIMATE:")
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  Estimated throughput: {estimated_throughput} tokens/sec")
    print(f"  Estimated training time: {estimated_hours:.1f} hours ({estimated_hours/24:.1f} days)")
    print()

    print("="*80)
    print(" STARTING TRAINING")
    print("="*80)
    print()

    # Training loop
    start_time = time.time()

    for epoch in range(args.num_epochs):
        state = train_epoch(
            state,
            model,
            config,
            train_loader,
            val_loader,
            args,
            epoch,
            total_batches
        )

        # Update epoch counter
        state = state.replace(epoch=epoch+1)

    # Final save
    save_checkpoint(state, args.checkpoint_dir, step=-2)  # Final model

    # Training summary
    elapsed_time = time.time() - start_time
    print()
    print("="*80)
    print(" TRAINING COMPLETE")
    print("="*80)
    print(f"Total time: {elapsed_time/3600:.2f} hours ({elapsed_time/86400:.2f} days)")
    print(f"Final step: {state.step}")
    print(f"Final epoch: {state.epoch}")
    print(f"Best val loss: {state.best_val_loss:.4f}")
    print(f"Best val PPL: {jnp.exp(state.best_val_loss):.2f}")
    print()
    print(f"Checkpoints saved to: {args.checkpoint_dir}")
    print(f"  - checkpoint_-1.pkl: Best model")
    print(f"  - checkpoint_-2.pkl: Final model")
    print()


if __name__ == "__main__":
    main()
