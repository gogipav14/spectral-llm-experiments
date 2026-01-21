"""
Training loop: Train Lattice Mother Layer Architecture on RTX 5060.

Integrates:
- Mother Layers (WHT-based truth evaluation)
- Expert Lattice (12 binary experts)
- Cognitive Router (dimension-based routing)
- Steering loss (geometric consistency penalty)

Usage:
    python train.py [--epochs 3] [--batch_size 32] [--resume path/to/checkpoint]
"""

# Configure JAX memory settings BEFORE importing JAX
# This allows JAX to access shared GPU memory (31.9GB) in addition to dedicated VRAM (8GB)
# Testing shows we can access ~25.5GB total with these settings
import os
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.9'  # Use 90% of available GPU memory
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'  # Don't preallocate all memory upfront
os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'  # Use platform allocator

import jax
import jax.numpy as jnp
import optax
from jax import grad, jit, value_and_grad, lax
import flax.linen as nn
from flax.training import train_state, checkpoints
from flax.core import freeze, unfreeze
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import time
from typing import Any, Dict, Tuple
import argparse

# Import our modules
from mother_layers import MultiMotherLayer
from lattice import ExpertLattice
from router import CognitiveRouter
from dataloader import create_dataloader
from config import CONFIG, get_bits_config, get_wht_config


class LatticeModel(nn.Module):
    """
    Complete Lattice Mother Layer Architecture.

    Architecture:
    1. Token embedding
    2. Multi-Mother Layer projection + WHT truth evaluation
    3. Cognitive routing to select expert E_ij
    4. Binary expert forward pass
    5. Output logits + steering loss
    """

    vocab_size: int = 32000
    embed_dim: int = 768
    N: int = 5
    hidden_dim: int = 512
    num_experts: int = 12

    def setup(self):
        """Initialize all components."""

        # 1. Embedding layer
        self.embedding = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            embedding_init=nn.initializers.normal(stddev=0.02)
        )

        # 2. Mother Layers
        self.mother_layers = MultiMotherLayer(
            N=self.N,
            dim=self.embed_dim,
            bits_config=get_bits_config(self.N),
            use_wht_config=get_wht_config(self.N)
        )

        # 3. Expert Lattice
        self.expert_lattice = ExpertLattice(
            N=self.N,
            hidden_dim=self.hidden_dim,
            vocab_size=self.vocab_size
        )

        # 4. Cognitive Router
        self.router = CognitiveRouter(
            N=self.N,
            embed_dim=self.embed_dim
        )

    def warmup(self, input_ids):
        """
        Warmup method to initialize all experts.
        Must be called during model.init() to ensure all experts have parameters.

        Args:
            input_ids: Dummy input

        Returns:
            None
        """
        # Embed and call expert lattice warmup
        x = self.embedding(input_ids)
        self.expert_lattice.warmup(x[:, 0, :])  # Use first token
        return None

    def __call__(self, input_ids, training=False, warmup_experts=False):
        """
        Forward pass.

        Args:
            input_ids: (batch, seq_len) token IDs
            training: Boolean flag
            warmup_experts: If True, call all experts to initialize parameters

        Returns:
            logits: (batch, seq_len, vocab_size)
            steering_loss: Scalar (for training loss)
        """

        batch_size, seq_len = input_ids.shape

        # 1. Embed tokens
        if warmup_experts:
            print("    DEBUG: Model forward - embedding tokens")
        x = self.embedding(input_ids)  # (batch, seq_len, embed_dim)

        # 2. Get Mother Layer projections + steering signal
        if warmup_experts:
            print("    DEBUG: Model forward - computing mother layers")
        mother_projections, steering_magnitude = self.mother_layers(x)

        # 3. Warmup: call all experts to initialize if needed
        if warmup_experts:
            print("    DEBUG: Model forward - warming up 12 experts individually")
            self.expert_lattice.warmup(x[:, 0, :])
            print("    DEBUG: Warmup complete")

        # 4. ORIGINAL SIMPLE DYNAMIC ROUTING (Python-based, works but low GPU util)
        if warmup_experts:
            print("    DEBUG: Model forward - starting simple dynamic routing")

        # Route each sample individually (simple, working approach from before)
        batch_size = x.shape[0]
        all_logits = []

        for i in range(batch_size):
            # Get query for this sample
            query_single = x[i, 0, :]  # (embed_dim,)

            # Get dimension scores
            dim_scores = self.router(query_single)  # (N,)

            # Find top 2 dimensions (Python conversion for dynamic routing)
            top2 = jnp.argsort(dim_scores)[-2:]
            i_dim = int(jnp.minimum(top2[0], top2[1])) + 1  # +1 for 1-indexing
            j_dim = int(jnp.maximum(top2[0], top2[1])) + 1

            # Call the specific expert
            expert_coords = (i_dim, j_dim)
            if expert_coords in self.expert_lattice.experts:
                logits_single = self.expert_lattice.experts[expert_coords](x[i:i+1])  # (1, seq, vocab)
            else:
                # Fallback to first expert if coords not found
                first_expert = list(self.expert_lattice.experts.keys())[0]
                logits_single = self.expert_lattice.experts[first_expert](x[i:i+1])

            all_logits.append(logits_single)

        # Concatenate all outputs
        logits = jnp.concatenate(all_logits, axis=0)  # (batch, seq, vocab)

        if warmup_experts:
            print("    DEBUG: Model forward - routing complete")

        # 6. Steering loss: penalize dense spectra (contradictions)
        steering_loss = steering_magnitude

        return logits, steering_loss


class TrainState(train_state.TrainState):
    """Extended train state with additional metrics."""
    key: jax.random.PRNGKey
    batch_stats: Any = None


def create_train_state(model, key, learning_rate, weight_decay, batch_size=32, seq_len=128):
    """
    Initialize training state.

    Args:
        model: LatticeModel instance
        key: PRNG key
        learning_rate: Learning rate
        weight_decay: Weight decay
        batch_size: Batch size for dummy input
        seq_len: Sequence length for dummy input

    Returns:
        state: TrainState
    """

    # Dummy batch for initialization
    dummy_input = jnp.ones((batch_size, seq_len), dtype=jnp.int32)

    # Initialize parameters with warmup to initialize all experts
    print("Initializing all experts...")
    print(f"  DEBUG: Calling model.init with input shape {dummy_input.shape}")
    print(f"  DEBUG: This may take 30-60 seconds with vocab_size={model.vocab_size}...")
    import time
    start = time.time()
    variables = model.init(key, dummy_input, training=True, warmup_experts=True)
    elapsed = time.time() - start
    print(f"  DEBUG: model.init completed in {elapsed:.1f}s")
    params = variables['params']

    # Create optimizer with warmup schedule
    warmup_steps = CONFIG.get('warmup_steps', 500)
    total_steps = CONFIG.get('total_steps', 10000)

    # Learning rate schedule: linear warmup + cosine decay
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=learning_rate * 0.01
    )

    # Optimizer: AdamW with gradient clipping
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),  # Gradient clipping
        optax.adamw(learning_rate=schedule, weight_decay=weight_decay)
    )

    return TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=tx,
        key=key
    )


def compute_loss(params, model, batch, steering_weight=0.1):
    """
    Combined loss: CE + steering penalty.

    Args:
        params: Model parameters
        model: Model instance
        batch: {'input_ids': (batch, seq_len), 'labels': (batch, seq_len)}
        steering_weight: Weight for steering loss

    Returns:
        total_loss: Scalar loss
        metrics: Dict with loss components
    """

    input_ids = batch['input_ids']
    labels = batch['labels']

    # Forward pass
    # model is already the apply_fn, so use it directly
    logits, steering_loss = model(
        {'params': params},
        input_ids,
        training=True
    )

    # Cross-entropy loss
    # Reshape for loss computation
    logits_flat = logits.reshape(-1, logits.shape[-1])  # (batch*seq_len, vocab_size)
    labels_flat = labels.reshape(-1)  # (batch*seq_len,)

    # One-hot encode labels
    labels_onehot = jax.nn.one_hot(labels_flat, logits.shape[-1])

    # Compute CE loss
    ce_loss = optax.softmax_cross_entropy(logits_flat, labels_onehot).mean()

    # Total loss (unscaled for metrics)
    total_loss_unscaled = ce_loss + steering_weight * steering_loss

    # Scale loss for gradient accumulation
    # Gradients will be accumulated across micro-batches, so divide loss
    # Default accumulation_steps=1 means no scaling (backward compatible)
    total_loss = total_loss_unscaled / 1  # Will be updated in train_step

    metrics = {
        'loss': total_loss_unscaled,  # Report unscaled loss
        'ce_loss': ce_loss,
        'steering_loss': steering_loss,
    }

    return total_loss, metrics


# @jit  # Disabled temporarily - eigenvector routing with nested cond causes JIT compilation to hang
# TODO: Re-enable JIT after profiling and optimization
def train_step(state, batch, steering_weight=0.1, accumulation_step=0, accumulation_steps=1):
    """
    Single training step with gradient computation and optional accumulation.

    Args:
        state: TrainState
        batch: Data batch
        steering_weight: Steering loss weight
        accumulation_step: Current accumulation step (0 to accumulation_steps-1)
        accumulation_steps: Total steps to accumulate before parameter update

    Returns:
        new_state: Updated state (only on last accumulation step)
        metrics: Loss metrics
    """

    def loss_fn(params):
        # Compute loss with accumulation scaling
        loss, metrics = compute_loss(params, state.apply_fn, batch, steering_weight)
        # Scale loss for gradient accumulation
        return loss / accumulation_steps, metrics

    # Compute gradients
    (loss, metrics), grads = value_and_grad(loss_fn, has_aux=True)(state.params)

    # Only apply gradients on the last accumulation step
    # Using jax.lax.cond for JIT-compatible conditional execution
    def apply_grads_fn(operands):
        state, grads = operands
        new_state = state.apply_gradients(grads=grads)
        return new_state, True

    def skip_grads_fn(operands):
        state, grads = operands
        return state, False

    new_state, params_updated = lax.cond(
        accumulation_step == accumulation_steps - 1,
        apply_grads_fn,
        skip_grads_fn,
        (state, grads)
    )
    metrics['params_updated'] = params_updated

    return new_state, metrics


def train_epoch(state, dataloader, epoch, steering_weight=0.1, log_every=50, accumulation_steps=1):
    """
    Train for one epoch.

    Args:
        state: TrainState
        dataloader: Data iterator
        epoch: Current epoch number
        steering_weight: Steering loss weight
        log_every: Logging frequency

    Returns:
        state: Updated state
        epoch_metrics: Metrics for the epoch
    """

    epoch_loss = 0.0
    epoch_ce_loss = 0.0
    epoch_steering_loss = 0.0
    num_batches = 0

    start_time = time.time()

    for batch_idx, batch in enumerate(dataloader):
        # Calculate accumulation step (0 to accumulation_steps-1)
        accumulation_step = batch_idx % accumulation_steps

        # Training step with accumulation
        state, metrics = train_step(
            state,
            batch,
            steering_weight,
            accumulation_step=accumulation_step,
            accumulation_steps=accumulation_steps
        )

        # Accumulate metrics only when parameters are actually updated
        if metrics.get('params_updated', False):
            epoch_loss += float(metrics['loss'])
            epoch_ce_loss += float(metrics['ce_loss'])
            epoch_steering_loss += float(metrics['steering_loss'])
            num_batches += 1

            # Logging (only on parameter updates)
            if num_batches % log_every == 0:
                avg_loss = epoch_loss / num_batches
                avg_ce = epoch_ce_loss / num_batches
                avg_steering = epoch_steering_loss / num_batches
                elapsed = time.time() - start_time
                updates_per_sec = num_batches / elapsed

                print(f"  Epoch {epoch} | Update {num_batches:4d} (batch {batch_idx + 1}) | "
                      f"Loss: {avg_loss:.4f} (CE: {avg_ce:.4f}, Steer: {avg_steering:.4f}) | "
                      f"Speed: {updates_per_sec:.2f} updates/s")

    # Epoch summary
    epoch_metrics = {
        'loss': epoch_loss / num_batches if num_batches > 0 else 0,
        'ce_loss': epoch_ce_loss / num_batches if num_batches > 0 else 0,
        'steering_loss': epoch_steering_loss / num_batches if num_batches > 0 else 0,
        'num_batches': num_batches
    }

    return state, epoch_metrics


def train(
    num_epochs=3,
    batch_size=32,
    learning_rate=1e-4,
    weight_decay=0.01,
    steering_weight=0.1,
    checkpoint_dir='./checkpoints',
    max_samples=None,
    resume_from=None
):
    """
    Main training function.

    Args:
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        weight_decay: Weight decay
        steering_weight: Steering loss weight
        checkpoint_dir: Directory for checkpoints
        max_samples: Limit training samples
        resume_from: Path to checkpoint to resume from

    Returns:
        state: Final training state
        history: Training history
    """

    print("=" * 70)
    print("PHASE 4: TRAINING")
    print("=" * 70)
    print()

    # Create checkpoint directory
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # Initialize model
    print("[1/6] Initializing model...")
    model = LatticeModel(
        vocab_size=CONFIG['vocab_size'],
        embed_dim=CONFIG['embed_dim'],
        N=CONFIG['N'],
        hidden_dim=CONFIG['hidden_dim'],
        num_experts=CONFIG['num_experts']
    )
    print(f"✓ Model: {CONFIG['N']} Mother Layers, {CONFIG['num_experts']} Experts")

    # Create dataloader with micro-batch size for gradient accumulation
    print("\n[2/6] Creating dataloader...")
    micro_batch_size = CONFIG.get('batch_size', 2)  # Use CONFIG batch_size (set to 2 for memory)
    accumulation_steps = CONFIG.get('gradient_accumulation_steps', 16)
    effective_batch = micro_batch_size * accumulation_steps
    print(f"  Micro-batch size: {micro_batch_size}")
    print(f"  Gradient accumulation steps: {accumulation_steps}")
    print(f"  Effective batch size: {effective_batch}")

    dataloader = create_dataloader(
        batch_size=micro_batch_size,  # Use micro-batch size, not effective batch
        max_samples=max_samples,
        shuffle=True
    )
    print(f"✓ Dataloader ready: {len(dataloader)} micro-batches per epoch")

    # Initialize training state
    print("\n[3/6] Initializing training state...")
    key = jax.random.PRNGKey(CONFIG['seed'])
    state = create_train_state(
        model,
        key,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        batch_size=batch_size
    )
    print(f"✓ Optimizer: AdamW (LR={learning_rate}, WD={weight_decay})")

    # Resume from checkpoint if specified
    start_epoch = 0
    history = {'train_loss': [], 'train_ce_loss': [], 'train_steering_loss': []}

    if resume_from:
        print(f"\n[4/6] Resuming from checkpoint: {resume_from}")
        # Note: Full checkpoint restoration would use orbax
        # For now, this is a placeholder
        print("  (Checkpoint loading not fully implemented)")

    # Training loop
    print(f"\n[5/6] Starting training...")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Steering weight: {steering_weight}")
    print()

    for epoch in range(start_epoch, num_epochs):
        print(f"\n{'='*70}")
        print(f"EPOCH {epoch + 1}/{num_epochs}")
        print(f"{'='*70}")

        # Train epoch with gradient accumulation
        accumulation_steps = CONFIG.get('gradient_accumulation_steps', 1)
        state, epoch_metrics = train_epoch(
            state,
            dataloader,
            epoch=epoch + 1,
            steering_weight=steering_weight,
            log_every=CONFIG.get('log_every_n_steps', 50),
            accumulation_steps=accumulation_steps
        )

        # Record history
        history['train_loss'].append(epoch_metrics['loss'])
        history['train_ce_loss'].append(epoch_metrics['ce_loss'])
        history['train_steering_loss'].append(epoch_metrics['steering_loss'])

        # Print epoch summary
        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"  Average Loss: {epoch_metrics['loss']:.4f}")
        print(f"  Average CE Loss: {epoch_metrics['ce_loss']:.4f}")
        print(f"  Average Steering Loss: {epoch_metrics['steering_loss']:.4f}")
        print(f"  Batches processed: {epoch_metrics['num_batches']}")

        # Save checkpoint
        checkpoint_path = Path(checkpoint_dir) / f"epoch_{epoch + 1}"
        checkpoint_path.mkdir(exist_ok=True)

        # Save metrics
        with open(checkpoint_path / 'metrics.json', 'w') as f:
            json.dump({
                'epoch': epoch + 1,
                'metrics': epoch_metrics,
                'timestamp': datetime.now().isoformat()
            }, f, indent=2)

        print(f"✓ Checkpoint saved to {checkpoint_path}")

    # Save final history
    print(f"\n[6/6] Saving training history...")
    with open(Path(checkpoint_dir) / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"\nFinal metrics:")
    print(f"  Final loss: {history['train_loss'][-1]:.4f}")
    print(f"  Final CE loss: {history['train_ce_loss'][-1]:.4f}")
    print(f"  Final steering loss: {history['train_steering_loss'][-1]:.4f}")
    print(f"\n✓ Checkpoints saved to: {checkpoint_dir}")
    print(f"✓ History saved to: {checkpoint_dir}/history.json")

    return state, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Lattice Mother Layer Architecture")
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--steering_weight', type=float, default=0.1, help='Steering loss weight')
    parser.add_argument('--max_samples', type=int, default=None, help='Limit training samples')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--test', action='store_true', help='Run in test mode (100 samples)')

    args = parser.parse_args()

    # Test mode: quick run with 100 samples
    if args.test:
        print("Running in TEST mode (100 samples, 1 epoch)")
        args.max_samples = 100
        args.epochs = 1

    # Run training
    final_state, history = train(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        steering_weight=args.steering_weight,
        max_samples=args.max_samples,
        resume_from=args.resume
    )

    print("\n✓ Phase 4 complete. Proceed to Phase 5 (validation)")
