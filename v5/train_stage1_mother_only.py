"""
Stage 1: Train Mother Layers Only (No Experts)

This trains just the embedding and 5 Mother Layer projections.
No expert routing = Full JIT compatibility = XLA-ready for NPU.

After training, run eigenanalysis to determine expert coordinates.
"""

import os
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.9'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'

import jax
import jax.numpy as jnp
import optax
from jax import grad, jit, value_and_grad
import flax.linen as nn
from flax.training import train_state
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import CONFIG, MODEL_CONFIG
from dataloader import create_dataloader
from mother_layers import MultiMotherLayer


class MotherOnlyModel(nn.Module):
    """
    Simplified model with ONLY Mother Layers (no experts).

    Architecture:
    - Token Embedding
    - 5 Mother Layer projections (WHT-based)
    - Simple linear output head

    This trains the fundamental cognitive dimensions without routing complexity.
    """
    vocab_size: int = 50257
    embed_dim: int = 768
    N: int = 5  # Number of Mother Layers

    @nn.compact
    def __call__(self, x, training=True):
        """
        Forward pass with mother layers only.

        Args:
            x: (batch, seq_len) token IDs

        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        batch_size, seq_len = x.shape

        # 1. Token embeddings
        embedding_layer = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            name='token_embedding'
        )
        x = embedding_layer(x)  # (batch, seq, embed_dim)

        # 2. Mother Layers - learn fundamental cognitive dimensions
        mother_layers = MultiMotherLayer(
            N=self.N,
            dim=self.embed_dim,
            name='mother_layers'
        )
        mother_projections, steering_loss = mother_layers(x)

        # 3. Aggregate mother layer outputs
        # Stack and mean pool over mother dimensions
        mother_stack = jnp.stack(mother_projections, axis=0)  # (N, batch, seq, embed_dim)
        x = jnp.mean(mother_stack, axis=0)  # (batch, seq, embed_dim)

        # 4. Simple output head
        logits = nn.Dense(
            self.vocab_size,
            use_bias=True,
            kernel_init=nn.initializers.normal(stddev=0.02),
            name='output_head'
        )(x)

        # Return logits and auxiliary loss
        if training:
            return logits, steering_loss
        else:
            return logits


@jit  # Full JIT works now - no dynamic routing!
def train_step(state, batch, steering_weight=0.1):
    """Single training step with JIT compilation."""

    def loss_fn(params):
        logits, steering_loss = state.apply_fn(
            {'params': params}, batch['input_ids'], training=True
        )

        # Cross-entropy loss
        labels_onehot = jax.nn.one_hot(batch['labels'], MODEL_CONFIG['vocab_size'])
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        ce_loss = -jnp.mean(jnp.sum(labels_onehot * log_probs, axis=-1))

        # Total loss with steering term
        # Steering loss encourages sparse WHT spectra (logical consistency)
        total_loss = ce_loss + steering_weight * steering_loss

        metrics = {
            'loss': total_loss,
            'ce_loss': ce_loss,
            'steering_loss': steering_loss,
            'perplexity': jnp.exp(ce_loss)
        }

        return total_loss, metrics

    (loss, metrics), grads = value_and_grad(loss_fn, has_aux=True)(state.params)
    new_state = state.apply_gradients(grads=grads)

    return new_state, metrics


def train_epoch(state, dataloader, epoch, steering_weight=0.1):
    """Train for one epoch."""
    epoch_loss = 0.0
    epoch_ce = 0.0
    epoch_steering = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        state, metrics = train_step(state, batch, steering_weight)

        epoch_loss += float(metrics['loss'])
        epoch_ce += float(metrics['ce_loss'])
        epoch_steering += float(metrics['steering_loss'])
        num_batches += 1

        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx:3d} | Loss: {metrics['loss']:.4f} | "
                  f"CE: {metrics['ce_loss']:.4f} | "
                  f"Steering: {metrics['steering_loss']:.4f} | PPL: {metrics['perplexity']:.2f}")

    avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
    avg_ce = epoch_ce / num_batches if num_batches > 0 else 0.0
    avg_steering = epoch_steering / num_batches if num_batches > 0 else 0.0

    return state, {
        'loss': avg_loss,
        'ce_loss': avg_ce,
        'steering_loss': avg_steering,
        'perplexity': np.exp(avg_ce)
    }


def create_train_state(rng, model, learning_rate, dummy_input):
    """Initialize training state."""
    print("Initializing model parameters...")
    variables = model.init(rng, dummy_input, training=True)
    params = variables['params']

    # Count parameters
    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"  Total parameters: {param_count:,}")

    # Create optimizer
    tx = optax.adamw(learning_rate=learning_rate)

    return train_state.TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=tx
    )


def save_checkpoint(state, epoch, output_dir='./checkpoints/stage1'):
    """Save mother-only checkpoint."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(output_dir) / f'mother_only_epoch_{epoch}.pkl'

    import pickle
    with open(checkpoint_path, 'wb') as f:
        pickle.dump({
            'params': state.params,
            'epoch': epoch
        }, f)

    print(f"  ✓ Saved checkpoint: {checkpoint_path}")


def main():
    print("=" * 70)
    print("STAGE 1: TRAIN MOTHER LAYERS ONLY")
    print("=" * 70)
    print()

    # Config
    batch_size = 16
    epochs = 10  # More epochs for better differentiation
    learning_rate = 3e-4
    steering_weight = 0.1  # Weight for steering loss (sparse WHT spectra)

    # Create dataloader
    print("[1/4] Creating dataloader...")
    dataloader = create_dataloader(
        batch_size=batch_size,
        max_samples=2000,  # More samples
        shuffle=True
    )
    print(f"  ✓ {len(dataloader.dataset)} samples loaded")
    print()

    # Create model
    print("[2/4] Initializing Mother-Only model...")
    model = MotherOnlyModel(
        vocab_size=MODEL_CONFIG['vocab_size'],
        embed_dim=MODEL_CONFIG['embed_dim'],
        N=MODEL_CONFIG['N']
    )

    # Initialize training state
    rng = jax.random.PRNGKey(42)
    dummy_input = jnp.ones((batch_size, 128), dtype=jnp.int32)
    state = create_train_state(rng, model, learning_rate, dummy_input)
    print("  ✓ Model initialized")
    print()

    # Training loop
    print("[3/4] Training...")
    print(f"  Loss weight: steering={steering_weight}")
    print(f"  Mother layers will differentiate naturally through:")
    print(f"    - Orthogonal projection initialization")
    print(f"    - M₁ uses WHT (logical consistency)")
    print(f"    - M₂-M₅ use magnitude (other cognitive dimensions)")
    print(f"    - Expert routing feedback during training")
    history = {'train_loss': [], 'train_ce': [], 'train_steering': [], 'train_ppl': []}

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("-" * 70)

        state, metrics = train_epoch(state, dataloader, epoch, steering_weight)

        history['train_loss'].append(metrics['loss'])
        history['train_ce'].append(metrics['ce_loss'])
        history['train_steering'].append(metrics['steering_loss'])
        history['train_ppl'].append(metrics['perplexity'])

        print(f"\n  Epoch {epoch + 1} Summary:")
        print(f"    Total Loss: {metrics['loss']:.4f}")
        print(f"    CE Loss: {metrics['ce_loss']:.4f}")
        print(f"    Steering Loss: {metrics['steering_loss']:.4f}")
        print(f"    Perplexity: {metrics['perplexity']:.2f}")

        # Save checkpoint every epoch
        save_checkpoint(state, epoch + 1)

    print()
    print("[4/4] Training complete!")
    print()
    print("=" * 70)
    print("NEXT STEP: Run eigenanalysis on trained mother layers")
    print("  python analyze_mother_eigenvectors.py")
    print("=" * 70)

    return state, history


if __name__ == "__main__":
    final_state, history = main()
