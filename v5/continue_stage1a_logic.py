"""
Continue Stage 1a: Train M₁ (Logic) for 5 more epochs (epoch 6-10)

Loads checkpoint from epoch 5 and continues training.
"""

import jax
import jax.numpy as jnp
from jax import jit, value_and_grad
import flax.linen as nn
from flax.training import train_state
import optax
import numpy as np
from pathlib import Path
import pickle
from dataloader import FineTomeDataLoader

# Model configuration
MODEL_CONFIG = {
    'vocab_size': 50257,
    'embed_dim': 768,
    'N': 1,
}


class LogicOnlyModel(nn.Module):
    """M₁ Logic layer model (same as before)"""

    vocab_size: int = MODEL_CONFIG['vocab_size']
    embed_dim: int = MODEL_CONFIG['embed_dim']

    @nn.compact
    def __call__(self, x, training=False):
        from mother_layers import MotherLayer

        # Embedding
        embedding_layer = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            name='token_embedding'
        )
        x = embedding_layer(x)

        # M₁ Logic Layer
        logic_layer = MotherLayer(
            dim=self.embed_dim,
            bits=1,
            use_wht=True,
            name='logic_mother'
        )

        projected, steering_magnitude = logic_layer(x)

        # Output head
        logits = nn.Dense(
            features=self.vocab_size,
            use_bias=True,
            kernel_init=nn.initializers.normal(stddev=0.02),
            name='output_head'
        )(projected)

        if training:
            return logits, steering_magnitude
        else:
            return logits


@jit
def train_step(state, batch, steering_weight=0.1):
    """Single training step with JIT compilation."""

    def loss_fn(params):
        logits, steering_loss = state.apply_fn(
            {'params': params}, batch['input_ids'], training=True
        )

        labels_onehot = jax.nn.one_hot(batch['labels'], MODEL_CONFIG['vocab_size'])
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        ce_loss = -jnp.mean(jnp.sum(labels_onehot * log_probs, axis=-1))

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


def load_checkpoint(checkpoint_path):
    """Load checkpoint and recreate train state."""
    print(f"Loading checkpoint: {checkpoint_path}")
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)

    print(f"  Epoch: {checkpoint['epoch']}")
    return checkpoint


def save_checkpoint(state, epoch):
    """Save checkpoint."""
    checkpoint_dir = Path('./checkpoints/stage1a_logic')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / f'epoch_{epoch}.pkl'

    with open(checkpoint_path, 'wb') as f:
        pickle.dump({
            'params': state.params,
            'epoch': epoch,
        }, f)

    print(f"  ✓ Checkpoint saved: {checkpoint_path}")


if __name__ == "__main__":
    print("=" * 70)
    print("CONTINUE STAGE 1a: M₁ LOGIC LAYER (Epochs 6-10)")
    print("=" * 70)
    print()

    # Load checkpoint from epoch 5
    checkpoint_path = Path('./checkpoints/stage1a_logic/epoch_5.pkl')

    if not checkpoint_path.exists():
        print(f"✗ Checkpoint not found: {checkpoint_path}")
        print("  Please run train_stage1a_logic_only.py first")
        exit(1)

    checkpoint = load_checkpoint(checkpoint_path)
    start_epoch = checkpoint['epoch']

    # Config
    batch_size = 32
    end_epoch = 10  # Train to epoch 10
    learning_rate = 3e-4
    steering_weight = 0.1

    print()
    print("[1/3] Creating dataloader...")
    dataloader = FineTomeDataLoader(
        dataset_name='mlabonne/guanaco-llama2-1k',
        tokenizer_name='gpt2',
        max_length=128,
        batch_size=batch_size,
    )
    print(f"  ✓ {len(dataloader.dataset)} samples loaded")
    print()

    # Recreate model and train state
    print("[2/3] Recreating train state from checkpoint...")
    model = LogicOnlyModel()
    rng = jax.random.PRNGKey(42)

    # Create optimizer
    tx = optax.adamw(learning_rate=learning_rate)

    # Create train state with loaded params
    state = train_state.TrainState.create(
        apply_fn=model.apply,
        params=checkpoint['params'],
        tx=tx,
    )

    print(f"  ✓ Resuming from epoch {start_epoch}")
    print()

    # Training loop
    print("[3/3] Continuing training...")
    print(f"  Epochs: {start_epoch + 1} → {end_epoch}")
    print(f"  Steering weight: {steering_weight}")
    print()

    history = {'train_loss': [], 'train_ce': [], 'train_steering': [], 'train_ppl': []}

    for epoch in range(start_epoch, end_epoch):
        print(f"\nEpoch {epoch + 1}/{end_epoch}")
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
    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print()
    print("✓ M₁ (Logic layer) trained for 10 epochs total")
    print("✓ Next: Analyze epoch 10, then add M₂ (Temporal)")
