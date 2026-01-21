"""
STAGE 1a: Train ONLY M₁ (Logic Layer) - Memory Efficient

This trains just the Logic mother layer (M₁) with WHT to verify:
1. JIT compilation works
2. Steering loss is used correctly
3. Memory usage is manageable (~8GB instead of 32GB)

After this succeeds, we'll train M₂-M₅ in Stage 1b.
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
    'vocab_size': 50257,  # GPT-2 tokenizer
    'embed_dim': 768,
    'N': 1,  # ONLY M₁ (Logic layer)
}


class LogicOnlyModel(nn.Module):
    """
    Minimal model: Embedding → M₁ (Logic with WHT) → Output
    Memory efficient: ~8GB vs 32GB for full 5-mother model
    """

    vocab_size: int = MODEL_CONFIG['vocab_size']
    embed_dim: int = MODEL_CONFIG['embed_dim']

    @nn.compact
    def __call__(self, x, training=False):
        """
        Args:
            x: (batch, seq) token IDs
            training: Boolean flag

        Returns:
            logits: (batch, seq, vocab_size)
            steering_loss: Scalar (if training)
        """

        # 1. Embedding
        embedding_layer = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            name='token_embedding'
        )
        x = embedding_layer(x)  # (batch, seq, embed_dim)

        # 2. M₁ (Logic Layer) with WHT - Import inline to avoid circular dependency
        from mother_layers import MotherLayer

        logic_layer = MotherLayer(
            dim=self.embed_dim,
            bits=1,  # Binary quantization for Logic
            use_wht=True,  # WHT-based spectral analysis
            name='logic_mother'
        )

        projected, steering_magnitude = logic_layer(x)  # (batch, seq, embed_dim), scalar

        # 3. Output head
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


@jit  # JIT compilation enabled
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

    # Count parameters
    from jax.tree_util import tree_map, tree_reduce
    import operator
    param_count = tree_reduce(
        operator.add,
        tree_map(lambda x: x.size, variables['params'])
    )
    print(f"  Total parameters: {param_count:,}")
    print(f"  Memory estimate: {param_count * 4 / 1024**2:.1f} MB")

    # Create optimizer
    tx = optax.adamw(learning_rate=learning_rate)

    return train_state.TrainState.create(
        apply_fn=model.apply,
        params=variables['params'],
        tx=tx,
    )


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
    print("STAGE 1a: TRAIN M₁ (LOGIC LAYER) ONLY")
    print("=" * 70)
    print()

    # Config - MUCH smaller memory footprint
    batch_size = 32  # Can increase since we only have 1 mother layer
    epochs = 5  # Fewer epochs for Logic layer alone
    learning_rate = 3e-4
    steering_weight = 0.1

    # Create dataloader
    print("[1/4] Creating dataloader...")
    dataloader = FineTomeDataLoader(
        dataset_name='mlabonne/guanaco-llama2-1k',
        tokenizer_name='gpt2',
        max_length=128,
        batch_size=batch_size,
    )
    print(f"  ✓ {len(dataloader.dataset)} samples loaded")
    print()

    # Initialize model
    print("[2/4] Initializing Logic-Only model...")
    rng = jax.random.PRNGKey(42)
    model = LogicOnlyModel()

    # Dummy input for initialization
    dummy_input = jnp.ones((batch_size, 128), dtype=jnp.int32)

    state = create_train_state(rng, model, learning_rate, dummy_input)
    print("  ✓ Model initialized")
    print()

    # Training loop
    print("[3/4] Training...")
    print(f"  Configuration:")
    print(f"    - N=1 (M₁ Logic layer only)")
    print(f"    - WHT enabled for spectral analysis")
    print(f"    - Binary quantization (1-bit)")
    print(f"    - Steering weight: {steering_weight}")
    print(f"    - Batch size: {batch_size}")
    print(f"    - Epochs: {epochs}")
    print(f"  Memory efficient: ~8GB RAM instead of 32GB")
    print()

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
    print("=" * 70)
    print()
    print("✓ M₁ (Logic layer) trained successfully")
    print("✓ Next: Train M₂-M₅ in Stage 1b")
